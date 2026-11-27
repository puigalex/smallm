use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tokio::process::{Child, Command};
use tokio::time::{Instant, sleep};

use crate::config::Config;
use crate::provider::ProviderKind;

/// Busca un binario: ruta directa, `PATH`, o ubicaciones comunes de build.
pub fn which(binary: &str) -> Option<PathBuf> {
    if binary.contains('/') {
        let p = PathBuf::from(binary);
        return p.is_file().then_some(p);
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(binary);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        for sub in [".local/bin", "llama.cpp/build/bin"] {
            let candidate = home.join(sub).join(binary);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Probe TCP asíncrono con timeout corto.
pub async fn probe_async(host: &str, port: u16) -> bool {
    let mut addrs = match tokio::net::lookup_host((host, port)).await {
        Ok(it) => it,
        Err(_) => return false,
    };
    let Some(addr) = addrs.next() else {
        return false;
    };
    match tokio::time::timeout(
        Duration::from_millis(400),
        tokio::net::TcpStream::connect(addr),
    )
    .await
    {
        Ok(Ok(_)) => true,
        _ => false,
    }
}

/// Primer puerto libre a partir de `start`.
pub async fn find_free_port(start: u16) -> u16 {
    let mut p = start;
    while p < start.saturating_add(100) {
        if !probe_async("127.0.0.1", p).await {
            return p;
        }
        p += 1;
    }
    p
}

/// Un servidor lanzado por smallm (ollama serve o llama-server).
pub struct ManagedServer {
    pub backend: ProviderKind,
    pub port: u16,
    pub model_path: Option<String>,
    /// Contexto con el que se lanzó `llama-server` (None para Ollama).
    pub ctx_size: Option<usize>,
    pid: Option<u32>,
    child: Option<Child>,
    stopped: bool,
}

impl ManagedServer {
    pub fn pid(&self) -> Option<u32> {
        self.pid
    }

    /// Cierre ordenado: SIGTERM → espera → SIGKILL si no muere.
    ///
    /// SIGTERM es fundamental para Ollama: le permite apagar sus runners
    /// (llama-server internos) y liberar su RAM/VRAM. SIGKILL los orfanaría.
    pub async fn shutdown(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;

        if let Some(pid) = self.pid {
            unsafe {
                libc::kill(pid as i32, libc::SIGTERM);
            }
        }

        if let Some(mut child) = self.child.take() {
            match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                }
            }
        }
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        if !self.stopped {
            if let Some(pid) = self.pid {
                // Red de seguridad síncrona (p. ej. panic): SIGTERM, nunca SIGKILL,
                // para que Ollama pueda cerrar sus runners y liberar memoria.
                unsafe {
                    libc::kill(pid as i32, libc::SIGTERM);
                }
            }
        }
    }
}

async fn wait_ready(host: &str, port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if probe_async(host, port).await {
            return true;
        }
        sleep(Duration::from_millis(200)).await;
    }
    false
}

/// Lanza `ollama serve` (con límites de memoria) y espera a que responda.
pub async fn spawn_ollama(config: &Config) -> Result<ManagedServer> {
    let bin = which("ollama").context("no se encontró `ollama` en PATH")?;
    let mut cmd = Command::new(bin);
    cmd.arg("serve")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .env(
            "OLLAMA_MAX_LOADED_MODELS",
            config.models.max_loaded_models.to_string(),
        )
        .env("OLLAMA_KEEP_ALIVE", &config.models.keep_alive);

    let mut child = cmd.spawn().context("no se pudo lanzar `ollama serve`")?;
    let pid = child.id();
    if !wait_ready("127.0.0.1", 11434, Duration::from_secs(30)).await {
        let _ = child.kill().await;
        bail!("`ollama serve` no respondió en 11434 tras 30s");
    }
    Ok(ManagedServer {
        backend: ProviderKind::Ollama,
        port: 11434,
        model_path: None,
        ctx_size: None,
        pid,
        child: Some(child),
        stopped: false,
    })
}

fn log_path(tag: &str) -> PathBuf {
    let dir = dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("smallm")
        .join("logs");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{tag}.log"))
}

fn tail_lines(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.lines().collect();
    let start = lines.len().saturating_sub(n);
    lines[start..].join("\n")
}

/// Espera a que el modelo de llama.cpp esté cargado (`/health` = 200).
/// No basta con que el puerto abra: llama.cpp devuelve 503 hasta terminar de cargar.
async fn wait_llamacpp_ready(port: u16, child: &mut Child, timeout: Duration) -> bool {
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/health");
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            return false; // el proceso terminó: fallo de carga
        }
        if let Ok(resp) = client.get(&url).send().await {
            if resp.status().is_success() {
                return true;
            }
        }
        sleep(Duration::from_millis(300)).await;
    }
    false
}

/// Lanza `llama-server` para un modelo y espera a que el modelo esté cargado.
pub async fn spawn_llamacpp(
    model_path: &str,
    port: u16,
    ctx_size: usize,
    config: &Config,
) -> Result<ManagedServer> {
    let bin = which(&config.llamacpp.server_binary)
        .with_context(|| format!("no se encontró `{}`", config.llamacpp.server_binary))?;

    let log = log_path(&format!("llama-server-{port}"));
    let mut cmd = Command::new(bin);
    cmd.arg("-m")
        .arg(model_path)
        .arg("--port")
        .arg(port.to_string())
        .arg("--ctx-size")
        .arg(ctx_size.to_string())
        .arg("--host")
        .arg("127.0.0.1")
        // Plantilla Jinja del GGUF: necesaria para que el servidor parsee
        // y emita tool-calls (sin ella, /v1/chat/completions ignora tools).
        .arg("--jinja");
    match std::fs::File::create(&log) {
        Ok(f) => {
            let f2 = f.try_clone().ok();
            cmd.stdout(Stdio::from(f));
            cmd.stderr(f2.map(Stdio::from).unwrap_or_else(Stdio::null));
        }
        Err(_) => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }

    let mut child = cmd.spawn().with_context(|| {
        format!(
            "no se pudo lanzar `{} -m {}`",
            config.llamacpp.server_binary, model_path
        )
    })?;
    let pid = child.id();

    if !wait_llamacpp_ready(port, &mut child, Duration::from_secs(120)).await {
        let _ = child.kill().await;
        let detail = std::fs::read_to_string(&log)
            .map(|s| tail_lines(&s, 8))
            .unwrap_or_default();
        bail!(
            "llama-server no quedó listo en el puerto {port} (¿modelo inválido, contexto muy grande o sin memoria?).\nLog: {}\n{}",
            log.display(),
            detail
        );
    }

    Ok(ManagedServer {
        backend: ProviderKind::LlamaCpp,
        port,
        model_path: Some(model_path.to_string()),
        ctx_size: Some(ctx_size),
        pid,
        child: Some(child),
        stopped: false,
    })
}
