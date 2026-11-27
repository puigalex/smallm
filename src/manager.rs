use anyhow::{Context, Result};

use crate::config::Config;
use crate::provider::ollama;
use crate::provider::{ModelInfo, ProviderKind};
use crate::server::{self, ManagedServer};
use crate::state::{self, ServerRecord};

/// Dueño central del ciclo de vida de los modelos/servidores.
///
/// Garantiza liberar memoria al cambiar de modelo, al descargar y al cerrar:
/// - Ollama: descarga vía API (`keep_alive: 0`) y SIGTERM al `ollama serve` propio.
/// - llama.cpp: SIGTERM → SIGKILL a cada server.
pub struct ModelManager {
    config: Config,
    /// `ollama serve` lanzado por smallm (None si es externo o no hay).
    ollama: Option<ManagedServer>,
    pub ollama_available: bool,
    /// Modelos de Ollama que smallm cargó (para descargarlos).
    ollama_loaded: Vec<String>,
    /// Servers de llama.cpp lanzados por smallm.
    llamacpp: Vec<ManagedServer>,
}

impl ModelManager {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            ollama: None,
            ollama_available: false,
            ollama_loaded: Vec::new(),
            llamacpp: Vec::new(),
        }
    }

    /// Modelos que Ollama tiene cargados ahora mismo (según `/api/ps`).
    pub async fn ps(&self) -> Vec<String> {
        ollama::loaded_models(self.ollama_base_url())
            .await
            .unwrap_or_default()
    }

    /// Reconciliar huérfanos de sesiones previas y asegurar Ollama corriendo.
    /// Devuelve los huérfanos limpiados.
    pub async fn init(&mut self) -> Vec<ServerRecord> {
        let orphans = state::cleanup_orphans();

        if server::probe_async("127.0.0.1", 11434).await {
            self.ollama_available = true;
        } else if self.config.ollama.auto_spawn && server::which("ollama").is_some() {
            match server::spawn_ollama(&self.config).await {
                Ok(s) => {
                    self.record(&s);
                    self.ollama = Some(s);
                    self.ollama_available = true;
                }
                Err(e) => eprintln!("[smallm] no se pudo lanzar ollama: {e}"),
            }
        }

        orphans
    }

    pub fn ollama_base_url(&self) -> &str {
        "http://127.0.0.1:11434"
    }

    /// Antes de usar un modelo de Ollama: si `max_loaded_models == 1`,
    /// descarga los demás para no dejar bloques residentes.
    pub async fn prepare_ollama(&mut self, model: &str) {
        if self.config.models.max_loaded_models == 1 {
            // Libera los llama-server propios: al volver a Ollama no deben
            // quedar ocupando RAM/VRAM.
            for s in &mut self.llamacpp {
                s.shutdown().await;
            }
            self.llamacpp.clear();

            let base = self.ollama_base_url().to_string();
            // Descarga cualquier otro modelo residente, incluidos los que
            // `/api/ps` reporte aunque no los hayamos cargado en esta sesión.
            let mut loaded = std::mem::take(&mut self.ollama_loaded);
            if let Ok(ps) = ollama::loaded_models(&base).await {
                for m in ps {
                    if !loaded.iter().any(|x| x == &m) {
                        loaded.push(m);
                    }
                }
            }
            for m in loaded {
                if m != model {
                    let _ = ollama::unload_model(&base, &m).await;
                }
            }
        }
        if !self.ollama_loaded.iter().any(|m| m == model) {
            self.ollama_loaded.push(model.to_string());
        }
    }

    /// Precarga un modelo de Ollama: bookkeeping + request de calentamiento
    /// que lo deja residente con el `keep_alive` configurado y el contexto
    /// elegido (`num_ctx`). Sin el `num_ctx` en el warmup, el primer chat
    /// con otro contexto forzaría a Ollama a recargar el modelo.
    pub async fn preload_ollama(&mut self, model: &str, ctx: usize) -> anyhow::Result<()> {
        self.prepare_ollama(model).await;
        let base = self.ollama_base_url().to_string();
        ollama::load_model(&base, model, &self.config.models.keep_alive, ctx).await
    }

    pub async fn unload_ollama(&mut self, model: &str) {
        let base = self.ollama_base_url().to_string();
        let _ = ollama::unload_model(&base, model).await;
        self.ollama_loaded.retain(|m| m != model);
    }

    async fn unload_all_ollama(&mut self) {
        let base = self.ollama_base_url().to_string();
        let mut models = std::mem::take(&mut self.ollama_loaded);
        // Incluye modelos que Ollama tenga residentes aunque no los hayamos
        // registrado (p. ej. cargados antes de abrir smallm o desde otra sesión).
        if let Ok(ps) = ollama::loaded_models(&base).await {
            for m in ps {
                if !models.iter().any(|x| x == &m) {
                    models.push(m);
                }
            }
        }
        for m in models {
            let _ = ollama::unload_model(&base, &m).await;
        }
    }

    /// Asegura un `llama-server` para el modelo con el contexto pedido;
    /// devuelve el puerto. Si ya corre uno con el mismo modelo pero otro
    /// contexto, lo relanza: `--ctx-size` se fija al arrancar (el KV cache
    /// se asigna ahí) y no cambia en caliente.
    pub async fn ensure_llamacpp(&mut self, model: &ModelInfo, ctx: usize) -> Result<u16> {
        let path = model.file_path.clone().context("modelo sin ruta .gguf")?;

        if let Some(pos) = self
            .llamacpp
            .iter()
            .position(|s| s.model_path.as_deref() == Some(path.as_str()))
        {
            if self.llamacpp[pos].ctx_size == Some(ctx) {
                return Ok(self.llamacpp[pos].port);
            }
            self.llamacpp[pos].shutdown().await;
            self.llamacpp.remove(pos);
        }

        if self.config.models.max_loaded_models == 1 {
            for s in &mut self.llamacpp {
                s.shutdown().await;
            }
            self.llamacpp.clear();
            // Libera también los modelos de Ollama: al cambiar a llama.cpp no
            // deben quedarse residentes compitiendo por RAM/VRAM.
            self.unload_all_ollama().await;
        }

        let port = server::find_free_port(self.config.llamacpp.base_port).await;
        let s = server::spawn_llamacpp(&path, port, ctx, &self.config).await?;
        let port = s.port;
        self.record(&s);
        self.llamacpp.push(s);
        Ok(port)
    }

    /// Descarga un modelo (Ollama vía API; llama.cpp vía SIGTERM).
    pub async fn unload(&mut self, model: &ModelInfo) {
        match model.kind {
            ProviderKind::Ollama => self.unload_ollama(&model.name).await,
            ProviderKind::LlamaCpp => {
                let path = model.file_path.clone();
                for s in &mut self.llamacpp {
                    if s.model_path == path {
                        s.shutdown().await;
                    }
                }
                self.llamacpp.retain(|s| s.model_path != path);
            }
        }
    }

    fn record(&self, s: &ManagedServer) {
        if let Some(pid) = s.pid() {
            state::add(ServerRecord {
                pid,
                backend: s.backend.label().to_string(),
                port: s.port,
                model_path: s.model_path.clone(),
                started_at: state::now_secs(),
            });
        }
    }

    /// Cierre ordenado: descargar modelos, luego apagar servidores, luego limpiar registro.
    pub async fn shutdown(&mut self) {
        // 1. Descargar modelos de Ollama (libera RAM/VRAM).
        self.unload_all_ollama().await;
        // 2. Apagar el ollama serve que lanzamos (SIGTERM → Ollama cierra sus runners).
        if let Some(mut s) = self.ollama.take() {
            s.shutdown().await;
        }
        // 3. Apagar llama-servers propios.
        for s in &mut self.llamacpp {
            s.shutdown().await;
        }
        self.llamacpp.clear();
        // 4. Registrar cierre limpio.
        state::clear();
    }
}
