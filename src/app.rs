use std::path::PathBuf;

use tokio::sync::oneshot;

use crate::agent::{Decision, PermissionRequest};
use crate::config::{self, Config};
use crate::gguf;
use crate::provider::detect;
use crate::provider::ollama::OllamaProvider;
use crate::provider::{ChatMessage, DEFAULT_CTX, ModelInfo, Provider, ProviderKind, StreamStats};
use crate::server;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Chat,
    PickBackend,
    PickModel,
    PickContext,
    PullModel,
    DirBrowser,
    Help,
    /// Modal de permiso de una herramienta (una vez / siempre / denegar).
    ToolConfirm,
    /// Picker de `/tools`: activar/desactivar herramientas individualmente.
    ToolPicker,
    /// El backend rechazó el request: historial mayor que la ventana de
    /// contexto. Modal con opciones de recuperación (borrar / cambiar modelo).
    ContextLimit,
}

/// Entrada del navegador de carpetas.
#[derive(Debug, Clone)]
pub enum BrowserEntry {
    Parent(PathBuf),
    Dir { name: String, path: PathBuf },
    Gguf { name: String, path: PathBuf },
}

/// Opción del picker de contexto (`InputMode::PickContext`).
#[derive(Debug, Clone)]
pub struct CtxOption {
    pub label: String,
    /// `None` = auto (contexto nativo declarado del modelo).
    pub value: Option<usize>,
}

/// Presets ofrecidos en el picker de contexto.
pub const CTX_PRESETS: [usize; 5] = [2048, 4096, 8192, 16384, 32768];

/// Construye las opciones del picker de contexto para un modelo.
/// `native` = contexto nativo declarado (GGUF `context_length` o
/// `details.context_length` de Ollama); `None` si se desconoce.
/// Devuelve `(opciones, sin_metadata)`: si falta el nativo se ofrecen
/// todos los presets y el llamador debe avisar de que un valor
/// incorrecto puede fallar al cargar.
pub fn ctx_picker_options(native: Option<usize>) -> (Vec<CtxOption>, bool) {
    match native {
        Some(n) => {
            let mut opts = vec![CtxOption {
                label: format!("auto ({n})"),
                value: None,
            }];
            opts.extend(CTX_PRESETS.iter().filter(|p| **p < n).map(|p| CtxOption {
                label: p.to_string(),
                value: Some(*p),
            }));
            (opts, false)
        }
        None => {
            let mut opts = vec![CtxOption {
                label: format!("auto ({DEFAULT_CTX})"),
                value: None,
            }];
            opts.extend(CTX_PRESETS.iter().map(|p| CtxOption {
                label: p.to_string(),
                value: Some(*p),
            }));
            (opts, true)
        }
    }
}

/// Precarga de modelo en curso: alimenta la animación de la barra de estado.
#[derive(Debug, Clone)]
pub struct Loading {
    pub name: String,
    /// Frames transcurridos (se avanza desde el bucle de la TUI).
    pub tick: u64,
}

/// Estado global de la TUI.
#[derive(Debug)]
pub struct App {
    pub config: Config,
    /// Entornos disponibles (binario encontrado o server corriendo).
    pub runtimes: Vec<ProviderKind>,
    /// Modelos locales disponibles.
    pub models: Vec<ModelInfo>,
    /// Modelo actualmente seleccionado.
    pub selected_model: Option<ModelInfo>,
    /// Ventana de contexto elegida (None = default del modelo).
    pub context_window: Option<usize>,
    /// Historial de la conversación.
    pub history: Vec<ChatMessage>,
    /// Respuesta del asistente en streaming.
    pub current_response: String,
    /// Razonamiento en streaming (thinking).
    pub current_thinking: String,
    /// Texto del input actual.
    pub input: String,
    pub status: String,
    pub mode: InputMode,
    pub picker_index: usize,
    /// Opciones del picker de contexto (`InputMode::PickContext`).
    pub ctx_options: Vec<CtxOption>,
    pub streaming: bool,
    /// Métricas de la última generación (TTFT/TPS) reportadas por el backend.
    pub last_stats: Option<StreamStats>,
    pub pull_output: Vec<String>,
    /// Estado de `/think`.
    pub thinking_enabled: bool,
    /// Backend elegido para filtrar la lista de modelos.
    pub backend_filter: Option<ProviderKind>,
    /// Navegador de carpetas.
    pub browser_path: PathBuf,
    pub browser_entries: Vec<BrowserEntry>,
    pub browser_index: usize,
    pub browser_error: Option<String>,
    /// Líneas scrolleadas desde el final del chat (0 = sigue el final).
    pub chat_scroll: u16,
    /// Máximo actual de líneas desplazables en el chat (`total - inner_h`).
    pub chat_max_scroll: u16,
    /// Líneas scrolleadas desde el final del input (0 = sigue el último renglón).
    pub input_scroll: u16,
    /// Máximo actual de líneas desplazables en el input.
    pub input_max_scroll: u16,
    /// RAM libre del sistema en MB; se refresca por eventos para no leer `/proc` cada frame.
    pub ram_free: Option<u64>,
    /// RAM usada por modelos (RSS) en MB; se refresca por eventos para no escanear `/proc` cada frame.
    pub models_ram: Option<u64>,
    /// VRAM en MB `(usada, total)`; se refresca al arrancar y al cargar/descargar.
    pub vram: Option<(u64, u64)>,
    /// Primera Esc durante la generación (pendiente de confirmar cancelación).
    pub cancel_pending: bool,
    /// Tarea de streaming en curso; se aborta al cancelar.
    pub stream_task: Option<tokio::task::JoinHandle<()>>,
    /// Aviso transitorio: `(momento de limpiar, texto)`. Al vencer se limpia
    /// `status` solo si sigue siendo ese mismo texto. `None` = status normal.
    pub status_clear_at: Option<(tokio::time::Instant, String)>,
    /// Precarga en curso; mientras exista, la barra de estado se anima.
    pub loading: Option<Loading>,
    /// Panel lateral derecho (Info arriba, Specs abajo); `/panel` lo alterna.
    pub show_panel: bool,
    /// Permiso de herramienta pendiente de respuesta (modal `ToolConfirm`).
    pub pending_permission: Option<(PermissionRequest, oneshot::Sender<Decision>)>,
    /// Detalle del rechazo por contexto lleno (modal `ContextLimit`).
    pub context_error: Option<String>,
}

impl App {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            runtimes: Vec::new(),
            models: Vec::new(),
            selected_model: None,
            context_window: None,
            history: Vec::new(),
            current_response: String::new(),
            current_thinking: String::new(),
            input: String::new(),
            status: String::new(),
            mode: InputMode::Chat,
            picker_index: 0,
            ctx_options: Vec::new(),
            streaming: false,
            last_stats: None,
            pull_output: Vec::new(),
            thinking_enabled: false,
            backend_filter: None,
            browser_path: PathBuf::new(),
            browser_entries: Vec::new(),
            browser_index: 0,
            browser_error: None,
            chat_scroll: 0,
            chat_max_scroll: 0,
            input_scroll: 0,
            input_max_scroll: 0,
            ram_free: None,
            models_ram: None,
            vram: None,
            cancel_pending: false,
            stream_task: None,
            status_clear_at: None,
            loading: None,
            show_panel: true,
            pending_permission: None,
            context_error: None,
        }
    }

    /// Borra la conversación completa (opción [c] del modal de contexto
    /// lleno): historial, respuesta parcial y scroll. El modelo cargado y
    /// la ventana de contexto elegida no se tocan.
    pub fn clear_conversation(&mut self) {
        self.history.clear();
        self.current_response.clear();
        self.current_thinking.clear();
        self.chat_scroll = 0;
        self.chat_max_scroll = 0;
        self.context_error = None;
    }

    /// Si el aviso transitorio venció, lo limpia (solo si `status` no cambió).
    pub fn clear_expired_status(&mut self) {
        let Some((deadline, msg)) = self.status_clear_at.as_ref() else {
            return;
        };
        if tokio::time::Instant::now() >= *deadline {
            if self.status.as_str() == msg.as_str() {
                self.status.clear();
            }
            self.status_clear_at = None;
        }
    }

    pub fn has_both_backends(&self) -> bool {
        self.runtimes.contains(&ProviderKind::Ollama)
            && self.runtimes.contains(&ProviderKind::LlamaCpp)
    }

    /// Modelos visibles según el filtro de backend.
    pub fn visible_models(&self) -> Vec<&ModelInfo> {
        self.models
            .iter()
            .filter(|m| self.backend_filter.map(|k| m.kind == k).unwrap_or(true))
            .collect()
    }

    fn models_dir_has_gguf(&self) -> bool {
        let dir = config::expand_tilde(&self.config.llamacpp.models_dir);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return false;
        };
        entries.flatten().any(|e| {
            let p = e.path();
            p.extension().and_then(|x| x.to_str()) == Some("gguf") && !is_vocab_file(&p)
        })
    }

    /// (Re)carga modelos y detecta los entornos disponibles.
    pub async fn refresh_models(&mut self) {
        self.models.clear();

        // Entornos disponibles.
        let mut runtimes = Vec::new();
        if detect::probe("127.0.0.1", 11434) || server::which("ollama").is_some() {
            runtimes.push(ProviderKind::Ollama);
        }
        if server::which(&self.config.llamacpp.server_binary).is_some()
            || detect::probe("127.0.0.1", 8080)
            || self.models_dir_has_gguf()
        {
            runtimes.push(ProviderKind::LlamaCpp);
        }
        self.runtimes = runtimes;

        // Modelos de Ollama.
        if detect::probe("127.0.0.1", 11434) {
            let p = OllamaProvider::new(OllamaProvider::default_url());
            if let Ok(ms) = p.list_models().await {
                self.models.extend(ms);
            }
        }

        // Modelos de llama.cpp (escaneo de .gguf).
        let dir = config::expand_tilde(&self.config.llamacpp.models_dir);
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
                    continue;
                }
                if is_vocab_file(&path) {
                    continue;
                }
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("?")
                    .to_string();
                let size = std::fs::metadata(&path).ok().map(|m| m.len());
                self.models.push(ModelInfo {
                    name,
                    kind: ProviderKind::LlamaCpp,
                    default_context: gguf::context_length(&path),
                    size_bytes: size,
                    file_path: Some(path.to_string_lossy().to_string()),
                    supports_thinking: false,
                    // Heurística: plantilla Jinja del GGUF con soporte tools.
                    supports_tools: gguf::supports_tools(&path),
                });
            }
        }
    }

    /// Abre el picker de contexto tras elegir modelo. El contexto solo se
    /// elige al cargar un modelo nuevo: no hay cambios a media conversación.
    pub fn open_context_picker(&mut self) {
        let native = self.selected_model.as_ref().and_then(|m| m.default_context);
        let (opts, unknown) = ctx_picker_options(native);
        self.ctx_options = opts;
        self.picker_index = 0;
        self.mode = InputMode::PickContext;
        if unknown {
            self.status =
                "⚠ sin context_length: un valor incorrecto puede fallar al cargar".to_string();
        }
    }

    /// Abre el navegador de carpetas en el `models_dir` actual (o el home).
    pub fn open_browser(&mut self) {
        let wanted = config::expand_tilde(&self.config.llamacpp.models_dir);
        let start = if wanted.is_dir() {
            wanted
        } else {
            dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"))
        };
        self.browser_path = start;
        self.browser_load();
        self.mode = InputMode::DirBrowser;
    }

    /// (Re)carga las entradas del navegador: subcarpetas + archivos `.gguf`.
    pub fn browser_load(&mut self) {
        self.browser_error = None;
        self.browser_entries.clear();
        self.browser_index = 0;

        let mut dirs: Vec<(String, PathBuf)> = Vec::new();
        let mut files: Vec<(String, PathBuf)> = Vec::new();

        match std::fs::read_dir(&self.browser_path) {
            Ok(entries) => {
                for e in entries.flatten() {
                    let p = e.path();
                    let name = e.file_name().to_string_lossy().to_string();
                    match e.file_type() {
                        Ok(t) if t.is_dir() => dirs.push((name, p)),
                        Ok(t) if t.is_file() => {
                            let is_gguf = p
                                .extension()
                                .and_then(|x| x.to_str())
                                .map(|s| s.eq_ignore_ascii_case("gguf"))
                                .unwrap_or(false);
                            if is_gguf && !is_vocab_file(&p) {
                                files.push((name, p));
                            }
                        }
                        _ => {}
                    }
                }
            }
            Err(err) => {
                self.browser_error = Some(format!("{}: {err}", self.browser_path.display()));
            }
        }

        dirs.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
        files.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));

        if let Some(parent) = self.browser_path.parent() {
            if parent != self.browser_path {
                self.browser_entries
                    .push(BrowserEntry::Parent(parent.to_path_buf()));
            }
        }
        for (name, path) in dirs {
            self.browser_entries.push(BrowserEntry::Dir { name, path });
        }
        for (name, path) in files {
            self.browser_entries.push(BrowserEntry::Gguf { name, path });
        }
    }
}

/// Los `.gguf` tipo `ggml-vocab-*` son vocabularios de test, no modelos.
fn is_vocab_file(path: &std::path::Path) -> bool {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    stem.starts_with("ggml-")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Role;
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("smallm-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn browser_lists_subdirs_and_gguf_only() {
        let d = temp_dir("browser");
        fs::create_dir_all(d.join("sub")).unwrap();
        fs::write(d.join("model.gguf"), b"x").unwrap();
        fs::write(d.join("ggml-vocab-test.gguf"), b"x").unwrap();
        fs::write(d.join("notes.txt"), b"x").unwrap();

        let mut app = App::new(crate::config::Config::default());
        app.browser_path = d.clone();
        app.browser_load();

        assert!(
            app.browser_entries
                .iter()
                .any(|e| matches!(e, BrowserEntry::Parent(_)))
        );
        assert!(
            app.browser_entries
                .iter()
                .any(|e| matches!(e, BrowserEntry::Dir { name, .. } if name == "sub"))
        );
        assert!(
            app.browser_entries
                .iter()
                .any(|e| matches!(e, BrowserEntry::Gguf { name, .. } if name == "model.gguf"))
        );
        assert!(
            !app.browser_entries
                .iter()
                .any(|e| matches!(e, BrowserEntry::Gguf { name, .. } if name == "notes.txt"))
        );
        // vocabularios filtrados
        assert!(!app.browser_entries.iter().any(
            |e| matches!(e, BrowserEntry::Gguf { name, .. } if name == "ggml-vocab-test.gguf")
        ));

        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn expand_tilde_home() {
        if let Some(home) = dirs::home_dir() {
            assert_eq!(config::expand_tilde("~"), home);
            assert_eq!(config::expand_tilde("~/x"), home.join("x"));
            assert_eq!(
                config::expand_tilde("/abs/path"),
                PathBuf::from("/abs/path")
            );
        }
    }

    /// clear_conversation (modal de contexto lleno) vacía la conversación
    /// y resetea el scroll, sin tocar modelo ni ventana de contexto.
    #[test]
    fn clear_conversation_resets_chat_but_not_model() {
        let mut app = App::new(crate::config::Config::default());
        app.history.push(ChatMessage::new(Role::User, "a"));
        app.history.push(ChatMessage::new(Role::Assistant, "b"));
        app.current_response.push_str("parcial");
        app.current_thinking.push_str("pensando");
        app.chat_scroll = 5;
        app.context_error = Some("detalle".to_string());
        app.context_window = Some(16384);

        app.clear_conversation();

        assert!(app.history.is_empty());
        assert!(app.current_response.is_empty());
        assert!(app.current_thinking.is_empty());
        assert_eq!(app.chat_scroll, 0);
        assert!(app.context_error.is_none());
        assert_eq!(app.context_window, Some(16384));
    }

    #[test]
    fn ctx_options_cap_at_native() {
        let (opts, unknown) = ctx_picker_options(Some(8192));
        assert!(!unknown);
        assert_eq!(opts[0].label, "auto (8192)");
        assert_eq!(opts[0].value, None);
        let labels: Vec<&str> = opts.iter().map(|o| o.label.as_str()).collect();
        assert_eq!(labels, vec!["auto (8192)", "2048", "4096"]);
        let values: Vec<Option<usize>> = opts.iter().map(|o| o.value).collect();
        assert_eq!(values, vec![None, Some(2048), Some(4096)]);
    }

    #[test]
    fn ctx_options_fallback_full_list_with_warning() {
        let (opts, unknown) = ctx_picker_options(None);
        assert!(unknown);
        assert_eq!(opts[0].label, format!("auto ({DEFAULT_CTX})"));
        assert_eq!(opts.len(), 1 + CTX_PRESETS.len());
        // todos los presets se ofrecen explícitos
        for (opt, p) in opts.iter().skip(1).zip(CTX_PRESETS) {
            assert_eq!(opt.label, p.to_string());
            assert_eq!(opt.value, Some(p));
        }
    }
}
