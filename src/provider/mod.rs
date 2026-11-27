pub mod detect;
pub mod llamacpp;
pub mod ollama;

use futures::future::BoxFuture;
use futures::stream::BoxStream;

/// Contexto por defecto cuando el modelo no lo especifica.
pub const DEFAULT_CTX: usize = 4096;

/// Tipo de backend local.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    Ollama,
    LlamaCpp,
}

impl ProviderKind {
    pub fn label(&self) -> &'static str {
        match self {
            ProviderKind::Ollama => "ollama",
            ProviderKind::LlamaCpp => "llama.cpp",
        }
    }
}

/// Metadatos de un modelo local disponible.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub kind: ProviderKind,
    pub default_context: Option<usize>,
    pub size_bytes: Option<u64>,
    /// Ruta al archivo .gguf (solo llama.cpp).
    pub file_path: Option<String>,
    pub supports_thinking: bool,
    pub supports_tools: bool,
}

/// Rol de un mensaje en la conversación.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// Resultado de una herramienta (tool-calling).
    Tool,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Petición de llamada a una herramienta emitida por el modelo.
#[derive(Debug, Clone)]
pub struct ToolCall {
    /// Identificador (sintetizado si el backend no lo da).
    pub id: String,
    pub name: String,
    /// Argumentos ya parseados (objeto JSON).
    pub arguments: serde_json::Value,
}

/// Esquema de una herramienta que se ofrece al modelo (formato OpenAI/Ollama).
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema de los parámetros.
    pub parameters: serde_json::Value,
}

/// El backend rechazó el chat porque el historial no cabe en la ventana de
/// contexto. Se detecta por el mensaje del server (llama.cpp: "exceeds the
/// available context size"; Ollama: variantes de "exceeds context length").
/// El detalle original viaja tal cual: incluye tokens pedidos y disponibles.
#[derive(Debug, Clone)]
pub struct ContextLimitError {
    pub detail: String,
}

impl std::fmt::Display for ContextLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for ContextLimitError {}

/// Clasifica un mensaje de error del backend como "ventana de contexto
/// llena". Conservador: exige la palabra clave y una referencia a contexto;
/// un 400 genérico no se marca como contexto lleno.
pub fn is_context_limit(msg: &str) -> bool {
    let low = msg.to_lowercase();
    (low.contains("exceed") || low.contains("too long"))
        && (low.contains("context size")
            || low.contains("context length")
            || low.contains("context window"))
}

/// Extrae el mensaje de error del body de un backend: llama.cpp usa
/// `{"error": {"message": ...}}`, Ollama `{"error": "..."}`. Sin JSON útil,
/// recorta el body crudo (seguro con multibyte) y antepone el status.
fn error_message_from_body(status: reqwest::StatusCode, body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        let msg = v
            .pointer("/error/message")
            .and_then(|m| m.as_str())
            .or_else(|| v.get("error").and_then(|e| e.as_str()));
        if let Some(m) = msg.filter(|m| !m.trim().is_empty()) {
            return m.to_string();
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        format!("HTTP {status} (sin detalle del servidor)")
    } else {
        let cut = trimmed
            .char_indices()
            .nth(300)
            .map(|(i, _)| i)
            .unwrap_or(trimmed.len());
        let ellipsis = if cut < trimmed.len() { "…" } else { "" };
        format!("HTTP {status}: {}{ellipsis}", &trimmed[..cut])
    }
}

/// Valida la respuesta HTTP de un endpoint de chat. Con status de error,
/// conserva el body (que `error_for_status()` descartaba), extrae el
/// mensaje del backend y distingue el rechazo por contexto lleno, que
/// viaja tipado (`ContextLimitError`) dentro del `anyhow::Error`.
pub async fn chat_response(resp: reqwest::Response) -> anyhow::Result<reqwest::Response> {
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    let msg = error_message_from_body(status, &body);
    if is_context_limit(&msg) {
        return Err(anyhow::Error::new(ContextLimitError { detail: msg }));
    }
    Err(anyhow::Error::msg(msg))
}

/// Serializa las herramientas al formato común `tools` de ambos backends.
pub fn tools_json(tools: &[ToolSpec]) -> serde_json::Value {
    serde_json::Value::Array(
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect(),
    )
}

/// Un mensaje de la conversación.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Razonamiento del modelo (solo para display; no se reenvía al modelo).
    pub thinking: Option<String>,
    /// Llamadas a herramientas (solo assistant).
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Id de la llamada que responde este resultado (tool; llama.cpp).
    pub tool_call_id: Option<String>,
    /// Nombre de la herramienta (tool; Ollama usa `tool_name`).
    pub tool_name: Option<String>,
}

impl ChatMessage {
    /// Mensaje de texto plano (sin thinking ni tool-calling).
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            thinking: None,
            tool_calls: None,
            tool_call_id: None,
            tool_name: None,
        }
    }
}

/// Petición de chat (historial + opciones).
#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub context_window: Option<usize>,
    pub keep_alive: Option<String>,
    /// Some(true/false) si el modelo soporta thinking.
    pub think: Option<bool>,
    /// Herramientas ofrecidas al modelo (vacío = no se envía `tools`).
    pub tools: Vec<ToolSpec>,
}

/// Métricas de una generación, reportadas por el backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamStats {
    /// Milisegundos hasta el primer token (eval del prompt + carga).
    pub ttft_ms: Option<u64>,
    /// Tokens generados (contenido; sin contar el prompt).
    pub eval_tokens: Option<u64>,
    /// Milisegundos de generación (eval) → TPS = eval_tokens / (eval_ms / 1000).
    pub eval_ms: Option<u64>,
}

/// Fragmento emitido por el streaming.
#[derive(Debug, Clone)]
pub enum ChatChunk {
    Delta(String),
    Thinking(String),
    /// Métricas del backend; se emite justo antes de `Done`.
    Stats(StreamStats),
    /// Llamadas a herramientas acumuladas del turno; justo antes de `Done`.
    ToolCalls(Vec<ToolCall>),
    Done,
}

/// Abstracción de proveedor de modelos locales.
pub trait Provider: Send + Sync {
    fn list_models(&self) -> BoxFuture<'_, anyhow::Result<Vec<ModelInfo>>>;
    fn chat_stream(&self, req: ChatRequest) -> BoxStream<'static, anyhow::Result<ChatChunk>>;
}

#[cfg(test)]
mod tests {
    use super::{ContextLimitError, error_message_from_body, is_context_limit};

    /// Mensaje real de llama-server ante un request de 19655 tokens con
    /// ctx 16384 (visto en el log del server).
    const LLAMA_MSG: &str = "request (19655 tokens) exceeds the available context size (16384 tokens), try increasing it";

    #[test]
    fn detects_llamacpp_context_limit() {
        assert!(is_context_limit(LLAMA_MSG));
    }

    #[test]
    fn detects_ollama_context_limit() {
        assert!(is_context_limit(
            "input length exceeds context length (16234 > 16384 tokens)"
        ));
        assert!(is_context_limit(
            "message is too long for the context window"
        ));
    }

    #[test]
    fn generic_400_is_not_context_limit() {
        assert!(!is_context_limit("model does not support chat"));
        assert!(!is_context_limit("invalid tool name"));
        // Menciona contexto pero no lo excede.
        assert!(!is_context_limit("context not initialized"));
    }

    #[test]
    fn parses_llamacpp_error_body() {
        let body = r#"{"error":{"message":"request (19655 tokens) exceeds the available context size (16384 tokens), try increasing it","type":"exceed_context_size_error","code":400}}"#;
        let msg = error_message_from_body(reqwest::StatusCode::BAD_REQUEST, body);
        assert_eq!(msg, LLAMA_MSG);
    }

    #[test]
    fn parses_ollama_error_body() {
        let msg = error_message_from_body(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":"a model was not found"}"#,
        );
        assert_eq!(msg, "a model was not found");
    }

    #[test]
    fn non_json_body_falls_back_with_status() {
        let msg = error_message_from_body(reqwest::StatusCode::BAD_REQUEST, "not json");
        assert!(msg.starts_with("HTTP 400 Bad Request: not json"));
    }

    #[test]
    fn empty_body_mentions_status() {
        let msg = error_message_from_body(reqwest::StatusCode::BAD_REQUEST, "");
        assert_eq!(msg, "HTTP 400 Bad Request (sin detalle del servidor)");
    }

    #[test]
    fn long_raw_body_is_char_safe_trimmed() {
        let body = "漢".repeat(400);
        let msg = error_message_from_body(reqwest::StatusCode::INTERNAL_SERVER_ERROR, &body);
        assert!(msg.chars().count() < 400);
        assert!(msg.ends_with('…'));
    }

    #[test]
    fn context_limit_error_displays_detail() {
        let e = ContextLimitError {
            detail: LLAMA_MSG.to_string(),
        };
        assert_eq!(e.to_string(), LLAMA_MSG);
    }
}
