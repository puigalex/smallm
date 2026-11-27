//! Bucle agéntico: streaming → tool-calls → permisos → ejecución → reenvío.
//!
//! Corre dentro de la tarea spawn de la TUI (nunca en el bucle de eventos).
//! La TUI solo recibe `AgentEvent`s: deltas para pintar, mensajes nuevos
//! para el historial y peticiones de permiso que responde por `oneshot`
//! (automáticamente si un grant cubre la ruta; con modal si no).
//!
//! Cancelación: abortar la tarea (Esc×2) corta el bucle en cualquier punto;
//! `sanitize_history` limpia `tool_calls` huérfanas antes del siguiente
//! request para que ningún backend rechace el historial.

use std::path::PathBuf;

use futures::stream::StreamExt;
use tokio::sync::{mpsc, oneshot};

use crate::provider::{
    ChatChunk, ChatMessage, ChatRequest, ContextLimitError, Provider, Role, StreamStats, ToolCall,
};
use crate::tools::{self, Access, perms};

/// Evento del agent hacia la TUI.
pub enum AgentEvent {
    Delta(String),
    Thinking(String),
    Stats(StreamStats),
    /// Mensajes intermedios ya cerrados (assistant con tool_calls,
    /// resultados de herramienta). La TUI los añade al historial y
    /// descarta lo acumulado en `current_response`.
    NewMessages(Vec<ChatMessage>),
    /// Herramienta a punto de ejecutarse (barra de estado).
    ToolStart(String),
    /// El backend rechazó el request: el historial no cabe en la ventana
    /// de contexto. La TUI abre el modal de recuperación (borrar historial
    /// o cambiar de modelo); el error no entra al historial del chat.
    ContextLimit(String),
    /// Permiso pendiente; la TUI responde por el `oneshot`.
    AskPermission {
        request: PermissionRequest,
        reply: oneshot::Sender<Decision>,
    },
    Done,
    Error(String),
}

/// Respuesta de la TUI a una petición de permiso.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Solo esta llamada.
    Once,
    /// Grant de carpeta (fs) o por nombre (web); la TUI lo persiste.
    Always,
    Deny,
}

/// Datos de la llamada que la TUI muestra en el modal de permiso.
#[derive(Debug)]
pub struct PermissionRequest {
    pub tool: String,
    /// Argumentos en forma legible (resumen).
    pub summary: String,
    /// Ruta objetivo (herramientas de filesystem).
    pub target: Option<PathBuf>,
    /// Acceso de escritura (vs lectura).
    pub write: bool,
    /// Carpeta que cubriría el "siempre" (incl. subcarpetas).
    pub grant_dir: Option<PathBuf>,
    /// Preview multilínea para el modal (p. ej. contenido a escribir).
    pub preview: Option<String>,
}

/// Ejecuta la conversación con herramientas hasta que el modelo responda
/// sin tool-calls o se alcance `max_turns` (el turno siguiente se pide sin
/// `tools` para forzar un cierre con texto).
pub async fn run(
    provider: Box<dyn Provider>,
    mut req: ChatRequest,
    max_turns: usize,
    result_max_chars: usize,
    tx: mpsc::UnboundedSender<AgentEvent>,
) {
    sanitize_history(&mut req.messages);
    let base_tools = req.tools.clone();

    for turn in 0.. {
        // Turno de cierre: sin herramientas, el modelo debe responder texto.
        req.tools = if turn >= max_turns {
            Vec::new()
        } else {
            base_tools.clone()
        };

        let mut content = String::new();
        let mut thinking = String::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut stream = provider.chat_stream(req.clone());
        while let Some(item) = stream.next().await {
            let ev = match item {
                Ok(ChatChunk::Delta(d)) => {
                    content.push_str(&d);
                    AgentEvent::Delta(d)
                }
                Ok(ChatChunk::Thinking(t)) => {
                    thinking.push_str(&t);
                    AgentEvent::Thinking(t)
                }
                Ok(ChatChunk::Stats(s)) => AgentEvent::Stats(s),
                Ok(ChatChunk::ToolCalls(c)) => {
                    calls = c;
                    continue;
                }
                Ok(ChatChunk::Done) => break,
                Err(e) => {
                    // Contexto lleno es un caso recuperable: viaja tipado para
                    // que la TUI ofrezca opciones en vez de un error genérico.
                    if let Some(cl) = e.downcast_ref::<ContextLimitError>() {
                        let _ = tx.send(AgentEvent::ContextLimit(cl.detail.clone()));
                    } else {
                        let _ = tx.send(AgentEvent::Error(e.to_string()));
                    }
                    return;
                }
            };
            if tx.send(ev).is_err() {
                return; // TUI cerrada
            }
        }

        if calls.is_empty() {
            let _ = tx.send(AgentEvent::Done);
            return;
        }
        if turn >= max_turns {
            let _ = tx.send(AgentEvent::Error(format!(
                "límite de {max_turns} turnos de herramientas alcanzado"
            )));
            return;
        }

        // Cierra el turno del assistant (con sus llamadas) y lo publica.
        let assistant = ChatMessage {
            thinking: (!thinking.is_empty()).then(|| thinking.clone()),
            tool_calls: Some(calls.clone()),
            ..ChatMessage::new(Role::Assistant, content.clone())
        };
        req.messages.push(assistant.clone());
        if tx.send(AgentEvent::NewMessages(vec![assistant])).is_err() {
            return;
        }

        for call in calls {
            let request = permission_request(&call);
            let summary = format!("{}({})", call.name, request.summary);
            if tx.send(AgentEvent::ToolStart(summary)).is_err() {
                return;
            }
            let (reply_tx, reply_rx) = oneshot::channel();
            if tx
                .send(AgentEvent::AskPermission {
                    request,
                    reply: reply_tx,
                })
                .is_err()
            {
                return;
            }
            let decision = match reply_rx.await {
                Ok(d) => d,
                Err(_) => return, // TUI cerrada o cancelación
            };

            let result = match decision {
                Decision::Deny => Err("permiso denegado por el usuario".to_string()),
                _ => tools::execute(&call.name, &call.arguments).await,
            };
            let text = match result {
                Ok(t) => t,
                Err(e) => format!("error: {e}"),
            };
            let text = truncate_chars(&text, result_max_chars);
            let tool_msg = ChatMessage {
                tool_call_id: Some(call.id.clone()),
                tool_name: Some(call.name.clone()),
                ..ChatMessage::new(Role::Tool, text)
            };
            req.messages.push(tool_msg.clone());
            if tx.send(AgentEvent::NewMessages(vec![tool_msg])).is_err() {
                return;
            }
        }
    }
}

/// Construye la petición de permiso de una llamada (rutas fs resueltas).
fn permission_request(call: &ToolCall) -> PermissionRequest {
    let info = tools::info(&call.name);
    let write = info.as_ref().and_then(|i| i.access) == Some(Access::Write);
    let target = if info.as_ref().and_then(|i| i.access).is_some() {
        call.arguments
            .get("path")
            .and_then(|p| p.as_str())
            .map(perms::resolve)
    } else {
        None
    };
    let grant_dir = target
        .as_ref()
        .and_then(|t| perms::grant_dir(&call.name, t));
    // Resumen legible: la ruta en herramientas fs; JSON compacto en el resto.
    let summary = match (&target, call.arguments.get("path").and_then(|p| p.as_str())) {
        (Some(t), Some(_)) => {
            let mut s = perms::display_path(t);
            if call.name == "write_file"
                && let Some(c) = call.arguments.get("content").and_then(|c| c.as_str())
            {
                s.push_str(&format!(" ({} bytes)", c.len()));
            }
            s
        }
        _ => summarize_args(&call.arguments),
    };
    let preview = (call.name == "write_file").then(|| write_preview(&call.arguments));
    PermissionRequest {
        tool: call.name.clone(),
        summary,
        target,
        write,
        grant_dir,
        preview,
    }
}

/// Preview del contenido a escribir: tamaño + primeras líneas recortadas.
fn write_preview(args: &serde_json::Value) -> String {
    let content = args.get("content").and_then(|c| c.as_str()).unwrap_or("");
    let mut out = format!(
        "{} bytes · {} líneas",
        content.len(),
        content.lines().count()
    );
    let mut lines = content.lines();
    for l in lines.by_ref().take(5) {
        out.push_str(&format!("\n  {}", clip(l, 60)));
    }
    if lines.next().is_some() {
        out.push_str("\n  …");
    }
    out
}

/// Recorta a `max` caracteres con elipsis (sin nota de truncado).
fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut = s.char_indices().nth(max).map(|(i, _)| i).unwrap_or(s.len());
    format!("{}…", &s[..cut])
}

/// Argumentos como JSON compacto, recortado para el modal/estado.
fn summarize_args(args: &serde_json::Value) -> String {
    let s = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_string());
    truncate_chars(&s, 160)
}

/// Recorta por caracteres (no bytes) y anuncia el total.
pub fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let cut = text
        .char_indices()
        .nth(max)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    format!(
        "{}\n… (truncado: {} caracteres en total)",
        &text[..cut],
        text.chars().count()
    )
}

/// Elimina del historial las `tool_calls` sin resultado y los resultados
/// sin llamada (p. ej. tras cancelar a media ejecución). Ambos backends
/// rechazan un historial con pares huérfanos.
pub fn sanitize_history(msgs: &mut Vec<ChatMessage>) {
    let result_ids: Vec<String> = msgs
        .iter()
        .filter(|m| m.role == Role::Tool)
        .filter_map(|m| m.tool_call_id.clone())
        .collect();

    let mut called_ids: Vec<String> = Vec::new();
    for m in msgs.iter_mut() {
        if m.role == Role::Assistant
            && let Some(calls) = &mut m.tool_calls
        {
            calls.retain(|c| result_ids.contains(&c.id));
            if calls.is_empty() {
                m.tool_calls = None;
            } else {
                called_ids.extend(calls.iter().map(|c| c.id.clone()));
            }
        }
    }
    msgs.retain(|m| match m.role {
        Role::Tool => m
            .tool_call_id
            .as_ref()
            .is_some_and(|id| called_ids.contains(id)),
        // Assistant vacío que perdió sus llamadas: fuera.
        Role::Assistant => m.tool_calls.is_some() || !m.content.is_empty() || m.thinking.is_some(),
        _ => true,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{ChatChunk, ModelInfo, ToolSpec};
    use futures::future::BoxFuture;
    use futures::stream::BoxStream;
    use std::sync::{Arc, Mutex};

    #[test]
    fn truncate_is_char_safe() {
        assert_eq!(truncate_chars("corto", 10), "corto");
        let t = truncate_chars("abcdefgh", 3);
        assert!(t.starts_with("abc\n"));
        assert!(t.contains("8 caracteres"));
        // Multibyte: no parte un carácter por la mitad.
        let t = truncate_chars("漢字漢字", 2);
        assert!(t.starts_with("漢字\n"));
    }

    fn assistant_with_calls(ids: &[&str]) -> ChatMessage {
        ChatMessage {
            tool_calls: Some(
                ids.iter()
                    .map(|id| ToolCall {
                        id: id.to_string(),
                        name: "read_file".to_string(),
                        arguments: serde_json::json!({}),
                    })
                    .collect(),
            ),
            ..ChatMessage::new(Role::Assistant, "")
        }
    }

    fn tool_result(id: &str) -> ChatMessage {
        ChatMessage {
            tool_call_id: Some(id.to_string()),
            tool_name: Some("read_file".to_string()),
            ..ChatMessage::new(Role::Tool, "ok")
        }
    }

    #[test]
    fn sanitize_drops_orphan_calls_and_results() {
        let mut msgs = vec![
            ChatMessage::new(Role::User, "hola"),
            assistant_with_calls(&["a", "b"]), // solo "a" tiene resultado
            tool_result("a"),
            tool_result("z"), // huérfano
        ];
        sanitize_history(&mut msgs);
        assert_eq!(msgs.len(), 3);
        let calls = msgs[1].tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "a");
    }

    #[test]
    fn sanitize_drops_empty_assistant_after_cancel() {
        let mut msgs = vec![
            ChatMessage::new(Role::User, "hola"),
            assistant_with_calls(&["a"]), // sin resultados → mensaje vacío
        ];
        sanitize_history(&mut msgs);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::User);
    }

    #[test]
    fn sanitize_keeps_complete_pairs() {
        let mut msgs = vec![
            assistant_with_calls(&["a"]),
            tool_result("a"),
            ChatMessage::new(Role::Assistant, "listo"),
        ];
        let before = msgs.len();
        sanitize_history(&mut msgs);
        assert_eq!(msgs.len(), before);
    }

    #[test]
    fn permission_request_resolves_fs_target() {
        let call = ToolCall {
            id: "call_0".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({"path": "/tmp/x.txt"}),
        };
        let r = permission_request(&call);
        assert_eq!(r.tool, "read_file");
        assert!(!r.write);
        assert_eq!(
            r.target,
            Some(perms::canonical_target(&PathBuf::from("/tmp/x.txt")))
        );
        assert_eq!(
            r.grant_dir,
            Some(perms::canonical_target(&PathBuf::from("/tmp")))
        );
        assert!(r.summary.contains("/tmp/x.txt"));
        assert!(r.preview.is_none());
    }

    #[test]
    fn permission_request_write_has_preview() {
        let call = ToolCall {
            id: "call_0".to_string(),
            name: "write_file".to_string(),
            arguments: serde_json::json!({
                "path": "/tmp/x.txt",
                "content": "l1\nl2\nl3\nl4\nl5\nl6\nl7"
            }),
        };
        let r = permission_request(&call);
        assert!(r.write);
        assert_eq!(
            r.grant_dir,
            Some(perms::canonical_target(&PathBuf::from("/tmp")))
        );
        assert!(r.summary.contains("/tmp/x.txt"));
        assert!(r.summary.contains("bytes"));
        let p = r.preview.unwrap();
        assert!(p.contains("7 líneas"));
        assert!(p.contains("l1"));
        assert!(p.contains("l5"));
        assert!(!p.contains("l7")); // preview: solo 5 líneas
        assert!(p.contains('…'));
    }

    /// Provider guionizado: devuelve un turno predefinido por request y
    /// graba los requests recibidos.
    struct Scripted {
        turns: Mutex<Vec<Vec<ChatChunk>>>,
        requests: Arc<Mutex<Vec<ChatRequest>>>,
    }

    impl Provider for Scripted {
        fn list_models(&self) -> BoxFuture<'_, anyhow::Result<Vec<ModelInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn chat_stream(&self, req: ChatRequest) -> BoxStream<'static, anyhow::Result<ChatChunk>> {
            self.requests.lock().unwrap().push(req);
            let turn = self.turns.lock().unwrap().remove(0);
            futures::stream::iter(turn.into_iter().map(Ok)).boxed()
        }
    }

    /// Integración: turno 1 pide list_dir, se aprueba, se ejecuta de verdad
    /// sobre un temporal; turno 2 cierra con texto. Verifica eventos y el
    /// historial reenviado (assistant con tool_calls + resultado tool).
    #[tokio::test]
    async fn loop_executes_tool_and_feeds_result_back() {
        let dir = std::env::temp_dir().join(format!("smallm-agent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "hola").unwrap();

        let call = ToolCall {
            id: "call_0".to_string(),
            name: "list_dir".to_string(),
            arguments: serde_json::json!({"path": dir.to_str().unwrap()}),
        };
        let scripted = Scripted {
            turns: Mutex::new(vec![
                vec![
                    ChatChunk::Delta("voy a listar".to_string()),
                    ChatChunk::ToolCalls(vec![call]),
                    ChatChunk::Done,
                ],
                vec![ChatChunk::Delta("hecho".to_string()), ChatChunk::Done],
            ]),
            requests: Arc::new(Mutex::new(Vec::new())),
        };
        let requests = scripted.requests.clone();

        let req = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::new(Role::User, "lista el dir")],
            context_window: Some(4096),
            keep_alive: None,
            think: None,
            tools: vec![ToolSpec {
                name: "list_dir".to_string(),
                description: "lista".to_string(),
                parameters: serde_json::json!({"type": "object"}),
            }],
        };

        let (tx, mut rx) = mpsc::unbounded_channel();
        let agent = tokio::spawn(run(Box::new(scripted), req, 8, 8000, tx));

        // Responde permisos y recoge eventos hasta Done.
        let mut events: Vec<String> = Vec::new();
        let mut tool_result_content = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::AskPermission { request, reply } => {
                    assert_eq!(request.tool, "list_dir");
                    assert_eq!(request.grant_dir, Some(perms::canonical_target(&dir)));
                    let _ = reply.send(Decision::Once);
                    events.push("ask".to_string());
                }
                AgentEvent::NewMessages(msgs) => {
                    for m in msgs {
                        if m.role == Role::Tool {
                            tool_result_content = m.content;
                        }
                        events.push(format!("msg:{}", m.role.as_str()));
                    }
                }
                AgentEvent::Done => {
                    events.push("done".to_string());
                    break;
                }
                AgentEvent::Error(e) => panic!("error inesperado: {e}"),
                _ => {}
            }
        }
        agent.await.unwrap();

        assert_eq!(events, vec!["msg:assistant", "ask", "msg:tool", "done"]);
        assert!(tool_result_content.contains("a.txt"));

        // El segundo request lleva el par assistant(tool_calls) + tool.
        let reqs = requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        let second = &reqs[1];
        assert!(
            second.messages.iter().any(|m| m.role == Role::Assistant
                && m.tool_calls.as_ref().is_some_and(|c| c.len() == 1))
        );
        assert!(second.messages.iter().any(|m| m.role == Role::Tool
            && m.tool_call_id.as_deref() == Some("call_0")
            && m.tool_name.as_deref() == Some("list_dir")));
        // El thinking/content del turno intermedio no se reenvía como texto suelto.
        assert_eq!(second.tools.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn write_file_executes_after_approval() {
        let dir = std::env::temp_dir().join(format!("smallm-agent-w-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("nuevo").join("out.txt");

        let scripted = Scripted {
            turns: Mutex::new(vec![
                vec![
                    ChatChunk::ToolCalls(vec![ToolCall {
                        id: "w0".to_string(),
                        name: "write_file".to_string(),
                        arguments: serde_json::json!({
                            "path": target.to_str().unwrap(),
                            "content": "hola desde el agent"
                        }),
                    }]),
                    ChatChunk::Done,
                ],
                vec![ChatChunk::Delta("escrito".to_string()), ChatChunk::Done],
            ]),
            requests: Arc::new(Mutex::new(Vec::new())),
        };
        let req = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::new(Role::User, "escribe")],
            context_window: None,
            keep_alive: None,
            think: None,
            tools: Vec::new(),
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let agent = tokio::spawn(run(Box::new(scripted), req, 8, 8000, tx));
        let mut result = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::AskPermission { request, reply } => {
                    assert!(request.write);
                    assert!(request.preview.is_some());
                    assert_eq!(
                        request.grant_dir,
                        Some(perms::canonical_target(target.parent().unwrap()))
                    );
                    let _ = reply.send(Decision::Once);
                }
                AgentEvent::NewMessages(msgs) => {
                    for m in msgs {
                        if m.role == Role::Tool {
                            result = m.content;
                        }
                    }
                }
                AgentEvent::Done => break,
                AgentEvent::Error(e) => panic!("error inesperado: {e}"),
                _ => {}
            }
        }
        agent.await.unwrap();
        assert!(result.contains("escrito"));
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "hola desde el agent"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn deny_feeds_error_back_without_executing() {
        let scripted = Scripted {
            turns: Mutex::new(vec![
                vec![
                    ChatChunk::ToolCalls(vec![ToolCall {
                        id: "c".to_string(),
                        name: "read_file".to_string(),
                        arguments: serde_json::json!({"path": "/no/existe"}),
                    }]),
                    ChatChunk::Done,
                ],
                vec![ChatChunk::Delta("entendido".to_string()), ChatChunk::Done],
            ]),
            requests: Arc::new(Mutex::new(Vec::new())),
        };
        let requests = scripted.requests.clone();
        let req = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::new(Role::User, "lee")],
            context_window: None,
            keep_alive: None,
            think: None,
            tools: Vec::new(),
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let agent = tokio::spawn(run(Box::new(scripted), req, 8, 8000, tx));
        let mut denied = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::AskPermission { reply, .. } => {
                    let _ = reply.send(Decision::Deny);
                }
                AgentEvent::NewMessages(msgs) => {
                    for m in msgs {
                        if m.role == Role::Tool {
                            denied = m.content;
                        }
                    }
                }
                AgentEvent::Done => break,
                AgentEvent::Error(e) => panic!("error inesperado: {e}"),
                _ => {}
            }
        }
        agent.await.unwrap();
        assert!(denied.contains("denegado"));
        let reqs = requests.lock().unwrap();
        assert!(
            reqs[1]
                .messages
                .iter()
                .any(|m| m.content.contains("denegado"))
        );
    }

    #[tokio::test]
    async fn max_turns_forces_text_closing() {
        // max_turns = 0: el primer turno ya va sin tools.
        let scripted = Scripted {
            turns: Mutex::new(vec![vec![
                ChatChunk::Delta("cierro".to_string()),
                ChatChunk::Done,
            ]]),
            requests: Arc::new(Mutex::new(Vec::new())),
        };
        let requests = scripted.requests.clone();
        let req = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::new(Role::User, "x")],
            context_window: None,
            keep_alive: None,
            think: None,
            tools: vec![ToolSpec {
                name: "list_dir".to_string(),
                description: "d".to_string(),
                parameters: serde_json::json!({}),
            }],
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let agent = tokio::spawn(run(Box::new(scripted), req, 0, 8000, tx));
        while let Some(ev) = rx.recv().await {
            if matches!(ev, AgentEvent::Done | AgentEvent::Error(_)) {
                break;
            }
        }
        agent.await.unwrap();
        assert!(requests.lock().unwrap()[0].tools.is_empty());
    }

    /// Provider que falla con el error tipado de contexto lleno (lo que
    /// produce `provider::chat_response` ante el rechazo de llama-server).
    struct ContextFail;

    impl Provider for ContextFail {
        fn list_models(&self) -> BoxFuture<'_, anyhow::Result<Vec<ModelInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn chat_stream(&self, _req: ChatRequest) -> BoxStream<'static, anyhow::Result<ChatChunk>> {
            futures::stream::once(async {
                Err(anyhow::Error::new(ContextLimitError {
                    detail:
                        "request (19655 tokens) exceeds the available context size (16384 tokens)"
                            .to_string(),
                }))
            })
            .boxed()
        }
    }

    /// El error de contexto llena viaja como `ContextLimit` (no como Error
    /// genérico) y el agent termina sin reintentar ni más requests.
    #[tokio::test]
    async fn context_limit_error_surfaces_as_context_limit_event() {
        let req = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::new(Role::User, "investiga")],
            context_window: Some(16384),
            keep_alive: None,
            think: None,
            tools: Vec::new(),
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let agent = tokio::spawn(run(Box::new(ContextFail), req, 8, 8000, tx));

        let mut events: Vec<AgentEvent> = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        agent.await.unwrap();

        assert_eq!(events.len(), 1);
        match &events[0] {
            AgentEvent::ContextLimit(detail) => {
                assert!(detail.contains("19655 tokens"));
                assert!(detail.contains("16384 tokens"));
            }
            _ => panic!("el error de contexto debe viajar como ContextLimit"),
        }
    }
}
