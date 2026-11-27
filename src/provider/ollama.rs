use async_stream::stream;
use futures::future::BoxFuture;
use futures::stream::{BoxStream, StreamExt};
use reqwest::Client;
use serde::Deserialize;

use crate::provider::{
    ChatChunk, ChatMessage, ChatRequest, DEFAULT_CTX, ModelInfo, Provider, ProviderKind,
    StreamStats, ToolCall, chat_response, tools_json,
};

#[derive(Debug, Clone)]
pub struct OllamaProvider {
    pub base_url: String,
    client: Client,
}

impl OllamaProvider {
    pub fn new(base_url: String) -> Self {
        Self {
            base_url,
            client: Client::new(),
        }
    }

    pub fn default_url() -> String {
        "http://127.0.0.1:11434".to_string()
    }
}

#[derive(Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<TagModel>,
}

#[derive(Deserialize)]
struct TagModel {
    name: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    details: Option<TagDetails>,
    #[serde(default)]
    capabilities: Vec<String>,
}

#[derive(Deserialize, Default)]
struct TagDetails {
    #[serde(default)]
    context_length: Option<usize>,
}

/// Serializa un mensaje al formato de `/api/chat`. Ollama identifica los
/// resultados de herramienta con `tool_name` (no `tool_call_id`).
fn message_json(m: &ChatMessage) -> serde_json::Value {
    let mut v = serde_json::json!({ "role": m.role.as_str(), "content": m.content });
    if let Some(calls) = &m.tool_calls {
        v["tool_calls"] = serde_json::Value::Array(
            calls
                .iter()
                .map(|c| {
                    serde_json::json!({
                        "type": "function",
                        "function": { "name": c.name, "arguments": c.arguments }
                    })
                })
                .collect(),
        );
    }
    if m.role == crate::provider::Role::Tool
        && let Some(name) = &m.tool_name
    {
        v["tool_name"] = serde_json::json!(name);
    }
    v
}

/// Acumula las `tool_calls` de un chunk de `/api/chat`. Los argumentos
/// llegan como objeto JSON (algunas versiones los mandan como string).
fn tool_calls_from_message(msg: Option<&serde_json::Value>, calls: &mut Vec<ToolCall>) {
    let Some(arr) = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(|c| c.as_array())
    else {
        return;
    };
    for tc in arr {
        let f = tc.get("function");
        let Some(name) = f.and_then(|f| f.get("name")).and_then(|n| n.as_str()) else {
            continue;
        };
        let arguments = match f.and_then(|f| f.get("arguments")).cloned() {
            Some(serde_json::Value::String(s)) => {
                serde_json::from_str(&s).unwrap_or_else(|_| serde_json::json!({}))
            }
            Some(v) => v,
            None => serde_json::json!({}),
        };
        let id = tc
            .get("id")
            .and_then(|i| i.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("call_{}", calls.len()));
        calls.push(ToolCall {
            id,
            name: name.to_string(),
            arguments,
        });
    }
}

impl Provider for OllamaProvider {
    fn list_models(&self) -> BoxFuture<'_, anyhow::Result<Vec<ModelInfo>>> {
        let client = self.client.clone();
        let url = format!("{}/api/tags", self.base_url);
        Box::pin(async move {
            let resp: TagsResponse = client
                .get(&url)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;

            Ok(resp
                .models
                .into_iter()
                .map(|m| {
                    let caps = m.capabilities.clone();
                    let ctx = m.details.as_ref().and_then(|d| d.context_length);
                    ModelInfo {
                        name: m.name,
                        kind: ProviderKind::Ollama,
                        default_context: ctx,
                        size_bytes: m.size,
                        file_path: None,
                        supports_thinking: caps.iter().any(|c| c == "thinking"),
                        supports_tools: caps.iter().any(|c| c == "tools"),
                    }
                })
                .collect())
        })
    }

    fn chat_stream(&self, req: ChatRequest) -> BoxStream<'static, anyhow::Result<ChatChunk>> {
        let client = self.client.clone();
        let url = format!("{}/api/chat", self.base_url);
        let model = req.model;
        let messages: Vec<serde_json::Value> = req.messages.iter().map(message_json).collect();
        let ctx = req.context_window.unwrap_or(DEFAULT_CTX);
        let keep_alive = req.keep_alive.unwrap_or_else(|| "5m".to_string());
        let think = req.think;
        let tools = req.tools;

        Box::pin(stream! {
            let mut body = serde_json::json!({
                "model": model,
                "messages": messages,
                "stream": true,
                "options": { "num_ctx": ctx },
                "keep_alive": keep_alive,
            });
            if let Some(t) = think {
                body["think"] = serde_json::json!(t);
            }
            if !tools.is_empty() {
                body["tools"] = tools_json(&tools);
            }

            let resp = match client.post(&url).json(&body).send().await {
                Ok(r) => match chat_response(r).await {
                    Ok(r) => r,
                    Err(e) => { yield Err(e); return; }
                },
                Err(e) => { yield Err(anyhow::Error::new(e)); return; }
            };

            let mut calls: Vec<ToolCall> = Vec::new();
            let mut byte_stream = resp.bytes_stream();
            let mut buf = String::new();
            while let Some(item) = byte_stream.next().await {
                let chunk = match item {
                    Ok(c) => c,
                    Err(e) => { yield Err(anyhow::Error::new(e)); return; }
                };
                buf.push_str(&String::from_utf8_lossy(&chunk));
                while let Some(pos) = buf.find('\n') {
                    let line: String = buf.drain(..=pos).collect();
                    let line = line.trim();
                    if line.is_empty() { continue; }
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                        let done = v.get("done").and_then(|d| d.as_bool()).unwrap_or(false);
                        let msg = v.get("message");
                        if let Some(t) = msg.and_then(|m| m.get("thinking")).and_then(|t| t.as_str()) {
                            if !t.is_empty() {
                                yield Ok(ChatChunk::Thinking(t.to_string()));
                            }
                        }
                        if let Some(c) = msg.and_then(|m| m.get("content")).and_then(|c| c.as_str()) {
                            if !c.is_empty() {
                                yield Ok(ChatChunk::Delta(c.to_string()));
                            }
                        }
                        tool_calls_from_message(msg, &mut calls);
                        if done {
                            let ns = |k: &str| v.get(k).and_then(|x| x.as_u64());
                            let stats = StreamStats {
                                ttft_ms: match (
                                    ns("load_duration"),
                                    ns("prompt_eval_duration"),
                                ) {
                                    (Some(load), Some(prompt)) => {
                                        Some((load + prompt) / 1_000_000)
                                    }
                                    _ => None,
                                },
                                eval_tokens: ns("eval_count"),
                                eval_ms: ns("eval_duration").map(|d| d / 1_000_000),
                            };
                            yield Ok(ChatChunk::Stats(stats));
                            if !calls.is_empty() {
                                yield Ok(ChatChunk::ToolCalls(std::mem::take(&mut calls)));
                            }
                            yield Ok(ChatChunk::Done);
                            return;
                        }
                    }
                }
            }
            if !calls.is_empty() {
                yield Ok(ChatChunk::ToolCalls(std::mem::take(&mut calls)));
            }
            yield Ok(ChatChunk::Done);
        })
    }
}

// ---- Administración de memoria (modelos cargados) ----

#[derive(Deserialize)]
struct PsResponse {
    #[serde(default)]
    models: Vec<PsModel>,
}

#[derive(Deserialize)]
struct PsModel {
    #[serde(default)]
    name: String,
    #[serde(default)]
    model: String,
}

/// Modelos cargados actualmente en el servidor Ollama (`/api/ps`).
pub async fn loaded_models(base_url: &str) -> anyhow::Result<Vec<String>> {
    let client = Client::new();
    let resp: PsResponse = client
        .get(format!("{base_url}/api/ps"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(resp
        .models
        .into_iter()
        .map(|m| if m.name.is_empty() { m.model } else { m.name })
        .collect())
}

/// Descarga (unload) un modelo para liberar RAM/VRAM (`keep_alive: 0`).
pub async fn unload_model(base_url: &str, model: &str) -> anyhow::Result<()> {
    let client = Client::new();
    let body = serde_json::json!({ "model": model, "keep_alive": 0 });
    client
        .post(format!("{base_url}/api/generate"))
        .json(&body)
        .send()
        .await?
        .error_for_status()?;
    Ok(())
}

/// Precarga un modelo y lo deja residente (request mínima, no-streaming).
/// La llamada no vuelve hasta que Ollama terminó de cargarlo. `ctx` va en
/// `num_ctx` para que cargue ya con la ventana elegida: si el modelo
/// quedara con otro contexto, el primer chat forzaría una recarga.
pub async fn load_model(
    base_url: &str,
    model: &str,
    keep_alive: &str,
    ctx: usize,
) -> anyhow::Result<()> {
    let client = Client::new();
    let body = serde_json::json!({
        "model": model,
        "keep_alive": keep_alive,
        "prompt": "",
        "options": { "num_ctx": ctx },
    });
    client
        .post(format!("{base_url}/api/generate"))
        .json(&body)
        .send()
        .await?
        .error_for_status()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{message_json, tool_calls_from_message};
    use crate::provider::{ChatMessage, Role, ToolCall};

    #[test]
    fn plain_message_serialization() {
        let m = ChatMessage::new(Role::User, "hola");
        let v = message_json(&m);
        assert_eq!(v["role"], "user");
        assert_eq!(v["content"], "hola");
        assert!(v.get("tool_calls").is_none());
    }

    #[test]
    fn assistant_tool_calls_serialization() {
        let m = ChatMessage {
            tool_calls: Some(vec![ToolCall {
                id: "call_0".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "~/x.txt"}),
            }]),
            ..ChatMessage::new(Role::Assistant, "")
        };
        let v = message_json(&m);
        assert_eq!(v["role"], "assistant");
        assert_eq!(v["tool_calls"][0]["function"]["name"], "read_file");
        // Ollama espera los argumentos como objeto, no como string.
        assert_eq!(
            v["tool_calls"][0]["function"]["arguments"]["path"],
            "~/x.txt"
        );
    }

    #[test]
    fn tool_result_uses_tool_name() {
        let m = ChatMessage {
            tool_name: Some("read_file".to_string()),
            tool_call_id: Some("call_0".to_string()),
            ..ChatMessage::new(Role::Tool, "contenido")
        };
        let v = message_json(&m);
        assert_eq!(v["role"], "tool");
        assert_eq!(v["tool_name"], "read_file");
        assert_eq!(v["content"], "contenido");
    }

    /// Chunk real de `/api/chat` con una llamada (argumentos como objeto).
    #[test]
    fn parses_tool_calls_object_arguments() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"message":{"role":"assistant","content":"","tool_calls":[
                {"function":{"name":"list_dir","arguments":{"path":"~/models"}}}
            ]},"done":false}"#,
        )
        .unwrap();
        let mut calls = Vec::new();
        tool_calls_from_message(v.get("message"), &mut calls);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "list_dir");
        assert_eq!(calls[0].arguments["path"], "~/models");
        assert_eq!(calls[0].id, "call_0"); // sintetizado
    }

    #[test]
    fn parses_tool_calls_string_arguments_and_id() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"message":{"tool_calls":[
                {"id":"abc","function":{"name":"read_file","arguments":"{\"path\":\"/tmp/x\"}"}}
            ]}}"#,
        )
        .unwrap();
        let mut calls = Vec::new();
        tool_calls_from_message(v.get("message"), &mut calls);
        assert_eq!(calls[0].id, "abc");
        assert_eq!(calls[0].arguments["path"], "/tmp/x");
    }

    #[test]
    fn ignores_chunks_without_tool_calls() {
        let v: serde_json::Value =
            serde_json::from_str(r#"{"message":{"content":"hola"}}"#).unwrap();
        let mut calls = Vec::new();
        tool_calls_from_message(v.get("message"), &mut calls);
        assert!(calls.is_empty());
        tool_calls_from_message(None, &mut calls);
        assert!(calls.is_empty());
    }
}
