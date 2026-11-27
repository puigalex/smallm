use async_stream::stream;
use futures::future::BoxFuture;
use futures::stream::{BoxStream, StreamExt};
use reqwest::Client;
use serde::Deserialize;

use crate::provider::{
    ChatChunk, ChatMessage, ChatRequest, ModelInfo, Provider, ProviderKind, Role, StreamStats,
    ToolCall, ToolSpec, chat_response, tools_json,
};

#[derive(Debug, Clone)]
pub struct LlamaCppProvider {
    pub base_url: String,
    client: Client,
}

impl LlamaCppProvider {
    pub fn new(base_url: String) -> Self {
        Self {
            base_url,
            client: Client::new(),
        }
    }
}

/// Serializa un mensaje al formato OpenAI de `/v1/chat/completions`.
/// Los argumentos de `tool_calls` viajan como **string** JSON, y los
/// resultados de herramienta se enlazan con `tool_call_id`.
fn message_json(m: &ChatMessage) -> serde_json::Value {
    let mut v = serde_json::json!({ "role": m.role.as_str(), "content": m.content });
    if let Some(calls) = &m.tool_calls {
        v["tool_calls"] = serde_json::Value::Array(
            calls
                .iter()
                .map(|c| {
                    serde_json::json!({
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": serde_json::to_string(&c.arguments)
                                .unwrap_or_else(|_| "{}".to_string()),
                        }
                    })
                })
                .collect(),
        );
    }
    if m.role == Role::Tool
        && let Some(id) = &m.tool_call_id
    {
        v["tool_call_id"] = serde_json::json!(id);
    }
    v
}

/// Fragmento acumulado de una `tool_call` del streaming OpenAI: el nombre
/// y los argumentos llegan troceados en varios `delta.tool_calls`.
#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    args: String,
}

/// Acumula los fragmentos de `delta.tool_calls` por su `index`.
fn accumulate_tool_calls(delta: &serde_json::Value, partial: &mut Vec<PartialCall>) {
    let Some(arr) = delta.get("tool_calls").and_then(|c| c.as_array()) else {
        return;
    };
    for tc in arr {
        let idx = tc
            .get("index")
            .and_then(|i| i.as_u64())
            .unwrap_or(partial.len() as u64) as usize;
        while partial.len() <= idx {
            partial.push(PartialCall::default());
        }
        let p = &mut partial[idx];
        if let Some(id) = tc.get("id").and_then(|i| i.as_str()) {
            p.id.push_str(id);
        }
        if let Some(f) = tc.get("function") {
            if let Some(n) = f.get("name").and_then(|n| n.as_str()) {
                p.name.push_str(n);
            }
            if let Some(a) = f.get("arguments").and_then(|a| a.as_str()) {
                p.args.push_str(a);
            }
        }
    }
}

/// Cierra los fragmentos: parsea los argumentos y sintetiza ids si faltan.
fn finish_calls(partial: Vec<PartialCall>) -> Vec<ToolCall> {
    partial
        .into_iter()
        .enumerate()
        .filter(|(_, p)| !p.name.is_empty())
        .map(|(i, p)| ToolCall {
            id: if p.id.is_empty() {
                format!("call_{i}")
            } else {
                p.id
            },
            name: p.name,
            arguments: serde_json::from_str(&p.args).unwrap_or_else(|_| serde_json::json!({})),
        })
        .collect()
}

/// Cuerpo de `/v1/chat/completions`. `think` se traduce a los parámetros que
/// entiende `llama-server`: `enable_thinking` (plantilla Jinja) y
/// `reasoning_budget_tokens` (0 fuerza el cierre inmediato del pensamiento).
fn request_body(
    model: &str,
    messages: &[serde_json::Value],
    think: Option<bool>,
    tools: &[ToolSpec],
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": true,
        // El chunk final trae `usage` (y `timings`) para TTFT/TPS.
        "stream_options": { "include_usage": true },
    });
    if let Some(enable) = think {
        body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": enable });
        body["reasoning_budget_tokens"] = serde_json::json!(if enable { -1 } else { 0 });
    }
    if !tools.is_empty() {
        body["tools"] = tools_json(tools);
    }
    body
}

/// Extrae TTFT/TPS del chunk final de `/v1/chat/completions`.
/// `usage` y `timings` son **hermanos** en el mismo chunk (no `usage.timings`),
/// y `prompt_ms`/`predicted_ms` llegan como float. Devuelve `None` en los
/// chunks intermedios (traen `usage: null`).
fn stats_from_final_chunk(v: &serde_json::Value) -> Option<StreamStats> {
    if !v.get("usage").is_some_and(|u| u.is_object()) {
        return None;
    }
    let u64p = |p: &str| v.pointer(p).and_then(|x| x.as_u64());
    let f64p = |p: &str| v.pointer(p).and_then(|x| x.as_f64());
    Some(StreamStats {
        ttft_ms: f64p("/timings/prompt_ms").map(|ms| ms as u64),
        eval_tokens: u64p("/usage/completion_tokens"),
        eval_ms: f64p("/timings/predicted_ms").map(|ms| ms as u64),
    })
}

impl Provider for LlamaCppProvider {
    /// Consulta el modelo cargado en un server ya en marcha. El descubrimiento
    /// de modelos disponibles se hace escaneando `models_dir` (ver
    /// `App::refresh_models`).
    #[allow(dead_code)]
    fn list_models(&self) -> BoxFuture<'_, anyhow::Result<Vec<ModelInfo>>> {
        #[derive(Deserialize)]
        struct ModelsResponse {
            #[serde(default)]
            data: Vec<ModelEntry>,
        }
        #[derive(Deserialize)]
        struct ModelEntry {
            id: String,
        }

        let client = self.client.clone();
        let url = format!("{}/v1/models", self.base_url);
        Box::pin(async move {
            let resp: ModelsResponse = client
                .get(&url)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;

            Ok(resp
                .data
                .into_iter()
                .map(|e| ModelInfo {
                    name: e.id,
                    kind: ProviderKind::LlamaCpp,
                    default_context: None,
                    size_bytes: None,
                    file_path: None,
                    supports_thinking: false,
                    supports_tools: false,
                })
                .collect())
        })
    }

    fn chat_stream(&self, req: ChatRequest) -> BoxStream<'static, anyhow::Result<ChatChunk>> {
        let client = self.client.clone();
        let url = format!("{}/v1/chat/completions", self.base_url);
        let model = req.model;
        let think = req.think;
        let tools = req.tools;
        let messages: Vec<serde_json::Value> = req.messages.iter().map(message_json).collect();

        Box::pin(stream! {
            let body = request_body(&model, &messages, think, &tools);

            let resp = match client.post(&url).json(&body).send().await {
                Ok(r) => match chat_response(r).await {
                    Ok(r) => r,
                    Err(e) => { yield Err(e); return; }
                },
                Err(e) => { yield Err(anyhow::Error::new(e)); return; }
            };

            let mut partial: Vec<PartialCall> = Vec::new();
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
                    let data = line.strip_prefix("data:").map(|s| s.trim()).unwrap_or("");
                    if data.is_empty() { continue; }
                    if data == "[DONE]" {
                        let calls = finish_calls(std::mem::take(&mut partial));
                        if !calls.is_empty() {
                            yield Ok(ChatChunk::ToolCalls(calls));
                        }
                        yield Ok(ChatChunk::Done);
                        return;
                    }
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                        if let Some(stats) = stats_from_final_chunk(&v) {
                            yield Ok(ChatChunk::Stats(stats));
                        }
                        if let Some(delta) = v.pointer("/choices/0/delta") {
                            if think != Some(false)
                                && let Some(r) = delta.get("reasoning_content").and_then(|c| c.as_str())
                                && !r.is_empty()
                            {
                                yield Ok(ChatChunk::Thinking(r.to_string()));
                            }
                            if let Some(c) = delta.get("content").and_then(|c| c.as_str())
                                && !c.is_empty()
                            {
                                yield Ok(ChatChunk::Delta(c.to_string()));
                            }
                            accumulate_tool_calls(delta, &mut partial);
                        }
                    }
                }
            }
            let calls = finish_calls(std::mem::take(&mut partial));
            if !calls.is_empty() {
                yield Ok(ChatChunk::ToolCalls(calls));
            }
            yield Ok(ChatChunk::Done);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        accumulate_tool_calls, finish_calls, message_json, request_body, stats_from_final_chunk,
    };
    use crate::provider::{ChatMessage, Role, ToolCall, ToolSpec};

    #[test]
    fn think_maps_to_reasoning_fields() {
        let on = request_body("m", &[], Some(true), &[]);
        assert_eq!(on["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(on["reasoning_budget_tokens"], -1);

        let off = request_body("m", &[], Some(false), &[]);
        assert_eq!(off["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(off["reasoning_budget_tokens"], 0);

        let auto = request_body("m", &[], None, &[]);
        assert!(auto.get("chat_template_kwargs").is_none());
        assert!(auto.get("reasoning_budget_tokens").is_none());
    }

    #[test]
    fn request_asks_for_usage() {
        let body = request_body("m", &[], None, &[]);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn request_includes_tools_when_present() {
        let tools = vec![ToolSpec {
            name: "list_dir".to_string(),
            description: "lista".to_string(),
            parameters: serde_json::json!({"type": "object"}),
        }];
        let body = request_body("m", &[], None, &tools);
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["function"]["name"], "list_dir");
    }

    #[test]
    fn assistant_tool_calls_use_string_arguments() {
        let m = ChatMessage {
            tool_calls: Some(vec![ToolCall {
                id: "call_0".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "/tmp/x"}),
            }]),
            ..ChatMessage::new(Role::Assistant, "")
        };
        let v = message_json(&m);
        assert_eq!(v["tool_calls"][0]["id"], "call_0");
        // OpenAI espera los argumentos como string JSON.
        assert_eq!(
            v["tool_calls"][0]["function"]["arguments"],
            r#"{"path":"/tmp/x"}"#
        );
    }

    #[test]
    fn tool_result_uses_tool_call_id() {
        let m = ChatMessage {
            tool_call_id: Some("call_0".to_string()),
            tool_name: Some("read_file".to_string()),
            ..ChatMessage::new(Role::Tool, "contenido")
        };
        let v = message_json(&m);
        assert_eq!(v["role"], "tool");
        assert_eq!(v["tool_call_id"], "call_0");
        assert!(v.get("tool_name").is_none());
    }

    /// Fragmentos reales de llama-server: id+nombre en el primer delta,
    /// argumentos troceados en los siguientes, todo con el mismo `index`.
    #[test]
    fn accumulates_fragmented_tool_calls() {
        let chunks = [
            r#"{"tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"read_file","arguments":""}}]}"#,
            r#"{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":"}}]}"#,
            r#"{"tool_calls":[{"index":0,"function":{"arguments":"\"/tmp/x\"}"}}]}"#,
        ];
        let mut partial = Vec::new();
        for c in chunks {
            let v: serde_json::Value = serde_json::from_str(c).unwrap();
            accumulate_tool_calls(&v, &mut partial);
        }
        let calls = finish_calls(partial);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "/tmp/x");
    }

    #[test]
    fn accumulates_parallel_calls_by_index() {
        let chunks = [
            r#"{"tool_calls":[{"index":0,"id":"a","function":{"name":"list_dir","arguments":"{\"path\":\"/a\"}"}}]}"#,
            r#"{"tool_calls":[{"index":1,"id":"b","function":{"name":"read_file","arguments":"{\"path\":\"/b\"}"}}]}"#,
        ];
        let mut partial = Vec::new();
        for c in chunks {
            let v: serde_json::Value = serde_json::from_str(c).unwrap();
            accumulate_tool_calls(&v, &mut partial);
        }
        let calls = finish_calls(partial);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "list_dir");
        assert_eq!(calls[1].name, "read_file");
    }

    #[test]
    fn finish_synthesizes_id_and_empty_args() {
        let mut partial = Vec::new();
        let v: serde_json::Value =
            serde_json::from_str(r#"{"tool_calls":[{"index":0,"function":{"name":"x"}}]}"#)
                .unwrap();
        accumulate_tool_calls(&v, &mut partial);
        let calls = finish_calls(partial);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn delta_without_tool_calls_is_ignored() {
        let v: serde_json::Value = serde_json::from_str(r#"{"content":"hola"}"#).unwrap();
        let mut partial = Vec::new();
        accumulate_tool_calls(&v, &mut partial);
        assert!(partial.is_empty());
    }

    /// Replica el chunk final real de llama-server: `usage` y `timings` son
    /// hermanos, y `prompt_ms`/`predicted_ms` son floats.
    #[test]
    fn parses_final_chunk_stats() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{
                "choices": [],
                "usage": {"completion_tokens": 163, "prompt_tokens": 20, "total_tokens": 183},
                "timings": {
                    "prompt_n": 20, "prompt_ms": 30.958,
                    "predicted_n": 163, "predicted_ms": 2500.5,
                    "predicted_per_second": 65.2
                }
            }"#,
        )
        .unwrap();
        let s = stats_from_final_chunk(&v).unwrap();
        assert_eq!(s.ttft_ms, Some(30)); // 30.958 truncado a ms
        assert_eq!(s.eval_tokens, Some(163));
        assert_eq!(s.eval_ms, Some(2500)); // 2500.5 truncado a ms
    }

    #[test]
    fn ignores_chunks_without_usage_object() {
        // Chunk intermedio con `usage: null`.
        let v: serde_json::Value =
            serde_json::from_str(r#"{"choices":[{"delta":{"content":"hi"}}],"usage":null}"#)
                .unwrap();
        assert!(stats_from_final_chunk(&v).is_none());
    }
}
