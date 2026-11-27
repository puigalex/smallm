//! Lector mínimo del header GGUF: solo la sección de metadata, nunca los
//! tensores. Extrae el contexto nativo del modelo (`{arch}.context_length`)
//! para el picker de contexto de la TUI.
//!
//! Spec: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md> (v2/v3).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// Metadata mínima del header GGUF que nos interesa.
struct Meta {
    ctx: Option<usize>,
    /// La plantilla de chat menciona `tools` (heurística de tool-calling).
    tools: bool,
}

/// Contexto nativo declarado en el metadata de un `.gguf`
/// (`{arch}.context_length`). `None` si el archivo no es GGUF, está
/// truncado o no declara la clave.
pub fn context_length(path: &Path) -> Option<usize> {
    read_meta(path)?.ctx
}

/// Heurística de soporte de tool-calling: la plantilla Jinja del GGUF
/// (`tokenizer.chat_template`, string o array de strings) menciona `tools`.
/// Los `.gguf` no reportan capabilities como Ollama; sin plantilla con
/// tools, `llama-server --jinja` no emitirá tool-calls.
pub fn supports_tools(path: &Path) -> bool {
    read_meta(path).map(|m| m.tools).unwrap_or(false)
}

fn read_meta(path: &Path) -> Option<Meta> {
    let file = File::open(path).ok()?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32(&mut r)?;
    if version < 2 {
        return None;
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;
    if kv_count == 0 || kv_count > 100_000 {
        return None;
    }

    let mut arch: Option<String> = None;
    // Valores de cada `<x>.context_length` visto, por prefijo `x`.
    let mut ctx_by_prefix: HashMap<String, usize> = HashMap::new();
    let mut tools = false;

    for _ in 0..kv_count {
        let key = read_string(&mut r)?;
        let ty = read_u32(&mut r)?;
        if key == "general.architecture" {
            arch = if ty == 8 {
                read_string(&mut r)
            } else {
                skip_value(&mut r, ty, 0)?;
                None
            };
        } else if key == "tokenizer.chat_template" {
            match ty {
                8 => {
                    if let Some(s) = read_string(&mut r) {
                        tools |= s.contains("tools");
                    }
                }
                9 => {
                    // Array de plantillas (p. ej. modos "default"/"tool_use").
                    let elem = read_u32(&mut r)?;
                    let count = read_u64(&mut r)?;
                    if count > 10_000_000 {
                        return None;
                    }
                    for _ in 0..count {
                        if elem == 8 {
                            if let Some(s) = read_string(&mut r) {
                                tools |= s.contains("tools");
                            }
                        } else {
                            skip_value(&mut r, elem, 1)?;
                        }
                    }
                }
                _ => {
                    skip_value(&mut r, ty, 0)?;
                }
            }
        } else if let Some(prefix) = key.strip_suffix(".context_length") {
            if is_int_type(ty) {
                if let Some(v) = read_int(&mut r, ty)
                    && v > 0
                    && v <= 10_000_000
                {
                    ctx_by_prefix.insert(prefix.to_string(), v);
                }
            } else {
                skip_value(&mut r, ty, 0)?;
            }
        } else {
            skip_value(&mut r, ty, 0)?;
        }
    }

    let ctx = if let Some(a) = &arch {
        let full = format!("{a}.context_length");
        ctx_by_prefix.get(&full).copied().or_else(|| {
            // Sin arquitectura declarada: primer `<x>.context_length` cuyo
            // prefijo no tiene puntos (un prefijo como `gemma4.vision` es un
            // sub-bloque multimodal, no el modelo).
            ctx_by_prefix
                .iter()
                .find(|(k, _)| !k.is_empty() && !k.contains('.'))
                .map(|(_, v)| *v)
        })
    } else {
        ctx_by_prefix
            .iter()
            .find(|(k, _)| !k.is_empty() && !k.contains('.'))
            .map(|(_, v)| *v)
    };
    Some(Meta { ctx, tools })
}

fn is_int_type(ty: u32) -> bool {
    matches!(ty, 0 | 1 | 2 | 3 | 4 | 5 | 10 | 11)
}

fn read_u8(r: &mut impl Read) -> Option<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).ok()?;
    Some(b[0])
}

fn read_u16(r: &mut impl Read) -> Option<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).ok()?;
    Some(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_string(r: &mut impl Read) -> Option<String> {
    let len = read_u64(r)?;
    if len > 64 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// Lee un valor entero (sin signo, o con signo ≥ 0) ya ancho a `usize`.
fn read_int(r: &mut impl Read, ty: u32) -> Option<usize> {
    let v = match ty {
        0 => read_u8(r)? as u64,
        2 => read_u16(r)? as u64,
        4 => read_u32(r)? as u64,
        10 => read_u64(r)?,
        1 => {
            let v = read_u8(r)? as i8;
            if v < 0 {
                return None;
            }
            v as u64
        }
        3 => {
            let v = read_u16(r)? as i16;
            if v < 0 {
                return None;
            }
            v as u64
        }
        5 => {
            let v = read_u32(r)? as i32;
            if v < 0 {
                return None;
            }
            v as u64
        }
        11 => {
            let v = read_u64(r)? as i64;
            if v < 0 {
                return None;
            }
            v as u64
        }
        _ => return None,
    };
    usize::try_from(v).ok()
}

/// Descarta el valor de un KV sin interpretarlo (con límites anti-corrupción).
fn skip_value(r: &mut impl Read, ty: u32, depth: u32) -> Option<()> {
    if depth > 8 {
        return None;
    }
    match ty {
        0 | 1 | 7 => skip(r, 1),
        2 | 3 => skip(r, 2),
        4 | 5 | 6 => skip(r, 4),
        10 | 11 | 12 => skip(r, 8),
        8 => {
            let len = read_u64(r)?;
            if len > 64 * 1024 * 1024 {
                return None;
            }
            skip(r, len)
        }
        9 => {
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            if count > 10_000_000 {
                return None;
            }
            for _ in 0..count {
                skip_value(r, elem, depth + 1)?;
            }
            Some(())
        }
        _ => None,
    }
}

fn skip(r: &mut impl Read, n: u64) -> Option<()> {
    let mut t = r.take(n);
    std::io::copy(&mut t, &mut std::io::sink()).ok()?;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn kv_string(key: &str, val: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key.as_bytes());
        b.extend_from_slice(&8u32.to_le_bytes()); // STRING
        b.extend_from_slice(&(val.len() as u64).to_le_bytes());
        b.extend_from_slice(val.as_bytes());
        b
    }

    fn kv_u32(key: &str, val: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key.as_bytes());
        b.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        b.extend_from_slice(&val.to_le_bytes());
        b
    }

    fn gguf(kvs: &[Vec<u8>]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes()); // versión
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            b.extend_from_slice(kv);
        }
        b
    }

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("smallm-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    #[test]
    fn reads_arch_context_length() {
        let p = tmp("gguf-ctx");
        std::fs::write(
            &p,
            gguf(&[
                kv_string("general.architecture", "llama"),
                kv_u32("llama.context_length", 8192),
            ]),
        )
        .unwrap();
        assert_eq!(context_length(&p), Some(8192));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn falls_back_without_architecture() {
        let p = tmp("gguf-noarch");
        std::fs::write(
            &p,
            gguf(&[
                kv_string("general.name", "x"),
                kv_u32("qwen2.context_length", 32768),
            ]),
        )
        .unwrap();
        assert_eq!(context_length(&p), Some(32768));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn skips_arrays_before_ctx() {
        // `tokenizer.ggml.tokens` tipo ARRAY de 2 u32, antes del ctx.
        let mut arr = Vec::new();
        arr.extend_from_slice(&(b"tokens".len() as u64).to_le_bytes());
        arr.extend_from_slice(b"tokens");
        arr.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        arr.extend_from_slice(&4u32.to_le_bytes()); // elem UINT32
        arr.extend_from_slice(&2u64.to_le_bytes()); // count
        arr.extend_from_slice(&1u32.to_le_bytes());
        arr.extend_from_slice(&2u32.to_le_bytes());

        let p = tmp("gguf-array");
        std::fs::write(
            &p,
            gguf(&[
                kv_string("general.architecture", "llama"),
                arr,
                kv_u32("llama.context_length", 4096),
            ]),
        )
        .unwrap();
        assert_eq!(context_length(&p), Some(4096));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn none_on_truncated_or_missing() {
        let p1 = tmp("gguf-trunc");
        std::fs::write(&p1, b"GGUF\x03\x00\x00").unwrap();
        assert_eq!(context_length(&p1), None);
        let _ = std::fs::remove_file(&p1);

        let p2 = tmp("gguf-badmagic");
        std::fs::write(&p2, b"NOTGGUF").unwrap();
        assert_eq!(context_length(&p2), None);
        let _ = std::fs::remove_file(&p2);

        let p3 = tmp("gguf-nokey");
        std::fs::write(&p3, gguf(&[kv_string("general.architecture", "llama")])).unwrap();
        assert_eq!(context_length(&p3), None);
        let _ = std::fs::remove_file(&p3);
    }

    #[test]
    fn supports_tools_from_template_string() {
        let p = tmp("gguf-tools");
        std::fs::write(
            &p,
            gguf(&[
                kv_string("general.architecture", "qwen3"),
                kv_u32("qwen3.context_length", 4096),
                kv_string(
                    "tokenizer.chat_template",
                    "{% if tools %}{{ tools }}{% endif %}",
                ),
            ]),
        )
        .unwrap();
        assert!(supports_tools(&p));
        assert_eq!(context_length(&p), Some(4096));
        let _ = std::fs::remove_file(&p);

        let p2 = tmp("gguf-notools");
        std::fs::write(
            &p2,
            gguf(&[kv_string("tokenizer.chat_template", "plain template")]),
        )
        .unwrap();
        assert!(!supports_tools(&p2));
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn supports_tools_from_template_array() {
        // Array de strings (modos de plantilla): basta que uno mencione tools.
        let mut arr = Vec::new();
        arr.extend_from_slice(&(b"tokenizer.chat_template".len() as u64).to_le_bytes());
        arr.extend_from_slice(b"tokenizer.chat_template");
        arr.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        arr.extend_from_slice(&8u32.to_le_bytes()); // elem STRING
        arr.extend_from_slice(&2u64.to_le_bytes()); // count
        for s in ["default sin nada", "modo tool_use con tools"] {
            arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
            arr.extend_from_slice(s.as_bytes());
        }
        let p = tmp("gguf-tools-arr");
        std::fs::write(&p, gguf(&[arr])).unwrap();
        assert!(supports_tools(&p));
        let _ = std::fs::remove_file(&p);
    }
}
