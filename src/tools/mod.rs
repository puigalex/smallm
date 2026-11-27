//! Registro y ejecución de herramientas del chat (tool-calling).
//!
//! Cada herramienta declara su esquema JSON (lo que ve el modelo) y el
//! acceso que necesita. La ejecución devuelve texto plano que el agent
//! loop trunca antes de reenviar al modelo. Los permisos por carpeta
//! viven en `config.tools.dir_grants` (ver `perms`).

pub mod fs;
pub mod perms;

use serde_json::Value;

use crate::config::ToolsConfig;
use crate::provider::ToolSpec;

/// Acceso de filesystem que necesita una herramienta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

/// Definición de una herramienta del registro.
pub struct ToolInfo {
    pub name: &'static str,
    pub description: &'static str,
    /// `None` = herramienta sin filesystem (p. ej. web): su permiso
    /// "siempre" es por nombre (`tools.auto_allow`), no por carpeta.
    pub access: Option<Access>,
    pub parameters: Value,
}

/// Herramientas implementadas. El picker de `/tools` lista esto
/// dinámicamente: las fases siguientes solo añaden entradas aquí.
pub fn registry() -> Vec<ToolInfo> {
    vec![
        ToolInfo {
            name: "list_dir",
            description: "Lista el contenido de un directorio (subcarpetas y archivos con su tamaño).",
            access: Some(Access::Read),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Ruta del directorio (admite ~ inicial)"
                    }
                },
                "required": ["path"]
            }),
        },
        ToolInfo {
            name: "read_file",
            description: "Lee un archivo de texto con números de línea. Usa offset/limit para archivos grandes.",
            access: Some(Access::Read),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Ruta del archivo (admite ~ inicial)"
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Primera línea a leer (1-based; default 1)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Máximo de líneas a leer (default 2000)"
                    }
                },
                "required": ["path"]
            }),
        },
        ToolInfo {
            name: "write_file",
            description: "Escribe o sobrescribe un archivo de texto (crea directorios padre si faltan). Requiere confirmación del usuario.",
            access: Some(Access::Write),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Ruta del archivo a escribir (admite ~ inicial)"
                    },
                    "content": {
                        "type": "string",
                        "description": "Contenido completo del archivo (máx 1 MB)"
                    }
                },
                "required": ["path", "content"]
            }),
        },
    ]
}

/// Busca una herramienta por nombre.
pub fn info(name: &str) -> Option<ToolInfo> {
    registry().into_iter().find(|t| t.name == name)
}

/// Esquemas que se envían al modelo: registro menos las desactivadas.
pub fn specs(cfg: &ToolsConfig) -> Vec<ToolSpec> {
    registry()
        .into_iter()
        .filter(|t| !cfg.disabled.iter().any(|d| d == t.name))
        .map(|t| ToolSpec {
            name: t.name.to_string(),
            description: t.description.to_string(),
            parameters: t.parameters,
        })
        .collect()
}

/// Ejecuta una herramienta con sus argumentos (objeto JSON).
pub async fn execute(name: &str, args: &Value) -> Result<String, String> {
    match name {
        "list_dir" => fs::list_dir(args),
        "read_file" => fs::read_file(args),
        "write_file" => fs::write_file(args),
        _ => Err(format!("herramienta desconocida: {name}")),
    }
}

/// Argumento string obligatorio no vacío.
pub fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("falta el argumento `{key}` (string no vacío)"))
}

/// Argumento entero opcional.
pub fn arg_usize(args: &Value, key: &str) -> Option<usize> {
    args.get(key).and_then(|v| v.as_u64()).map(|v| v as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_filter_disabled() {
        let mut cfg = ToolsConfig::default();
        assert_eq!(specs(&cfg).len(), registry().len());
        cfg.disabled.push("read_file".to_string());
        let s = specs(&cfg);
        assert!(s.iter().all(|t| t.name != "read_file"));
        assert!(s.iter().any(|t| t.name == "list_dir"));
    }

    #[test]
    fn arg_helpers() {
        let args = serde_json::json!({"path": "~/x", "limit": 10});
        assert_eq!(arg_str(&args, "path").unwrap(), "~/x");
        assert!(arg_str(&args, "nope").is_err());
        assert_eq!(arg_usize(&args, "limit"), Some(10));
        assert_eq!(arg_usize(&args, "path"), None);
        let empty = serde_json::json!({"path": ""});
        assert!(arg_str(&empty, "path").is_err());
    }

    #[tokio::test]
    async fn execute_unknown_tool_errors() {
        let err = execute("nope", &serde_json::json!({})).await.unwrap_err();
        assert!(err.contains("desconocida"));
    }
}
