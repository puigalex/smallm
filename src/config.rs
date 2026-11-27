use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub ollama: OllamaConfig,
    #[serde(default)]
    pub models: ModelsConfig,
    #[serde(default)]
    pub llamacpp: LlamaCppConfig,
    #[serde(default)]
    pub tools: ToolsConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            ollama: OllamaConfig::default(),
            models: ModelsConfig::default(),
            llamacpp: LlamaCppConfig::default(),
            tools: ToolsConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaConfig {
    /// ¿Lanzar `ollama serve` como proceso hijo si no está corriendo?
    pub auto_spawn: bool,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self { auto_spawn: true }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsConfig {
    /// Cuánto tiempo mantener residente un modelo sin uso ("5m", "1h", "-1", "0").
    pub keep_alive: String,
    /// Precargar el modelo al seleccionarlo (request mínima en background).
    pub warmup_on_switch: bool,
    /// 1 = un solo modelo residente; cualquier otro valor no impone límite.
    pub max_loaded_models: usize,
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            keep_alive: "5m".to_string(),
            warmup_on_switch: true,
            max_loaded_models: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaCppConfig {
    /// ¿Spawnear llama-server si no hay ninguno corriendo?
    pub auto_spawn: bool,
    /// Puerto inicial para servers propios.
    pub base_port: u16,
    /// Directorio donde buscar los .gguf.
    #[serde(default = "default_models_dir")]
    pub models_dir: String,
    /// Binario del servidor (por si no se llama `llama-server`).
    #[serde(default = "default_server_binary")]
    pub server_binary: String,
}

fn default_models_dir() -> String {
    "~/models".to_string()
}

fn default_server_binary() -> String {
    "llama-server".to_string()
}

impl Default for LlamaCppConfig {
    fn default() -> Self {
        Self {
            auto_spawn: true,
            base_port: 8080,
            models_dir: default_models_dir(),
            server_binary: default_server_binary(),
        }
    }
}

/// Acceso que cubre un grant de directorio (lectura y escritura son
/// independientes: poder leer una carpeta no permite escribir en ella).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GrantAccess {
    Read,
    Write,
    #[serde(rename = "readwrite")]
    ReadWrite,
}

impl GrantAccess {
    pub fn allows_read(&self) -> bool {
        matches!(self, GrantAccess::Read | GrantAccess::ReadWrite)
    }

    pub fn allows_write(&self) -> bool {
        matches!(self, GrantAccess::Write | GrantAccess::ReadWrite)
    }

    /// Combina dos accesos sobre el mismo directorio.
    pub fn merge(self, other: GrantAccess) -> GrantAccess {
        if self == other {
            return self;
        }
        GrantAccess::ReadWrite
    }
}

/// Permiso "siempre" sobre una carpeta y sus subcarpetas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirGrant {
    /// Ruta absoluta (canónica) de la carpeta concedida.
    pub path: String,
    pub access: GrantAccess,
}

/// Herramientas del chat (tool-calling) y sus permisos.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolsConfig {
    /// Interruptor global (`/tools on|off`).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Herramientas apagadas individualmente (picker de `/tools`).
    #[serde(default)]
    pub disabled: Vec<String>,
    /// Máximo de turnos con herramientas por mensaje; el siguiente turno
    /// se pide sin `tools` para que el modelo cierre con texto.
    #[serde(default = "default_max_turns")]
    pub max_turns: usize,
    /// Tope de caracteres de un resultado de herramienta antes de entrar
    /// al contexto del modelo.
    #[serde(default = "default_result_max_chars")]
    pub result_max_chars: usize,
    /// Grants de carpeta concedidos con "siempre" (lectura/escritura).
    #[serde(default)]
    pub dir_grants: Vec<DirGrant>,
    /// Herramientas sin carpeta (web) con permiso "siempre" por nombre.
    #[serde(default)]
    pub auto_allow: Vec<String>,
}

fn default_true() -> bool {
    true
}

fn default_max_turns() -> usize {
    8
}

fn default_result_max_chars() -> usize {
    8000
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            disabled: Vec::new(),
            max_turns: default_max_turns(),
            result_max_chars: default_result_max_chars(),
            dir_grants: Vec::new(),
            auto_allow: Vec::new(),
        }
    }
}

/// Expande `~` inicial por el home del usuario.
pub fn expand_tilde(p: &str) -> PathBuf {
    if p == "~" {
        if let Some(home) = dirs::home_dir() {
            return home;
        }
    } else if let Some(rest) = p.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(p)
}

impl Config {
    /// Ruta del archivo de config: `dirs::config_dir()/smallm/config.toml`.
    pub fn path() -> PathBuf {
        let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("smallm").join("config.toml")
    }

    /// Carga la config; si no existe, devuelve los valores por defecto.
    pub fn load() -> Result<Self> {
        let path = Self::path();
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("no se pudo leer {}", path.display()))?;
        let cfg: Config = toml::from_str(&text)
            .with_context(|| format!("config inválida en {}", path.display()))?;
        Ok(cfg)
    }

    /// Escribe la config (crea directorios si hace falta) y devuelve la ruta.
    pub fn save(&self) -> Result<PathBuf> {
        let path = Self::path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("no se pudo crear {}", parent.display()))?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(&path, text)
            .with_context(|| format!("no se pudo escribir {}", path.display()))?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_expected() {
        let c = Config::default();
        assert_eq!(c.models.max_loaded_models, 1);
        assert_eq!(c.models.keep_alive, "5m");
        assert_eq!(c.llamacpp.models_dir, "~/models");
        assert_eq!(c.llamacpp.server_binary, "llama-server");
        assert!(c.ollama.auto_spawn);
    }

    #[test]
    fn serializes_new_fields() {
        let text = toml::to_string_pretty(&Config::default()).unwrap();
        assert!(text.contains("models_dir"));
        assert!(text.contains("server_binary"));
        assert!(text.contains("[ollama]"));
        assert!(!text.contains("unload_on_memory_pressure"));
        assert!(!text.contains("memory_headroom_mb"));
    }

    #[test]
    fn old_config_without_tools_section_loads() {
        let text = r#"
[ollama]
auto_spawn = true

[models]
keep_alive = "5m"
warmup_on_switch = true
unload_on_memory_pressure = true
memory_headroom_mb = 1024
max_loaded_models = 1

[llamacpp]
auto_spawn = true
base_port = 8080
models_dir = "~/models"
server_binary = "llama-server"
"#;
        let c: Config = toml::from_str(text).unwrap();
        assert!(c.tools.enabled);
        assert!(c.tools.disabled.is_empty());
        assert_eq!(c.tools.max_turns, 8);
        assert_eq!(c.tools.result_max_chars, 8000);
        assert!(c.tools.dir_grants.is_empty());
    }

    #[test]
    fn tools_grants_roundtrip() {
        let mut c = Config::default();
        c.tools.disabled.push("web_fetch".to_string());
        c.tools.dir_grants.push(DirGrant {
            path: "/home/x/proj".to_string(),
            access: GrantAccess::Read,
        });
        let text = toml::to_string_pretty(&c).unwrap();
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.tools.disabled, vec!["web_fetch"]);
        assert_eq!(back.tools.dir_grants[0].access, GrantAccess::Read);
        assert!(text.contains("access = \"read\""));
    }

    #[test]
    fn grant_access_merge_and_allow() {
        assert!(GrantAccess::Read.allows_read());
        assert!(!GrantAccess::Read.allows_write());
        assert!(GrantAccess::Write.allows_write());
        assert!(!GrantAccess::Write.allows_read());
        assert!(GrantAccess::ReadWrite.allows_read());
        assert!(GrantAccess::ReadWrite.allows_write());
        assert_eq!(
            GrantAccess::Read.merge(GrantAccess::Write),
            GrantAccess::ReadWrite
        );
        assert_eq!(
            GrantAccess::Read.merge(GrantAccess::Read),
            GrantAccess::Read
        );
    }
}
