use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Registro de un proceso lanzado por smallm, para reconciliar tras un crash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerRecord {
    pub pid: u32,
    pub backend: String,
    pub port: u16,
    pub model_path: Option<String>,
    pub started_at: u64,
}

fn path() -> PathBuf {
    let base = dirs::cache_dir().unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join("smallm").join("servers.json")
}

pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn load() -> Vec<ServerRecord> {
    let Ok(text) = std::fs::read_to_string(path()) else {
        return Vec::new();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn save(records: &[ServerRecord]) -> Result<()> {
    let p = path();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&p, serde_json::to_string_pretty(records)?)?;
    Ok(())
}

/// Añade un registro de proceso.
pub fn add(record: ServerRecord) {
    let mut records = load();
    records.push(record);
    let _ = save(&records);
}

/// Borra todos los registros (cierre limpio).
pub fn clear() {
    let _ = save(&[]);
}

fn pid_alive(pid: u32) -> bool {
    // kill(pid, 0) devuelve 0 si el proceso existe y tenemos permiso.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

fn matches_backend(comm: &str, backend: &str) -> bool {
    if backend == "ollama" {
        comm.contains("ollama")
    } else {
        // El binario de llama.cpp se llama `llama-server`.
        comm.contains("llama-server") || comm.contains("llama.cpp")
    }
}

fn comm_of(pid: u32) -> Option<String> {
    if let Ok(comm) = std::fs::read_to_string(format!("/proc/{pid}/comm")) {
        return Some(comm.trim().to_lowercase());
    }
    // Fallback (macOS): ps -p <pid> -o comm=
    let out = std::process::Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "comm="])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let comm = String::from_utf8_lossy(&out.stdout).trim().to_lowercase();
    if comm.is_empty() { None } else { Some(comm) }
}

/// Mata procesos huérfanos registrados de una sesión anterior (crash/SIGKILL).
/// Solo toca PIDs vivos cuyo nombre de proceso coincide con el backend esperado.
pub fn cleanup_orphans() -> Vec<ServerRecord> {
    let records = load();
    let mut killed = Vec::new();

    for r in &records {
        if !pid_alive(r.pid) {
            continue;
        }
        let Some(comm) = comm_of(r.pid) else {
            continue;
        };
        if !matches_backend(&comm, &r.backend) {
            // PID reciclado por otro proceso: no tocar.
            continue;
        }

        unsafe {
            libc::kill(r.pid as i32, libc::SIGTERM);
        }
        std::thread::sleep(Duration::from_millis(500));
        if pid_alive(r.pid) {
            unsafe {
                libc::kill(r.pid as i32, libc::SIGKILL);
            }
        }
        killed.push(r.clone());
    }

    clear();
    killed
}
