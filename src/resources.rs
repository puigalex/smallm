/// Memoria disponible del sistema, en MB. Fiable en Linux (`/proc/meminfo`).
pub fn available_ram_mb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

/// Suma del RSS (MB) de los procesos que sirven modelos: `llama-server`
/// (llama.cpp y runners internos de Ollama) y el daemon `ollama`.
pub fn models_ram_mb() -> Option<u64> {
    let entries = std::fs::read_dir("/proc").ok()?;
    let mut total_kb = 0u64;
    let mut found = false;

    for entry in entries.flatten() {
        if entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
            .is_none()
        {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path().join("status")) else {
            continue;
        };
        let mut name = "";
        let mut rss_kb = 0u64;
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("Name:") {
                name = v.trim();
            } else if let Some(v) = line.strip_prefix("VmRSS:") {
                rss_kb = v
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
        }
        if name == "llama-server" || name == "ollama" {
            total_kb += rss_kb;
            found = true;
        }
    }

    found.then_some(total_kb / 1024)
}

/// VRAM de la primera GPU NVIDIA en MB `(usada, total)`; `None` si no hay
/// `nvidia-smi` o falla.
pub fn gpu_vram_mb() -> Option<(u64, u64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?;
    let (used, total) = line.split_once(',')?;
    Some((used.trim().parse().ok()?, total.trim().parse().ok()?))
}
