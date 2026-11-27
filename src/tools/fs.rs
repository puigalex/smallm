//! Herramientas de filesystem: `list_dir` y `read_file` (solo lectura).
//! Todas operan sobre rutas ya autorizadas por el bucle agéntico.

use std::io::Read;

use serde_json::Value;

use super::{arg_str, arg_usize, perms};

/// Tope de entradas listadas por `list_dir`.
const MAX_ENTRIES: usize = 500;
/// Tope de bytes leídos por `read_file` (el resto se anuncia).
const MAX_BYTES: usize = 256 * 1024;
/// Tope de líneas por lectura (el modelo puede continuar con `offset`).
const MAX_LINES: usize = 2000;
/// Tope de bytes por escritura (el modelo debe escribir por partes).
const MAX_WRITE_BYTES: usize = 1024 * 1024;

fn human_size(bytes: u64) -> String {
    if bytes >= 1_048_576 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// Lista subcarpetas y archivos (nombre + tamaño), ordenados y con tope.
pub fn list_dir(args: &Value) -> Result<String, String> {
    let path = perms::resolve(arg_str(args, "path")?);
    if !path.is_dir() {
        return Err(format!("no es un directorio: {}", path.display()));
    }
    let entries = std::fs::read_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;

    let mut dirs: Vec<String> = Vec::new();
    let mut files: Vec<(String, u64)> = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        match e.file_type() {
            Ok(t) if t.is_dir() => dirs.push(name),
            Ok(t) if t.is_file() => {
                let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                files.push((name, size));
            }
            _ => {}
        }
    }
    dirs.sort_by_key(|a| a.to_lowercase());
    files.sort_by_key(|a| a.0.to_lowercase());

    let total = dirs.len() + files.len();
    let mut out = format!(
        "contenido de {} ({total} entradas):\n",
        perms::display_path(&path)
    );
    for name in dirs.iter().take(MAX_ENTRIES) {
        out.push_str(&format!("  {name}/\n"));
    }
    let remaining = MAX_ENTRIES.saturating_sub(dirs.len());
    for (name, size) in files.iter().take(remaining) {
        out.push_str(&format!("  {name} ({})\n", human_size(*size)));
    }
    if total > MAX_ENTRIES {
        out.push_str(&format!("… listado truncado a {MAX_ENTRIES} entradas\n"));
    }
    Ok(out)
}

/// Lee texto con números de línea; rechaza binarios y anuncia truncados.
pub fn read_file(args: &Value) -> Result<String, String> {
    let path = perms::resolve(arg_str(args, "path")?);
    if !path.is_file() {
        return Err(format!("no es un archivo: {}", path.display()));
    }
    let file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = Vec::new();
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let byte_truncated = buf.len() > MAX_BYTES;
    if byte_truncated {
        buf.truncate(MAX_BYTES);
    }
    if buf.contains(&0) {
        return Err(format!(
            "archivo binario (no es texto legible): {}",
            path.display()
        ));
    }
    let text = String::from_utf8_lossy(&buf);
    let lines: Vec<&str> = text.split('\n').collect();
    let total = lines.len();

    let offset = arg_usize(args, "offset").unwrap_or(1).max(1);
    let limit = arg_usize(args, "limit")
        .unwrap_or(MAX_LINES)
        .clamp(1, MAX_LINES);
    if offset > total {
        return Err(format!(
            "offset {offset} supera el total de líneas ({total})",
        ));
    }
    let end = (offset - 1 + limit).min(total);

    let mut out = format!(
        "{} (líneas {}–{} de {total}):\n",
        perms::display_path(&path),
        offset,
        end
    );
    for (i, line) in lines[offset - 1..end].iter().enumerate() {
        out.push_str(&format!("{:>5}: {line}\n", offset + i));
    }
    if end < total {
        out.push_str(&format!(
            "… quedan {} líneas; usa offset={} para continuar\n",
            total - end,
            end + 1
        ));
    }
    if byte_truncated {
        out.push_str(&format!(
            "… el archivo supera {} KB; solo se leyó la primera parte\n",
            MAX_BYTES / 1024
        ));
    }
    Ok(out)
}

/// Escribe (o sobrescribe) un archivo de texto de forma atómica:
/// tmp en el mismo directorio + rename. Crea los padres que falten.
/// La ruta llega ya normalizada por `perms::resolve` (sin `..` que escapen).
pub fn write_file(args: &Value) -> Result<String, String> {
    let path = perms::resolve(arg_str(args, "path")?);
    // `content` puede ser vacío (truncatear un archivo es legítimo).
    let content = args
        .get("content")
        .and_then(|c| c.as_str())
        .ok_or_else(|| "falta el argumento `content` (string)".to_string())?;
    if content.len() > MAX_WRITE_BYTES {
        return Err(format!(
            "contenido demasiado grande ({} bytes; máx {} KB): escribe por partes",
            content.len(),
            MAX_WRITE_BYTES / 1024
        ));
    }
    if path.is_dir() {
        return Err(format!("la ruta es un directorio: {}", path.display()));
    }
    let existed = path.is_file();
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| format!("ruta sin directorio padre: {}", path.display()))?;
    let created_dirs = !parent.exists();
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("no se pudo crear {}: {e}", parent.display()))?;

    // Temporal en el mismo directorio (mismo filesystem → rename atómico).
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = parent.join(format!(".smallm-write-{}-{nanos}", std::process::id()));
    let write = || -> std::io::Result<()> {
        std::fs::write(&tmp, content)?;
        // Conserva los permisos del archivo existente si lo hay.
        if let Ok(meta) = std::fs::metadata(&path) {
            std::fs::set_permissions(&tmp, meta.permissions())?;
        }
        std::fs::rename(&tmp, &path)
    };
    if let Err(e) = write() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("no se pudo escribir {}: {e}", path.display()));
    }

    let lines = content.lines().count();
    Ok(format!(
        "escrito {} ({} bytes, {lines} líneas){}",
        perms::display_path(&path),
        content.len(),
        if created_dirs {
            " — directorios padre creados"
        } else if existed {
            " — sobrescrito"
        } else {
            " — archivo nuevo"
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("smallm-fs-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn list_dir_sorts_dirs_first_and_shows_sizes() {
        let d = temp_dir("list");
        fs::create_dir_all(d.join("zsub")).unwrap();
        fs::create_dir_all(d.join("asub")).unwrap();
        fs::write(d.join("b.txt"), "hola").unwrap();
        fs::write(d.join("a.txt"), vec![0u8; 2048]).unwrap();

        let out = list_dir(&serde_json::json!({"path": d.to_str().unwrap()})).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines[0].contains("4 entradas"));
        assert!(lines[1].contains("asub/"));
        assert!(lines[2].contains("zsub/"));
        assert!(lines[3].contains("a.txt (2.0 KB)"));
        assert!(lines[4].contains("b.txt (4 B)"));

        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn list_dir_rejects_file_and_missing() {
        let d = temp_dir("list-err");
        let f = d.join("x.txt");
        fs::write(&f, "x").unwrap();
        let args = serde_json::json!({"path": f.to_str().unwrap()});
        assert!(list_dir(&args).unwrap_err().contains("no es un directorio"));
        let args = serde_json::json!({"path": d.join("nope").to_str().unwrap()});
        assert!(list_dir(&args).is_err());
        assert!(list_dir(&serde_json::json!({})).is_err());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn read_file_numbers_lines_and_paginates() {
        let d = temp_dir("read");
        let f = d.join("x.txt");
        fs::write(&f, "uno\ndos\ntres\ncuatro\n").unwrap();
        let args = serde_json::json!({"path": f.to_str().unwrap()});
        let out = read_file(&args).unwrap();
        assert!(out.contains("    1: uno"));
        assert!(out.contains("    4: cuatro"));

        let args = serde_json::json!({"path": f.to_str().unwrap(), "offset": 2, "limit": 2});
        let out = read_file(&args).unwrap();
        assert!(out.contains("líneas 2–3"));
        assert!(out.contains("    2: dos"));
        assert!(out.contains("    3: tres"));
        assert!(!out.contains("uno"));
        assert!(out.contains("offset=4 para continuar"));

        let args = serde_json::json!({"path": f.to_str().unwrap(), "offset": 99});
        assert!(read_file(&args).is_err());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn read_file_rejects_binary() {
        let d = temp_dir("read-bin");
        let f = d.join("x.bin");
        fs::write(&f, [0u8, 159, 146, 0]).unwrap();
        let args = serde_json::json!({"path": f.to_str().unwrap()});
        assert!(read_file(&args).unwrap_err().contains("binario"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn read_file_announces_byte_truncation() {
        let d = temp_dir("read-big");
        let f = d.join("big.txt");
        fs::write(&f, "x".repeat(MAX_BYTES + 100)).unwrap();
        let args = serde_json::json!({"path": f.to_str().unwrap()});
        let out = read_file(&args).unwrap();
        assert!(out.contains("solo se leyó la primera parte"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn write_file_creates_file_and_parents() {
        let d = temp_dir("write");
        let f = d.join("nuevo").join("sub").join("x.txt");
        let args = serde_json::json!({"path": f.to_str().unwrap(), "content": "hola\nmundo"});
        let out = write_file(&args).unwrap();
        assert!(out.contains("directorios padre creados"));
        assert!(out.contains("10 bytes, 2 líneas"));
        assert_eq!(fs::read_to_string(&f).unwrap(), "hola\nmundo");
        // Sin temporales leftovers en el directorio.
        let leftovers: Vec<_> = fs::read_dir(f.parent().unwrap())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".smallm-write"))
            .collect();
        assert!(leftovers.is_empty());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn write_file_overwrites_and_truncates() {
        let d = temp_dir("write-over");
        let f = d.join("x.txt");
        fs::write(&f, "contenido viejo largo").unwrap();
        let args = serde_json::json!({"path": f.to_str().unwrap(), "content": "nuevo"});
        let out = write_file(&args).unwrap();
        assert!(out.contains("sobrescrito"));
        assert_eq!(fs::read_to_string(&f).unwrap(), "nuevo");
        // Content vacío: truncatear es legítimo.
        let args = serde_json::json!({"path": f.to_str().unwrap(), "content": ""});
        assert!(write_file(&args).is_ok());
        assert_eq!(fs::read_to_string(&f).unwrap(), "");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn write_file_rejects_dir_missing_args_and_oversize() {
        let d = temp_dir("write-err");
        let args = serde_json::json!({"path": d.to_str().unwrap(), "content": "x"});
        assert!(write_file(&args).unwrap_err().contains("directorio"));
        let f = d.join("x.txt");
        let args = serde_json::json!({"path": f.to_str().unwrap()});
        assert!(write_file(&args).unwrap_err().contains("content"));
        let args = serde_json::json!({"path": f.to_str().unwrap(), "content": "x".repeat(MAX_WRITE_BYTES + 1)});
        assert!(write_file(&args).unwrap_err().contains("demasiado grande"));
        assert!(!f.exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn write_file_preserves_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let d = temp_dir("write-perms");
        let f = d.join("x.sh");
        fs::write(&f, "viejo").unwrap();
        fs::set_permissions(&f, fs::Permissions::from_mode(0o755)).unwrap();
        let args = serde_json::json!({"path": f.to_str().unwrap(), "content": "nuevo"});
        write_file(&args).unwrap();
        let mode = fs::metadata(&f).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn write_file_normalizes_traversal() {
        let d = temp_dir("write-trav");
        let granted = d.join("grant");
        fs::create_dir_all(&granted).unwrap();
        // `..` dentro de la ruta: queda normalizada antes de escribir.
        let p = granted.join("sub").join("..").join("x.txt");
        let args = serde_json::json!({"path": p.to_str().unwrap(), "content": "x"});
        write_file(&args).unwrap();
        assert!(granted.join("x.txt").exists());
        assert!(!d.join("x.txt").exists());
        let _ = fs::remove_dir_all(&d);
    }
}
