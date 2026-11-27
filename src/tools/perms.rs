//! Permisos de filesystem por carpeta (grants de "siempre").
//!
//! Un grant cubre la carpeta y todas sus subcarpetas, con acceso de
//! lectura y/o escritura independiente. La comprobación canonicaliza
//! ambas rutas: un symlink dentro de la carpeta que apunte fuera NO
//! queda cubierto (vuelve a preguntar).

use std::path::{Path, PathBuf};

use crate::config::{DirGrant, expand_tilde};

/// Expande `~` y normaliza la ruta aunque no exista (caso write_file).
pub fn resolve(path: &str) -> PathBuf {
    canonical_target(&expand_tilde(path))
}

/// Canonicaliza `target` aunque no exista: resuelve symlinks del tramo
/// existente y normaliza léxicamente (`.`/`..`) el tramo que falta. Sin
/// esto, `~/grant/../fuera/x.txt` (inexistente) pasaría el prefijo del
/// grant y la escritura escaparía de la carpeta concedida.
pub fn canonical_target(target: &Path) -> PathBuf {
    use std::path::Component;

    if let Ok(c) = target.canonicalize() {
        return c;
    }
    // Prefijo existente más largo (componente a componente; `exists()`
    // sigue symlinks). El resto se aplica léxicamente sobre su canonical.
    let comps: Vec<Component> = target.components().collect();
    let mut base = PathBuf::new();
    let mut cur = PathBuf::new();
    let mut split = 0;
    for (i, c) in comps.iter().enumerate() {
        cur.push(c.as_os_str());
        if cur.exists() {
            split = i + 1;
            base = cur.clone();
        } else {
            break;
        }
    }
    let mut base = base.canonicalize().unwrap_or(base);
    for c in &comps[split..] {
        match c {
            Component::ParentDir => {
                base.pop();
            }
            Component::CurDir => {}
            other => base.push(other.as_os_str()),
        }
    }
    base
}

/// Carpeta que cubriría el "siempre" de una llamada: `list_dir` concede
/// el propio directorio; las herramientas sobre archivos, su padre.
pub fn grant_dir(tool: &str, target: &Path) -> Option<PathBuf> {
    if tool == "list_dir" {
        Some(target.to_path_buf())
    } else {
        target.parent().map(|p| p.to_path_buf())
    }
}

/// ¿Hay un grant que cubra `target` para el acceso pedido?
pub fn covered(grants: &[DirGrant], target: &Path, write: bool) -> bool {
    let target = canonical_target(target);
    grants.iter().any(|g| {
        let access_ok = if write {
            g.access.allows_write()
        } else {
            g.access.allows_read()
        };
        if !access_ok {
            return false;
        }
        let root = canonical_target(&expand_tilde(&g.path));
        target.starts_with(&root)
    })
}

/// Forma corta para display: `~/...` si está bajo el home.
pub fn display_path(p: &Path) -> String {
    if let Some(home) = dirs::home_dir()
        && let Ok(rest) = p.strip_prefix(&home)
    {
        return format!("~/{}", rest.display());
    }
    p.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GrantAccess;
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("smallm-perms-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn grant(path: &Path, access: GrantAccess) -> DirGrant {
        DirGrant {
            path: path.to_string_lossy().to_string(),
            access,
        }
    }

    #[test]
    fn covers_subdirs_but_not_siblings() {
        let d = temp_dir("cover");
        let sub = d.join("sub");
        fs::create_dir_all(&sub).unwrap();
        let file = sub.join("a.txt");
        fs::write(&file, "x").unwrap();
        // Hermana de la concedida, con prefijo de nombre parecido.
        let sibling = d.join("sub2");
        fs::create_dir_all(&sibling).unwrap();
        fs::write(sibling.join("b.txt"), "x").unwrap();

        let grants = vec![grant(&sub, GrantAccess::Read)];
        assert!(covered(&grants, &file, false));
        assert!(covered(&grants, &sub, false));
        // Hermana con prefijo parecido: no cubierta (starts_with por componentes).
        assert!(!covered(&grants, &sibling.join("b.txt"), false));
        // Escritura no concedida por un grant de lectura.
        assert!(!covered(&grants, &file, true));

        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn write_grant_does_not_allow_read() {
        let d = temp_dir("write-only");
        let file = d.join("a.txt");
        fs::write(&file, "x").unwrap();
        let grants = vec![grant(&d, GrantAccess::Write)];
        assert!(covered(&grants, &file, true));
        assert!(!covered(&grants, &file, false));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn readwrite_grant_allows_both() {
        let d = temp_dir("rw");
        let file = d.join("a.txt");
        fs::write(&file, "x").unwrap();
        let grants = vec![grant(&d, GrantAccess::ReadWrite)];
        assert!(covered(&grants, &file, false));
        assert!(covered(&grants, &file, true));
        let _ = fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escaping_grant_is_not_covered() {
        let d = temp_dir("symlink");
        let outside = temp_dir("symlink-out");
        let secret = outside.join("secret.txt");
        fs::write(&secret, "x").unwrap();
        let link = d.join("link.txt");
        std::os::unix::fs::symlink(&secret, &link).unwrap();

        let grants = vec![grant(&d, GrantAccess::Read)];
        // El symlink canónico apunta fuera de la carpeta concedida.
        assert!(!covered(&grants, &link, false));
        assert!(!covered(&grants, &secret, false));

        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn grant_dir_parent_for_files_self_for_dirs() {
        let d = Path::new("/a/b");
        assert_eq!(grant_dir("list_dir", d), Some(d.to_path_buf()));
        assert_eq!(
            grant_dir("read_file", d),
            Some(Path::new("/a").to_path_buf())
        );
        assert_eq!(
            grant_dir("write_file", d),
            Some(Path::new("/a").to_path_buf())
        );
    }

    #[test]
    fn new_file_inside_grant_is_covered_for_write() {
        let d = temp_dir("newfile");
        let grants = vec![grant(&d, GrantAccess::Write)];
        // Archivo y subcarpeta aún inexistentes.
        let target = d.join("nuevo").join("x.txt");
        assert!(covered(&grants, &target, true));
        assert!(!covered(&grants, &target, false));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn traversal_escaping_grant_is_not_covered() {
        let d = temp_dir("traversal");
        let granted = d.join("grant");
        fs::create_dir_all(&granted).unwrap();
        let grants = vec![grant(&granted, GrantAccess::ReadWrite)];

        // `..` que escapa de la carpeta concedida (ruta inexistente).
        let escape = granted.join("..").join("fuera.txt");
        assert!(!covered(&grants, &escape, true));
        assert!(!covered(&grants, &escape, false));
        // `..` que se queda dentro: sí cubierto.
        let inside = granted.join("sub").join("..").join("ok.txt");
        assert!(covered(&grants, &inside, true));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn canonical_target_normalizes_missing_paths() {
        let d = temp_dir("canon");
        let p = d.join("a").join("..").join("b.txt");
        assert_eq!(
            canonical_target(&p),
            d.canonicalize().unwrap().join("b.txt")
        );
        // Existente: canonicalize real (resuelve symlinks).
        let f = d.join("real.txt");
        fs::write(&f, "x").unwrap();
        assert_eq!(canonical_target(&f), f.canonicalize().unwrap());
        let _ = fs::remove_dir_all(&d);
    }
}
