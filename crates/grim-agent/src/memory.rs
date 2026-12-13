//! Project and user memory files (`AGENTS.md`).
//!
//! Loaded at session start and injected as system context: the project's file
//! first, then the user-level one, so the project can override conventions.

use std::path::{Path, PathBuf};

/// Maximum bytes read from one memory file.
pub const MAX_MEMORY_BYTES: usize = 32 * 1024;

/// One loaded memory file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryFile {
    /// Where it came from.
    pub source: PathBuf,
    /// Its text (possibly truncated).
    pub content: String,
    /// True when the file was longer than [`MAX_MEMORY_BYTES`].
    pub truncated: bool,
}

/// The memory files consulted for `project_dir`, in precedence order
/// (project first, then user).
pub fn memory_paths(project_dir: &Path) -> Vec<PathBuf> {
    let mut paths = vec![project_dir.join("AGENTS.md")];
    if let Some(dir) = crate::paths::config_dir() {
        paths.push(dir.join("AGENTS.md"));
    }
    paths
}

/// Load every existing memory file for `project_dir`. Missing files are
/// silent; oversized ones are cut at a char boundary with a marker.
pub fn load_memory(project_dir: &Path) -> Vec<MemoryFile> {
    memory_paths(project_dir)
        .iter()
        .filter_map(|p| load_one(p))
        .collect()
}

fn load_one(path: &Path) -> Option<MemoryFile> {
    let text = std::fs::read_to_string(path).ok()?;
    if text.len() <= MAX_MEMORY_BYTES {
        return Some(MemoryFile {
            source: path.to_path_buf(),
            content: text,
            truncated: false,
        });
    }
    let mut cut = MAX_MEMORY_BYTES;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let mut content = text[..cut].to_string();
    content.push_str("\n[memory file truncated]\n");
    Some(MemoryFile {
        source: path.to_path_buf(),
        content,
        truncated: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_config_home<T>(dir: &Path, f: impl FnOnce() -> T) -> T {
        let _guard = crate::paths::env_lock();
        unsafe { std::env::set_var("XDG_CONFIG_HOME", dir) };
        let out = f();
        unsafe { std::env::remove_var("XDG_CONFIG_HOME") };
        out
    }

    #[test]
    fn project_then_user_precedence_and_missing_is_silent() {
        let proj = tempfile::tempdir().unwrap();
        let cfg = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(cfg.path().join("grim")).unwrap();
        std::fs::write(proj.path().join("AGENTS.md"), "project rules").unwrap();
        std::fs::write(cfg.path().join("grim/AGENTS.md"), "user rules").unwrap();
        with_config_home(cfg.path(), || {
            let files = load_memory(proj.path());
            assert_eq!(files.len(), 2);
            assert_eq!(files[0].content, "project rules");
            assert!(files[0].source.ends_with("AGENTS.md"));
            assert_eq!(files[1].content, "user rules");
        });
        // No files at all: silent empty.
        let empty = tempfile::tempdir().unwrap();
        std::fs::remove_file(proj.path().join("AGENTS.md")).unwrap();
        with_config_home(empty.path(), || assert!(load_memory(proj.path()).is_empty()));
    }

    #[test]
    fn truncation_boundary_is_exact() {
        let proj = tempfile::tempdir().unwrap();
        let path = proj.path().join("AGENTS.md");
        let write = |len: usize| std::fs::write(&path, "x".repeat(len)).unwrap();

        write(MAX_MEMORY_BYTES - 1);
        let f = &load_memory(proj.path())[0];
        assert!(!f.truncated);
        assert_eq!(f.content.len(), MAX_MEMORY_BYTES - 1);

        write(MAX_MEMORY_BYTES);
        let f = &load_memory(proj.path())[0];
        assert!(!f.truncated, "exactly the cap still fits");

        write(MAX_MEMORY_BYTES + 1);
        let f = &load_memory(proj.path())[0];
        assert!(f.truncated);
        assert!(f.content.starts_with(&"x".repeat(MAX_MEMORY_BYTES)));
        assert!(f.content.ends_with("[memory file truncated]\n"));
    }

    #[test]
    fn truncation_never_splits_a_character() {
        let proj = tempfile::tempdir().unwrap();
        // A multi-byte char straddles the cap.
        let mut text = "a".repeat(MAX_MEMORY_BYTES - 1);
        text.push('é');
        text.push_str("tail");
        std::fs::write(proj.path().join("AGENTS.md"), text).unwrap();
        let f = &load_memory(proj.path())[0];
        assert!(f.truncated);
        // Content is valid UTF-8 by construction (String) and kept the 'a's.
        assert!(f.content.starts_with(&"a".repeat(MAX_MEMORY_BYTES - 1)));
    }
}
