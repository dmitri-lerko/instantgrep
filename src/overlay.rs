/// In-memory overlay on top of the base mmap'd index.
///
/// The overlay tracks file changes without rebuilding the full index:
///   - Modified/new files: re-tokenized and stored in an in-memory inverted index
///   - Deleted files: marked in a tombstone set
///
/// At search time, candidates come from:
///   (base index candidates - tombstones) ∪ overlay candidates

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use crate::index::{Index, IndexMode};
use crate::sparse_ngram;
use crate::trigram;

pub struct Overlay {
    /// Base index mode (must match for token extraction)
    mode: IndexMode,
    /// Files in the base index, for reverse lookup: path → file_id
    base_path_to_id: HashMap<String, u32>,

    /// Mutable state behind a RwLock for concurrent access
    inner: RwLock<OverlayInner>,
}

struct OverlayInner {
    /// File IDs from the base index that have been deleted or modified
    tombstones: HashSet<u32>,
    /// Overlay files: path → (file contents tokens, line data for matching)
    /// We store the overlay inverted index for token→paths lookup
    overlay_files: Vec<OverlayFile>,
    /// Inverted index for overlay: token_hash → indices into overlay_files
    trigram_index: HashMap<u32, Vec<usize>>,
    sparse_index: HashMap<u64, Vec<usize>>,
}

struct OverlayFile {
    path: PathBuf,
    /// File contents cached for regex matching
    data: Vec<u8>,
}

impl Overlay {
    pub fn new(base: &Index) -> Self {
        let mut base_path_to_id = HashMap::new();
        for id in 0..base.file_count() {
            base_path_to_id.insert(base.file_path(id as u32).to_string(), id as u32);
        }

        Overlay {
            mode: base.meta.mode,
            base_path_to_id,
            inner: RwLock::new(OverlayInner {
                tombstones: HashSet::new(),
                overlay_files: Vec::new(),
                trigram_index: HashMap::new(),
                sparse_index: HashMap::new(),
            }),
        }
    }

    /// Notify that a file was created or modified.
    pub fn upsert(&self, path: &Path) {
        let data = match fs::read(path) {
            Ok(d) => d,
            Err(_) => {
                // File might have been deleted between event and read
                self.remove(path);
                return;
            }
        };

        let path_str = path.to_string_lossy().to_string();

        let mut inner = self.inner.write().unwrap();

        // If this file exists in the base index, tombstone it
        if let Some(&base_id) = self.base_path_to_id.get(&path_str) {
            inner.tombstones.insert(base_id);
        }

        // Remove any previous overlay entry for this path
        self.remove_from_overlay_locked(&mut inner, path);

        // Binary check
        let check_len = data.len().min(8192);
        if data[..check_len].contains(&0) {
            return;
        }

        let overlay_idx = inner.overlay_files.len();

        // Extract tokens and add to overlay inverted index
        match self.mode {
            IndexMode::Trigram => {
                if let Some(tokens) = trigram::extract(&data) {
                    for &tok in &tokens {
                        inner.trigram_index.entry(tok).or_default().push(overlay_idx);
                    }
                }
            }
            IndexMode::Sparse => {
                if let Some(tokens) = sparse_ngram::extract(&data) {
                    for &tok in &tokens {
                        inner.sparse_index.entry(tok).or_default().push(overlay_idx);
                    }
                }
            }
        }

        inner.overlay_files.push(OverlayFile {
            path: path.to_path_buf(),
            data,
        });
    }

    /// Notify that a file was deleted.
    pub fn remove(&self, path: &Path) {
        let path_str = path.to_string_lossy().to_string();
        let mut inner = self.inner.write().unwrap();

        // Tombstone in base index
        if let Some(&base_id) = self.base_path_to_id.get(&path_str) {
            inner.tombstones.insert(base_id);
        }

        self.remove_from_overlay_locked(&mut inner, path);
    }

    fn remove_from_overlay_locked(&self, inner: &mut OverlayInner, path: &Path) {
        // Find and remove from overlay_files (mark as empty)
        for (idx, f) in inner.overlay_files.iter_mut().enumerate() {
            if f.path == path {
                f.data.clear();
                f.path = PathBuf::new();
                // Remove from inverted indexes
                for list in inner.trigram_index.values_mut() {
                    list.retain(|&i| i != idx);
                }
                for list in inner.sparse_index.values_mut() {
                    list.retain(|&i| i != idx);
                }
                break;
            }
        }
    }

    /// Filter base index candidates through tombstones.
    pub fn filter_base_candidates(&self, candidates: &[u32]) -> Vec<u32> {
        let inner = self.inner.read().unwrap();
        if inner.tombstones.is_empty() {
            return candidates.to_vec();
        }
        candidates
            .iter()
            .copied()
            .filter(|id| !inner.tombstones.contains(id))
            .collect()
    }

    /// Get overlay file indices matching trigram tokens.
    pub fn find_overlay_trigram(&self, tokens: &[u32]) -> Vec<usize> {
        let inner = self.inner.read().unwrap();
        if inner.overlay_files.is_empty() || tokens.is_empty() {
            return vec![];
        }

        let mut posting_lists: Vec<&Vec<usize>> = tokens
            .iter()
            .filter_map(|t| inner.trigram_index.get(t))
            .collect();

        if posting_lists.is_empty() {
            return vec![];
        }

        posting_lists.sort_by_key(|l| l.len());
        let mut result: HashSet<usize> = posting_lists[0].iter().copied().collect();
        for list in &posting_lists[1..] {
            let set: HashSet<usize> = list.iter().copied().collect();
            result = result.intersection(&set).copied().collect();
            if result.is_empty() {
                break;
            }
        }
        result.into_iter().collect()
    }

    /// Get overlay file indices matching sparse tokens.
    pub fn find_overlay_sparse(&self, tokens: &[u64]) -> Vec<usize> {
        let inner = self.inner.read().unwrap();
        if inner.overlay_files.is_empty() || tokens.is_empty() {
            return vec![];
        }

        let mut posting_lists: Vec<&Vec<usize>> = tokens
            .iter()
            .filter_map(|t| inner.sparse_index.get(t))
            .collect();

        if posting_lists.is_empty() {
            // No tokens matched — return all overlay files as candidates
            return (0..inner.overlay_files.len())
                .filter(|&i| !inner.overlay_files[i].path.as_os_str().is_empty())
                .collect();
        }

        posting_lists.sort_by_key(|l| l.len());
        let mut result: HashSet<usize> = posting_lists[0].iter().copied().collect();
        for list in &posting_lists[1..] {
            let set: HashSet<usize> = list.iter().copied().collect();
            result = result.intersection(&set).copied().collect();
            if result.is_empty() {
                break;
            }
        }
        result.into_iter().collect()
    }

    /// Get overlay file data for regex matching.
    pub fn get_overlay_file(&self, idx: usize) -> Option<(String, Vec<u8>)> {
        let inner = self.inner.read().unwrap();
        let f = inner.overlay_files.get(idx)?;
        if f.path.as_os_str().is_empty() {
            return None;
        }
        Some((f.path.to_string_lossy().to_string(), f.data.clone()))
    }

    /// Number of files in the overlay.
    pub fn overlay_count(&self) -> usize {
        let inner = self.inner.read().unwrap();
        inner
            .overlay_files
            .iter()
            .filter(|f| !f.path.as_os_str().is_empty())
            .count()
    }

    /// Number of tombstoned base files.
    pub fn tombstone_count(&self) -> usize {
        self.inner.read().unwrap().tombstones.len()
    }
}
