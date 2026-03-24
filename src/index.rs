/// On-disk search index with varint-compressed posting lists.
///
/// Key performance features:
///   - Delta + varint encoded postings (50-70% smaller than raw u32)
///   - Tokens in >50% of files are skipped (useless for filtering)
///   - madvise(MADV_WILLNEED) pre-faults pages on open
///   - Binary search on sorted lookup table

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use crate::sparse_ngram;
use crate::trigram;

const TRIGRAM_ENTRY_SIZE: usize = 16; // u32 key + u64 offset + u32 byte_length
const SPARSE_ENTRY_SIZE: usize = 20; // u64 key + u64 offset + u32 byte_length

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum IndexMode {
    Trigram,
    Sparse,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct IndexMeta {
    pub mode: IndexMode,
    pub git_commit: Option<String>,
    pub file_count: usize,
    pub indexed_count: usize,
    pub token_count: usize,
}

pub struct IndexStats {
    pub file_count: usize,
    pub indexed_count: usize,
    pub token_count: usize,
    pub postings_bytes: u64,
    pub lookup_bytes: u64,
    pub elapsed_ms: u64,
    pub mode: IndexMode,
    pub git_commit: Option<String>,
}

// --- Varint encoding/decoding ---

/// Encode a u32 as a variable-length integer (1-5 bytes).
/// High bit = "more bytes follow".
fn encode_varint(mut val: u32, buf: &mut Vec<u8>) {
    loop {
        if val < 0x80 {
            buf.push(val as u8);
            return;
        }
        buf.push((val as u8 & 0x7F) | 0x80);
        val >>= 7;
    }
}

/// Decode a varint from a byte slice, returning (value, bytes_consumed).
#[inline]
fn decode_varint(data: &[u8]) -> (u32, usize) {
    let mut val: u32 = 0;
    let mut shift = 0;
    for (i, &byte) in data.iter().enumerate() {
        val |= ((byte & 0x7F) as u32) << shift;
        if byte & 0x80 == 0 {
            return (val, i + 1);
        }
        shift += 7;
    }
    (val, data.len())
}

/// Delta + varint encode a sorted posting list.
fn encode_posting_list(ids: &[u32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(ids.len()); // usually smaller than raw
    let mut prev = 0u32;
    for &id in ids {
        let delta = id - prev;
        encode_varint(delta, &mut buf);
        prev = id;
    }
    buf
}

/// Decode a delta + varint encoded posting list.
fn decode_posting_list(data: &[u8]) -> Vec<u32> {
    let mut result = Vec::new();
    let mut pos = 0;
    let mut prev = 0u32;
    while pos < data.len() {
        let (delta, consumed) = decode_varint(&data[pos..]);
        prev += delta;
        result.push(prev);
        pos += consumed;
    }
    result
}

// --- Git helpers ---

fn git_head(root: &Path) -> Option<String> {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
            } else {
                None
            }
        })
}

fn git_changed_since(root: &Path, commit: &str) -> Option<Vec<String>> {
    let diff_output = Command::new("git")
        .args(["diff", "--name-only", commit])
        .current_dir(root)
        .output()
        .ok()?;
    let untracked = Command::new("git")
        .args(["ls-files", "--others", "--exclude-standard"])
        .current_dir(root)
        .output()
        .ok()?;
    let staged = Command::new("git")
        .args(["diff", "--name-only", "--cached"])
        .current_dir(root)
        .output()
        .ok()?;

    let mut files: Vec<String> = Vec::new();
    for output in [&diff_output.stdout, &untracked.stdout, &staged.stdout] {
        for line in String::from_utf8_lossy(output).lines() {
            let trimmed = line.trim().to_string();
            if !trimmed.is_empty() {
                files.push(trimmed);
            }
        }
    }
    files.sort();
    files.dedup();
    Some(files)
}

/// Pre-fault mmap pages using madvise(MADV_WILLNEED).
fn prefault_mmap(mmap: &memmap2::Mmap) {
    #[cfg(unix)]
    {
        unsafe {
            libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_WILLNEED,
            );
        }
    }
}

// --- Index building ---

/// Maximum fraction of files a token can appear in before being pruned.
/// Tokens in >50% of files are useless for narrowing candidates.
const MAX_TOKEN_FREQ: f64 = 0.5;

pub fn build(root: &Path, index_dir: &Path, mode: IndexMode) -> Result<IndexStats> {
    let start = Instant::now();
    fs::create_dir_all(index_dir)?;
    let git_commit = git_head(root);

    let mut file_paths: Vec<PathBuf> = Vec::new();
    let index_dir_owned = index_dir.to_path_buf();
    let walker = ignore::WalkBuilder::new(root)
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .filter_entry(move |e| !e.path().starts_with(&index_dir_owned))
        .build();

    for entry in walker {
        let entry = entry?;
        if entry.file_type().map_or(false, |ft| ft.is_file()) {
            file_paths.push(entry.into_path());
        }
    }

    let file_count = file_paths.len();
    eprintln!("Found {} files, extracting {:?} tokens...", file_count, mode);

    let stats = match mode {
        IndexMode::Trigram => build_trigram_index(index_dir, &file_paths, &git_commit)?,
        IndexMode::Sparse => build_sparse_index(index_dir, &file_paths, &git_commit)?,
    };

    let elapsed = start.elapsed();
    Ok(IndexStats {
        elapsed_ms: elapsed.as_millis() as u64,
        ..stats
    })
}

fn build_trigram_index(
    index_dir: &Path,
    file_paths: &[PathBuf],
    git_commit: &Option<String>,
) -> Result<IndexStats> {
    let file_count = file_paths.len();
    let file_tokens: Vec<(usize, Vec<u32>)> = file_paths
        .par_iter()
        .enumerate()
        .filter_map(|(id, path)| {
            let data = fs::read(path).ok()?;
            Some((id, trigram::extract(&data)?))
        })
        .collect();
    let indexed_count = file_tokens.len();

    let mut inverted: HashMap<u32, Vec<u32>> = HashMap::new();
    for (file_id, tokens) in &file_tokens {
        for &tok in tokens {
            inverted.entry(tok).or_default().push(*file_id as u32);
        }
    }
    for list in inverted.values_mut() {
        list.sort_unstable();
        list.dedup();
    }

    // Prune tokens appearing in >50% of files
    let max_files = (indexed_count as f64 * MAX_TOKEN_FREQ) as usize;
    inverted.retain(|_, list| list.len() <= max_files);

    let token_count = inverted.len();
    let mut sorted_keys: Vec<u32> = inverted.keys().copied().collect();
    sorted_keys.sort_unstable();

    let mut postings_writer = BufWriter::new(File::create(index_dir.join("index.postings"))?);
    let mut lookup_entries: Vec<(u32, u64, u32)> = Vec::with_capacity(token_count);
    let mut offset: u64 = 0;
    for &key in &sorted_keys {
        let list = &inverted[&key];
        let encoded = encode_posting_list(list);
        let byte_len = encoded.len() as u32;
        lookup_entries.push((key, offset, byte_len));
        postings_writer.write_all(&encoded)?;
        offset += byte_len as u64;
    }
    drop(postings_writer);

    let mut lookup_writer = BufWriter::new(File::create(index_dir.join("index.lookup"))?);
    for &(key, off, byte_len) in &lookup_entries {
        lookup_writer.write_all(&key.to_le_bytes())?;
        lookup_writer.write_all(&off.to_le_bytes())?;
        lookup_writer.write_all(&byte_len.to_le_bytes())?;
    }
    drop(lookup_writer);

    write_files_and_meta(index_dir, file_paths, IndexMode::Trigram, git_commit, file_count, indexed_count, token_count)?;

    Ok(IndexStats {
        file_count, indexed_count, token_count,
        postings_bytes: offset,
        lookup_bytes: (lookup_entries.len() * TRIGRAM_ENTRY_SIZE) as u64,
        elapsed_ms: 0, mode: IndexMode::Trigram, git_commit: git_commit.clone(),
    })
}

fn build_sparse_index(
    index_dir: &Path,
    file_paths: &[PathBuf],
    git_commit: &Option<String>,
) -> Result<IndexStats> {
    let file_count = file_paths.len();
    let file_tokens: Vec<(usize, Vec<u64>)> = file_paths
        .par_iter()
        .enumerate()
        .filter_map(|(id, path)| {
            let data = fs::read(path).ok()?;
            Some((id, sparse_ngram::extract(&data)?))
        })
        .collect();
    let indexed_count = file_tokens.len();

    let mut inverted: HashMap<u64, Vec<u32>> = HashMap::new();
    for (file_id, tokens) in &file_tokens {
        for &tok in tokens {
            inverted.entry(tok).or_default().push(*file_id as u32);
        }
    }
    for list in inverted.values_mut() {
        list.sort_unstable();
        list.dedup();
    }

    // Prune tokens appearing in >50% of files
    let max_files = (indexed_count as f64 * MAX_TOKEN_FREQ) as usize;
    inverted.retain(|_, list| list.len() <= max_files);

    let token_count = inverted.len();
    let mut sorted_keys: Vec<u64> = inverted.keys().copied().collect();
    sorted_keys.sort_unstable();

    let mut postings_writer = BufWriter::new(File::create(index_dir.join("index.postings"))?);
    let mut lookup_entries: Vec<(u64, u64, u32)> = Vec::with_capacity(token_count);
    let mut offset: u64 = 0;
    for &key in &sorted_keys {
        let list = &inverted[&key];
        let encoded = encode_posting_list(list);
        let byte_len = encoded.len() as u32;
        lookup_entries.push((key, offset, byte_len));
        postings_writer.write_all(&encoded)?;
        offset += byte_len as u64;
    }
    drop(postings_writer);

    let mut lookup_writer = BufWriter::new(File::create(index_dir.join("index.lookup"))?);
    for &(key, off, byte_len) in &lookup_entries {
        lookup_writer.write_all(&key.to_le_bytes())?;
        lookup_writer.write_all(&off.to_le_bytes())?;
        lookup_writer.write_all(&byte_len.to_le_bytes())?;
    }
    drop(lookup_writer);

    write_files_and_meta(index_dir, file_paths, IndexMode::Sparse, git_commit, file_count, indexed_count, token_count)?;

    Ok(IndexStats {
        file_count, indexed_count, token_count,
        postings_bytes: offset,
        lookup_bytes: (lookup_entries.len() * SPARSE_ENTRY_SIZE) as u64,
        elapsed_ms: 0, mode: IndexMode::Sparse, git_commit: git_commit.clone(),
    })
}

fn write_files_and_meta(
    index_dir: &Path, file_paths: &[PathBuf], mode: IndexMode,
    git_commit: &Option<String>, file_count: usize, indexed_count: usize, token_count: usize,
) -> Result<()> {
    let mut files_writer = BufWriter::new(File::create(index_dir.join("index.files"))?);
    for path in file_paths {
        writeln!(files_writer, "{}", path.display())?;
    }
    drop(files_writer);

    let meta = IndexMeta { mode, git_commit: git_commit.clone(), file_count, indexed_count, token_count };
    fs::write(index_dir.join("index.meta"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

// --- Index reading ---

/// Memory-mapped read-only index. Posting lists are decoded from varint on access.
pub struct Index {
    lookup: memmap2::Mmap,
    postings: memmap2::Mmap,
    files: Vec<String>,
    entry_count: usize,
    pub meta: IndexMeta,
}

impl Index {
    pub fn open(index_dir: &Path) -> Result<Self> {
        let meta_path = index_dir.join("index.meta");
        let meta: IndexMeta = if meta_path.exists() {
            serde_json::from_str(&fs::read_to_string(&meta_path)?)?
        } else {
            IndexMeta {
                mode: IndexMode::Trigram, git_commit: None,
                file_count: 0, indexed_count: 0, token_count: 0,
            }
        };

        let lookup_file = File::open(index_dir.join("index.lookup"))
            .with_context(|| format!("No index found at {}", index_dir.display()))?;
        let postings_file = File::open(index_dir.join("index.postings"))?;

        let lookup = unsafe { memmap2::MmapOptions::new().map(&lookup_file)? };
        let postings = unsafe { memmap2::MmapOptions::new().map(&postings_file)? };

        prefault_mmap(&lookup);
        prefault_mmap(&postings);

        let entry_size = match meta.mode {
            IndexMode::Trigram => TRIGRAM_ENTRY_SIZE,
            IndexMode::Sparse => SPARSE_ENTRY_SIZE,
        };
        let entry_count = lookup.len() / entry_size;

        let files: Vec<String> = BufReader::new(File::open(index_dir.join("index.files"))?)
            .lines()
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Index { lookup, postings, files, entry_count, meta })
    }

    /// Get posting list for trigram mode (decodes varint).
    pub fn get_trigram_posting(&self, trigram: u32) -> Option<Vec<u32>> {
        debug_assert_eq!(self.meta.mode, IndexMode::Trigram);
        let mut lo = 0usize;
        let mut hi = self.entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = mid * TRIGRAM_ENTRY_SIZE;
            let key = u32::from_le_bytes(self.lookup[base..base + 4].try_into().unwrap());
            if key == trigram {
                return Some(self.read_posting_varint(base + 4));
            } else if key < trigram {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }

    /// Get posting list for sparse mode (decodes varint).
    pub fn get_sparse_posting(&self, hash: u64) -> Option<Vec<u32>> {
        debug_assert_eq!(self.meta.mode, IndexMode::Sparse);
        let mut lo = 0usize;
        let mut hi = self.entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = mid * SPARSE_ENTRY_SIZE;
            let key = u64::from_le_bytes(self.lookup[base..base + 8].try_into().unwrap());
            if key == hash {
                return Some(self.read_posting_varint(base + 8));
            } else if key < hash {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }

    /// Decode a varint-encoded posting list from the postings mmap.
    #[inline]
    fn read_posting_varint(&self, base: usize) -> Vec<u32> {
        let off = u64::from_le_bytes(self.lookup[base..base + 8].try_into().unwrap()) as usize;
        let byte_len = u32::from_le_bytes(self.lookup[base + 8..base + 12].try_into().unwrap()) as usize;
        if off + byte_len > self.postings.len() {
            return vec![];
        }
        decode_posting_list(&self.postings[off..off + byte_len])
    }

    pub fn file_path(&self, id: u32) -> &str {
        &self.files[id as usize]
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn is_stale(&self, root: &Path) -> bool {
        match (&self.meta.git_commit, git_head(root)) {
            (Some(indexed), Some(current)) => indexed != &current,
            (None, Some(_)) => true,
            _ => false,
        }
    }

    pub fn changed_files(&self, root: &Path) -> Vec<String> {
        match &self.meta.git_commit {
            Some(commit) => git_changed_since(root, commit).unwrap_or_default(),
            None => vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_varint_roundtrip() {
        for val in [0, 1, 127, 128, 255, 16383, 16384, 100000, u32::MAX] {
            let mut buf = Vec::new();
            encode_varint(val, &mut buf);
            let (decoded, consumed) = decode_varint(&buf);
            assert_eq!(decoded, val);
            assert_eq!(consumed, buf.len());
        }
    }

    #[test]
    fn test_posting_list_roundtrip() {
        let ids = vec![0, 1, 5, 100, 500, 10000, 50000];
        let encoded = encode_posting_list(&ids);
        let decoded = decode_posting_list(&encoded);
        assert_eq!(decoded, ids);
        // Varint should be much smaller than 4 bytes per ID
        assert!(encoded.len() < ids.len() * 4);
    }

    #[test]
    fn test_posting_list_empty() {
        let encoded = encode_posting_list(&[]);
        assert!(encoded.is_empty());
        let decoded = decode_posting_list(&encoded);
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_posting_list_dense() {
        // Sequential IDs — deltas are all 1, encode as 1 byte each
        let ids: Vec<u32> = (0..1000).collect();
        let encoded = encode_posting_list(&ids);
        assert_eq!(encoded.len(), 1000); // each delta=1 is 1 byte
        let decoded = decode_posting_list(&encoded);
        assert_eq!(decoded, ids);
    }
}
