/// Search: index lookup, galloping intersection, parallel mmap'd file scanning.

use anyhow::Result;
use rayon::prelude::*;
use regex::bytes::Regex;
use regex_syntax::hir::{Hir, HirKind};
use std::fs::File;
use std::path::Path;
use std::sync::Mutex;

use crate::index::{Index, IndexMode};
use crate::sparse_ngram;
use crate::trigram;

pub struct Match {
    pub path: String,
    pub line_number: usize,
    pub line: String,
}

pub struct SearchResult {
    pub matches: Vec<Match>,
    pub candidate_count: usize,
    pub total_files: usize,
    pub literals_extracted: Vec<String>,
}

/// Extract literal strings from a regex pattern's HIR.
pub fn extract_literals(pattern: &str) -> Vec<String> {
    let hir = match regex_syntax::parse(pattern) {
        Ok(h) => h,
        Err(_) => return vec![],
    };
    let mut literals = Vec::new();
    collect_literals(&hir, &mut literals);
    literals
}

fn collect_literals(hir: &Hir, out: &mut Vec<String>) {
    match hir.kind() {
        HirKind::Literal(lit) => {
            if let Ok(s) = std::str::from_utf8(&lit.0) {
                if s.len() >= 3 {
                    out.push(s.to_string());
                }
            }
        }
        HirKind::Concat(subs) => {
            let mut current = String::new();
            for sub in subs {
                if let HirKind::Literal(lit) = sub.kind() {
                    if let Ok(s) = std::str::from_utf8(&lit.0) {
                        current.push_str(s);
                        continue;
                    }
                }
                if current.len() >= 3 {
                    out.push(current.clone());
                }
                current.clear();
                collect_literals(sub, out);
            }
            if current.len() >= 3 {
                out.push(current);
            }
        }
        HirKind::Alternation(subs) => {
            if subs.is_empty() {
                return;
            }
            let mut branch_literals: Vec<Vec<String>> = Vec::new();
            for sub in subs {
                let mut branch = Vec::new();
                collect_literals(sub, &mut branch);
                branch_literals.push(branch);
            }
            if let Some(first) = branch_literals.first() {
                for lit in first {
                    if branch_literals.iter().all(|b| b.contains(lit)) {
                        out.push(lit.clone());
                    }
                }
            }
        }
        HirKind::Repetition(rep) => {
            if rep.min > 0 {
                collect_literals(&rep.sub, out);
            }
        }
        HirKind::Capture(cap) => {
            collect_literals(&cap.sub, out);
        }
        _ => {}
    }
}

pub fn search(index: &Index, pattern: &str, _root: &Path) -> Result<SearchResult> {
    let literals = extract_literals(pattern);

    let candidates = match index.meta.mode {
        IndexMode::Trigram => find_candidates_trigram(index, &literals),
        IndexMode::Sparse => find_candidates_sparse(index, &literals),
    };

    let candidate_count = candidates.len();
    let re = Regex::new(pattern)?;
    let matches = Mutex::new(Vec::new());

    candidates.par_iter().for_each(|&file_id| {
        let path_str = index.file_path(file_id);

        // mmap candidate files instead of fs::read — avoids kernel-to-userspace copy
        let file = match File::open(path_str) {
            Ok(f) => f,
            Err(_) => return,
        };
        let data = match unsafe { memmap2::MmapOptions::new().map(&file) } {
            Ok(m) => m,
            Err(_) => return,
        };

        let mut file_matches = Vec::new();
        for (line_idx, line) in data.split(|&b| b == b'\n').enumerate() {
            if re.is_match(line) {
                file_matches.push(Match {
                    path: path_str.to_string(),
                    line_number: line_idx + 1,
                    line: String::from_utf8_lossy(line).to_string(),
                });
            }
        }

        if !file_matches.is_empty() {
            matches.lock().unwrap().extend(file_matches);
        }
    });

    let mut matches = matches.into_inner().unwrap();
    matches.sort_by(|a, b| a.path.cmp(&b.path).then(a.line_number.cmp(&b.line_number)));

    Ok(SearchResult {
        matches,
        candidate_count,
        total_files: index.file_count(),
        literals_extracted: literals,
    })
}

fn find_candidates_trigram(index: &Index, literals: &[String]) -> Vec<u32> {
    let mut all_tokens: Vec<u32> = Vec::new();
    for lit in literals {
        if let Some(tokens) = trigram::extract_from_pattern(lit) {
            all_tokens.extend(tokens);
        }
    }
    all_tokens.sort_unstable();
    all_tokens.dedup();
    find_base_candidates_trigram(index, &all_tokens)
}

/// Find candidates from the base index using pre-extracted trigram tokens.
/// Public so the daemon can call it directly.
pub fn find_base_candidates_trigram(index: &Index, tokens: &[u32]) -> Vec<u32> {
    if tokens.is_empty() {
        return (0..index.file_count() as u32).collect();
    }

    let mut posting_lists: Vec<&[u32]> = tokens
        .iter()
        .filter_map(|&t| index.get_trigram_posting(t))
        .collect();

    if posting_lists.is_empty() {
        return vec![];
    }

    posting_lists.sort_by_key(|l| l.len());
    let mut result = posting_lists[0].to_vec();
    for &list in &posting_lists[1..] {
        result = galloping_intersect(&result, list);
        if result.is_empty() {
            break;
        }
    }
    result
}

fn find_candidates_sparse(index: &Index, literals: &[String]) -> Vec<u32> {
    let mut all_hashes: Vec<u64> = Vec::new();
    for lit in literals {
        all_hashes.extend(sparse_ngram::extract_from_query(lit));
    }
    all_hashes.sort_unstable();
    all_hashes.dedup();
    find_base_candidates_sparse(index, &all_hashes)
}

/// Find candidates from the base index using pre-extracted sparse hashes.
/// Public so the daemon can call it directly.
pub fn find_base_candidates_sparse(index: &Index, hashes: &[u64]) -> Vec<u32> {
    if hashes.is_empty() {
        return (0..index.file_count() as u32).collect();
    }

    let mut posting_lists: Vec<&[u32]> = hashes
        .iter()
        .filter_map(|&h| index.get_sparse_posting(h))
        .collect();

    if posting_lists.is_empty() {
        return (0..index.file_count() as u32).collect();
    }

    posting_lists.sort_by_key(|l| l.len());
    let mut result = posting_lists[0].to_vec();
    for &list in &posting_lists[1..] {
        result = galloping_intersect(&result, list);
        if result.is_empty() {
            break;
        }
    }
    result
}

/// Galloping (exponential search) intersection.
/// O(n * log(m/n)) where n = min(|a|, |b|), m = max(|a|, |b|).
/// Much faster than linear merge when lists differ greatly in size.
fn galloping_intersect(small: &[u32], large: &[u32]) -> Vec<u32> {
    // Ensure `small` is actually smaller
    let (small, large) = if small.len() <= large.len() {
        (small, large)
    } else {
        (large, small)
    };

    let mut result = Vec::with_capacity(small.len().min(64));
    let mut lo = 0usize;

    for &val in small {
        // Galloping phase: exponentially search forward in `large`
        if lo >= large.len() {
            break;
        }
        if large[lo] > val {
            continue;
        }

        // Exponential search for val starting at lo
        let mut bound = 1;
        while lo + bound < large.len() && large[lo + bound] < val {
            bound *= 2;
        }

        // Binary search in [lo + bound/2, min(lo + bound, len))
        let start = lo + bound / 2;
        let end = (lo + bound + 1).min(large.len());
        match large[start..end].binary_search(&val) {
            Ok(pos) => {
                result.push(val);
                lo = start + pos + 1;
            }
            Err(pos) => {
                lo = start + pos;
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_literals_simple() {
        let lits = extract_literals("handleRequest");
        assert_eq!(lits, vec!["handleRequest"]);
    }

    #[test]
    fn test_extract_literals_with_regex() {
        let lits = extract_literals(r"handle\w+Request");
        assert!(lits.contains(&"handle".to_string()));
        assert!(lits.contains(&"Request".to_string()));
    }

    #[test]
    fn test_extract_literals_pure_wildcard() {
        let lits = extract_literals(".*");
        assert!(lits.is_empty());
    }

    #[test]
    fn test_galloping_intersect() {
        assert_eq!(galloping_intersect(&[1, 3, 5, 7], &[2, 3, 5, 8]), vec![3, 5]);
        assert_eq!(galloping_intersect(&[1, 2, 3], &[4, 5, 6]), Vec::<u32>::new());
        assert_eq!(galloping_intersect(&[1, 2, 3], &[1, 2, 3]), vec![1, 2, 3]);
    }

    #[test]
    fn test_galloping_asymmetric() {
        // Small list vs large list — galloping should shine here
        let small = vec![50, 500, 5000];
        let large: Vec<u32> = (0..10000).collect();
        assert_eq!(galloping_intersect(&small, &large), vec![50, 500, 5000]);
    }

    #[test]
    fn test_galloping_empty() {
        assert_eq!(galloping_intersect(&[], &[1, 2, 3]), Vec::<u32>::new());
        assert_eq!(galloping_intersect(&[1, 2], &[]), Vec::<u32>::new());
    }
}
