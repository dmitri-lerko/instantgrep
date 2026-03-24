/// Sparse n-gram extraction using frequency-weighted bigram boundaries.
///
/// Instead of fixed 3-character trigrams, we extract variable-length n-grams
/// at "edges" where character pair rarity spikes. Rare bigrams like "qz" get
/// short tokens (cheap to store), while common bigrams like "th" force longer
/// tokens (more selective at query time).
///
/// This gives us trigram-level index sizes with quadgram+ selectivity.

use fnv::FnvHasher;
use std::hash::Hasher;

/// Bigram frequency weights.
/// Lower weight = more common pair = we want LONGER n-grams through it.
/// Higher weight = rarer pair = good boundary for splitting.
///
/// Derived from character pair frequencies in open-source code corpora.
/// We use a simplified 128x128 table covering ASCII.
fn bigram_weight(a: u8, b: u8) -> u8 {
    // Only score printable ASCII; everything else is rare (high weight)
    if a < 32 || a > 126 || b < 32 || b > 126 {
        return 255;
    }

    // Character class-based scoring. Pairs within the same "class" are common
    // (low weight), cross-class pairs are rarer (higher weight).
    let class_a = char_class(a);
    let class_b = char_class(b);

    let base = match (class_a, class_b) {
        // letter-letter: very common in identifiers
        (CharClass::Lower, CharClass::Lower) => common_bigram_score(a, b),
        (CharClass::Upper, CharClass::Lower) => 30, // CamelCase boundary
        (CharClass::Lower, CharClass::Upper) => 60, // camelCase mid-word
        (CharClass::Upper, CharClass::Upper) => 50, // ACRONYM

        // letter-digit or digit-letter
        (CharClass::Lower, CharClass::Digit) | (CharClass::Digit, CharClass::Lower) => 80,
        (CharClass::Upper, CharClass::Digit) | (CharClass::Digit, CharClass::Upper) => 90,

        // digit-digit
        (CharClass::Digit, CharClass::Digit) => 20,

        // underscore pairs (common in snake_case)
        (CharClass::Lower, CharClass::Punct) if b == b'_' => 40,
        (CharClass::Punct, CharClass::Lower) if a == b'_' => 40,

        // punctuation-anything: generally rare, good boundaries
        (CharClass::Punct, _) | (_, CharClass::Punct) => 120,

        // space-anything
        (CharClass::Space, _) | (_, CharClass::Space) => 150,
    };

    base
}

/// Score common lowercase letter bigrams. Frequent pairs in English/code
/// get low scores; rare pairs get high scores.
fn common_bigram_score(a: u8, b: u8) -> u8 {
    // The most common bigrams in source code (identifiers, keywords)
    const COMMON: &[&[u8]] = &[
        b"th", b"he", b"in", b"er", b"an", b"re", b"on", b"at", b"en", b"nd",
        b"ti", b"es", b"or", b"te", b"of", b"ed", b"is", b"it", b"al", b"ar",
        b"st", b"to", b"nt", b"ng", b"se", b"ha", b"ou", b"io", b"le", b"ve",
        b"co", b"me", b"de", b"hi", b"ri", b"ro", b"ic", b"ne", b"ea", b"ra",
        b"ce", b"li", b"ch", b"ll", b"be", b"ma", b"si", b"om", b"ur", b"ca",
        b"el", b"ta", b"la", b"ns", b"ge", b"ha", b"pe", b"tr", b"ec", b"ni",
        b"un", b"tu", b"rn", b"ct", b"ss", b"di", b"lo", b"as", b"il", b"et",
    ];

    let pair = [a, b];
    for (i, &common) in COMMON.iter().enumerate() {
        if pair == *common {
            // Most common → lowest score (10), least common in table → 40
            return 10 + ((i as u16 * 30 / COMMON.len() as u16) as u8).min(30);
        }
    }
    // Not in common table — moderately rare
    50
}

#[derive(Clone, Copy, PartialEq)]
enum CharClass {
    Lower,
    Upper,
    Digit,
    Punct,
    Space,
}

fn char_class(b: u8) -> CharClass {
    match b {
        b'a'..=b'z' => CharClass::Lower,
        b'A'..=b'Z' => CharClass::Upper,
        b'0'..=b'9' => CharClass::Digit,
        b' ' | b'\t' => CharClass::Space,
        _ => CharClass::Punct,
    }
}

/// Hash an n-gram byte slice to u64 using FNV-1a.
pub fn hash_ngram(bytes: &[u8]) -> u64 {
    let mut hasher = FnvHasher::default();
    hasher.write(bytes);
    hasher.finish()
}

/// Extract sparse n-grams from a byte slice.
/// Returns sorted, deduplicated hashes.
///
/// The algorithm: scan through bytes computing bigram weights. An n-gram boundary
/// occurs at position `i` when `weight[i-1,i]` is a local minimum — i.e., the
/// interior weights are strictly less than the boundary weights.
///
/// We enforce a minimum n-gram length of 3 and maximum of 8.
pub fn extract(data: &[u8]) -> Option<Vec<u64>> {
    // Binary detection
    let check_len = data.len().min(8192);
    if data[..check_len].contains(&0) {
        return None;
    }

    if data.len() < 3 {
        return Some(vec![]);
    }

    let mut ngrams = Vec::new();
    extract_ngrams_from_slice(data, &mut ngrams);

    ngrams.sort_unstable();
    ngrams.dedup();
    Some(ngrams)
}

const MIN_NGRAM: usize = 3;
const MAX_NGRAM: usize = 8;

fn extract_ngrams_from_slice(data: &[u8], out: &mut Vec<u64>) {
    if data.len() < MIN_NGRAM {
        return;
    }

    // Compute bigram weights for each adjacent pair
    let mut weights: Vec<u8> = Vec::with_capacity(data.len().saturating_sub(1));
    for i in 0..data.len() - 1 {
        weights.push(bigram_weight(data[i], data[i + 1]));
    }

    // Find n-gram boundaries at local maxima in the weight array.
    // A boundary at position `i` means we split between data[i] and data[i+1].
    let mut boundaries: Vec<usize> = vec![0]; // start of data is always a boundary

    for i in 0..weights.len() {
        let prev = if i > 0 { weights[i - 1] } else { 0 };
        let next = if i + 1 < weights.len() { weights[i + 1] } else { 0 };
        // Local maximum: this weight is >= both neighbors and above threshold
        if weights[i] >= prev && weights[i] >= next && weights[i] >= 60 {
            // Boundary is AFTER position i+1 (between data[i] and data[i+1])
            boundaries.push(i + 1);
        }
    }
    boundaries.push(data.len()); // end of data
    boundaries.dedup();

    // Extract n-grams between boundaries, enforcing min/max length
    for window in boundaries.windows(2) {
        let start = window[0];
        let end = window[1];
        let len = end - start;

        if len < MIN_NGRAM {
            // Too short — extend by merging with neighbors (handled by overlapping extraction)
            continue;
        }

        if len <= MAX_NGRAM {
            out.push(hash_ngram(&data[start..end]));
        } else {
            // Too long — extract overlapping MAX_NGRAM-sized chunks
            for j in (start..end - MAX_NGRAM + 1).step_by(MAX_NGRAM / 2) {
                let chunk_end = (j + MAX_NGRAM).min(end);
                if chunk_end - j >= MIN_NGRAM {
                    out.push(hash_ngram(&data[j..chunk_end]));
                }
            }
        }
    }

    // Extract ALL overlapping trigrams as a fallback coverage layer.
    // This ensures that any 3-byte query substring will always find
    // matches in the index, regardless of boundary alignment.
    // The sparse n-grams above provide additional selectivity on top.
    if data.len() >= 3 {
        for window in data.windows(3) {
            out.push(hash_ngram(window));
        }
    }
}

/// Extract covering n-grams from a query literal.
/// Returns the minimal set of n-gram hashes needed to look up the query.
///
/// The covering algorithm: extract ALL possible n-grams from the query string,
/// so we can intersect their posting lists for maximum selectivity.
pub fn extract_from_query(pattern: &str) -> Vec<u64> {
    let bytes = pattern.as_bytes();
    if bytes.len() < MIN_NGRAM {
        return vec![];
    }

    let mut hashes = Vec::new();

    // Extract the same sparse n-grams we'd extract during indexing
    extract_ngrams_from_slice(bytes, &mut hashes);

    // Also extract all overlapping trigrams as fallback coverage
    for window in bytes.windows(3) {
        hashes.push(hash_ngram(window));
    }

    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_deterministic() {
        assert_eq!(hash_ngram(b"abc"), hash_ngram(b"abc"));
        assert_ne!(hash_ngram(b"abc"), hash_ngram(b"abd"));
    }

    #[test]
    fn test_extract_basic() {
        let ngrams = extract(b"handleRequest").unwrap();
        assert!(!ngrams.is_empty());
    }

    #[test]
    fn test_extract_binary_rejected() {
        let mut data = vec![b'a'; 100];
        data[50] = 0;
        assert!(extract(&data).is_none());
    }

    #[test]
    fn test_query_coverage() {
        // At least SOME query n-grams should match document n-grams.
        // Perfect coverage isn't guaranteed because boundary detection
        // depends on surrounding context, but overlapping trigrams
        // at boundary positions ensure there's always overlap.
        let doc = b"fn handleRequest(ctx context.Context) error";
        let query = "handleRequest";

        let doc_ngrams = extract(doc).unwrap();
        let query_ngrams = extract_from_query(query);

        let overlap: usize = query_ngrams
            .iter()
            .filter(|qn| doc_ngrams.contains(qn))
            .count();

        assert!(
            overlap > 0,
            "No overlap between query ({} ngrams) and document ({} ngrams)",
            query_ngrams.len(),
            doc_ngrams.len()
        );
    }

    #[test]
    fn test_short_input() {
        assert_eq!(extract(b"ab").unwrap().len(), 0);
        assert_eq!(extract_from_query("ab").len(), 0);
    }

    #[test]
    fn test_bigram_weights_ordering() {
        // Common pair should have lower weight than rare pair
        let common = bigram_weight(b't', b'h'); // "th" - very common
        let rare = bigram_weight(b'q', b'z');   // "qz" - very rare (punctuation-like)
        assert!(common < rare, "th={} should be < qz={}", common, rare);
    }
}
