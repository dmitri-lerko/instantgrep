/// Trigram extraction and utilities.
///
/// A trigram is a 3-byte sequence packed into a u32 for fast hashing and comparison.
/// We extract overlapping trigrams from file contents and use them as index keys.

/// Pack 3 bytes into a u32 trigram.
#[inline]
pub fn pack(a: u8, b: u8, c: u8) -> u32 {
    (a as u32) << 16 | (b as u32) << 8 | (c as u32)
}

/// Extract all unique trigrams from a byte slice.
/// Skips files that appear to be binary (contain null bytes in the first 8KB).
pub fn extract(data: &[u8]) -> Option<Vec<u32>> {
    // Binary detection: check first 8KB for null bytes
    let check_len = data.len().min(8192);
    if data[..check_len].contains(&0) {
        return None;
    }

    let mut trigrams = Vec::new();
    if data.len() < 3 {
        return Some(trigrams);
    }

    for window in data.windows(3) {
        trigrams.push(pack(window[0], window[1], window[2]));
    }

    trigrams.sort_unstable();
    trigrams.dedup();
    Some(trigrams)
}

/// Extract trigrams from a literal search string.
/// Returns None if the string is too short to produce trigrams.
pub fn extract_from_pattern(pattern: &str) -> Option<Vec<u32>> {
    let bytes = pattern.as_bytes();
    if bytes.len() < 3 {
        return None;
    }

    let mut trigrams = Vec::new();
    for window in bytes.windows(3) {
        trigrams.push(pack(window[0], window[1], window[2]));
    }
    trigrams.sort_unstable();
    trigrams.dedup();
    Some(trigrams)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_roundtrip() {
        let t = pack(b'a', b'b', b'c');
        assert_eq!(t >> 16 & 0xFF, b'a' as u32);
        assert_eq!(t >> 8 & 0xFF, b'b' as u32);
        assert_eq!(t & 0xFF, b'c' as u32);
    }

    #[test]
    fn test_extract_basic() {
        let data = b"abcde";
        let trigrams = extract(data).unwrap();
        assert_eq!(trigrams.len(), 3); // abc, bcd, cde
    }

    #[test]
    fn test_extract_deduplicates() {
        let data = b"abcabc";
        let trigrams = extract(data).unwrap();
        // abc, bca, cab, abc(dup) → 3 unique
        assert_eq!(trigrams.len(), 3);
    }

    #[test]
    fn test_binary_detection() {
        let mut data = vec![b'a'; 100];
        data[50] = 0;
        assert!(extract(&data).is_none());
    }
}
