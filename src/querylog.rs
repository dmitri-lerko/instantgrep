/// Persistent query logging for tracking instantgrep usage.
///
/// Appends one JSON line per query to `~/.instantgrep/query.log` (central log).
/// Fields: timestamp, pattern, root, duration_ms, match_count, candidate_count, total_files, mode, source.

use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

#[derive(Serialize)]
pub struct QueryLogEntry {
    pub timestamp: String,
    pub pattern: String,
    pub root: String,
    pub duration_ms: f64,
    pub match_count: usize,
    pub candidate_count: usize,
    pub total_files: usize,
    pub mode: String,
    pub source: String,
}

/// Append a query log entry to `~/.instantgrep/query.log`.
/// Silently ignores errors (logging should never break searches).
pub fn log_query(_root: &Path, entry: &QueryLogEntry) {
    let home = match std::env::var("HOME") {
        Ok(h) => h,
        Err(_) => return,
    };
    let log_dir = Path::new(&home).join(".instantgrep");
    let _ = fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("query.log");

    let line = match serde_json::to_string(entry) {
        Ok(s) => s,
        Err(_) => return,
    };

    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path);

    if let Ok(mut f) = file {
        let _ = writeln!(f, "{}", line);
    }
}

/// Get current UTC timestamp as ISO 8601 string.
/// Uses a simple approach without pulling in chrono.
pub fn now_iso8601() -> String {
    use std::time::SystemTime;
    let duration = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = duration.as_secs();

    // Convert to date-time components
    let days = secs / 86400;
    let time_secs = secs % 86400;
    let hours = time_secs / 3600;
    let mins = (time_secs % 3600) / 60;
    let s = time_secs % 60;

    // Days since epoch to Y-M-D (simplified Gregorian)
    let mut y = 1970i64;
    let mut remaining = days as i64;
    loop {
        let year_days = if is_leap(y) { 366 } else { 365 };
        if remaining < year_days {
            break;
        }
        remaining -= year_days;
        y += 1;
    }
    let leap = is_leap(y);
    let month_days = [
        31,
        if leap { 29 } else { 28 },
        31, 30, 31, 30, 31, 31, 30, 31, 30, 31,
    ];
    let mut m = 1u32;
    for &md in &month_days {
        if remaining < md {
            break;
        }
        remaining -= md;
        m += 1;
    }
    let d = remaining + 1;

    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y, m, d, hours, mins, s
    )
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}
