mod daemon;
mod gitsync;
mod index;
mod overlay;
mod querylog;
mod search;
mod sparse_ngram;
mod trigram;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "instantgrep", about = "Indexed fast regex search")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, ValueEnum)]
enum Mode {
    Trigram,
    Sparse,
}

#[derive(Subcommand)]
enum Command {
    /// Build the search index for a directory
    Index {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(long)]
        index_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "sparse")]
        mode: Mode,
    },

    /// Search for a pattern using the index
    Search {
        pattern: String,
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(long)]
        index_dir: Option<PathBuf>,
        #[arg(long, default_value = "true")]
        auto_index: bool,
        /// Use the daemon if running (faster for repeated searches)
        #[arg(long, short = 'd')]
        daemon: bool,
    },

    /// Show index statistics
    Stats {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(long)]
        index_dir: Option<PathBuf>,
    },

    /// Start the central daemon (watches multiple repos, sub-ms searches)
    Daemon {
        /// Repo directories to watch (auto-loads more on first search)
        #[arg(default_value = ".")]
        paths: Vec<PathBuf>,
    },

    /// Show status of the running daemon
    Status,

    /// Trigger git sync on all daemon-managed repos (fetch + fast-forward pull)
    Sync,
}

fn resolve_index_dir(path: &PathBuf, index_dir: &Option<PathBuf>) -> PathBuf {
    index_dir
        .clone()
        .unwrap_or_else(|| path.join(".instantgrep"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Index { path, index_dir, mode } => {
            let root = path.canonicalize()?;
            let idx_dir = resolve_index_dir(&root, &index_dir);
            let index_mode = match mode {
                Mode::Trigram => index::IndexMode::Trigram,
                Mode::Sparse => index::IndexMode::Sparse,
            };
            eprintln!("Building {:?} index for {}...", index_mode, root.display());
            let stats = index::build(&root, &idx_dir, index_mode)?;
            print_index_stats(&stats);
        }

        Command::Search { pattern, path, index_dir, auto_index, daemon: use_daemon } => {
            let root = path.canonicalize()?;

            // Try daemon first if requested
            if use_daemon {
                match daemon::query(&root, &pattern) {
                    Ok(resp) => {
                        let root_str = root.to_str().unwrap_or("");
                        for m in &resp.matches {
                            let display = m.path.strip_prefix(root_str)
                                .unwrap_or(&m.path)
                                .trim_start_matches('/');
                            println!("{}:{}:{}", display, m.line_number, m.line);
                        }
                        let file_count = resp.matches.iter()
                            .map(|m| &m.path)
                            .collect::<std::collections::HashSet<_>>()
                            .len();
                        eprintln!(
                            "\n{} matches in {} files (searched {}/{} candidates) [{:.0}us / {:.1}ms]",
                            resp.matches.len(), file_count,
                            resp.candidate_count, resp.total_files,
                            resp.elapsed_us,
                            resp.elapsed_us as f64 / 1000.0,
                        );
                        if !resp.literals.is_empty() {
                            eprintln!("  Literals: {:?}", resp.literals);
                        }
                        querylog::log_query(&root, &querylog::QueryLogEntry {
                            timestamp: querylog::now_iso8601(),
                            pattern: pattern.clone(),
                            root: root.display().to_string(),
                            duration_ms: resp.elapsed_us as f64 / 1000.0,
                            match_count: resp.matches.len(),
                            candidate_count: resp.candidate_count,
                            total_files: resp.total_files,
                            mode: "daemon".to_string(),
                            source: "cli-daemon".to_string(),
                        });
                        return Ok(());
                    }
                    Err(e) => {
                        eprintln!("Daemon not available ({}), falling back to direct search", e);
                    }
                }
            }

            let idx_dir = resolve_index_dir(&root, &index_dir);

            let idx = match index::Index::open(&idx_dir) {
                Ok(idx) => {
                    if idx.is_stale(&root) {
                        let changed = idx.changed_files(&root);
                        if auto_index && changed.len() > 100 {
                            eprintln!("Index is stale ({} files changed), rebuilding...", changed.len());
                            let mode = idx.meta.mode;
                            drop(idx);
                            index::build(&root, &idx_dir, mode)?;
                            index::Index::open(&idx_dir)?
                        } else if !changed.is_empty() {
                            eprintln!(
                                "Note: {} files changed since index was built (run `instantgrep index` to rebuild)",
                                changed.len()
                            );
                            idx
                        } else {
                            idx
                        }
                    } else {
                        idx
                    }
                }
                Err(_) if auto_index => {
                    eprintln!("No index found, building...");
                    index::build(&root, &idx_dir, index::IndexMode::Sparse)?;
                    index::Index::open(&idx_dir)?
                }
                Err(e) => return Err(e),
            };

            let start = Instant::now();
            let result = search::search(&idx, &pattern, &root)?;
            let elapsed = start.elapsed();

            for m in &result.matches {
                let display_path = m.path
                    .strip_prefix(root.to_str().unwrap_or(""))
                    .unwrap_or(&m.path)
                    .trim_start_matches('/');
                println!("{}:{}:{}", display_path, m.line_number, m.line);
            }

            let file_count = result.matches.iter()
                .map(|m| &m.path)
                .collect::<std::collections::HashSet<_>>()
                .len();
            eprintln!(
                "\n{} matches in {} files (searched {}/{} candidates, {:?} mode) [{:.1}ms]",
                result.matches.len(), file_count,
                result.candidate_count, result.total_files,
                idx.meta.mode, elapsed.as_secs_f64() * 1000.0,
            );
            if !result.literals_extracted.is_empty() {
                eprintln!("  Literals: {:?}", result.literals_extracted);
            }
            querylog::log_query(&root, &querylog::QueryLogEntry {
                timestamp: querylog::now_iso8601(),
                pattern: pattern.clone(),
                root: root.display().to_string(),
                duration_ms: elapsed.as_secs_f64() * 1000.0,
                match_count: result.matches.len(),
                candidate_count: result.candidate_count,
                total_files: result.total_files,
                mode: format!("{:?}", idx.meta.mode),
                source: "cli".to_string(),
            });
        }

        Command::Stats { path, index_dir } => {
            let root = path.canonicalize()?;
            let idx_dir = resolve_index_dir(&root, &index_dir);
            let idx = index::Index::open(&idx_dir)?;

            eprintln!("Index:     {}", idx_dir.display());
            eprintln!("Mode:      {:?}", idx.meta.mode);
            eprintln!("Files:     {} ({} indexed)", idx.meta.file_count, idx.meta.indexed_count);
            eprintln!("Tokens:    {}", idx.meta.token_count);
            if let Some(ref commit) = idx.meta.git_commit {
                eprintln!("Git HEAD:  {}", &commit[..12.min(commit.len())]);
                if idx.is_stale(&root) {
                    let changed = idx.changed_files(&root);
                    eprintln!("Status:    STALE ({} files changed)", changed.len());
                } else {
                    eprintln!("Status:    up-to-date");
                }
            }
            // Check if daemon is running
            let sock = crate::daemon::central_socket_path();
            if sock.exists() {
                eprintln!("Daemon:    running ({})", sock.display());
            }
            for name in ["index.lookup", "index.postings", "index.files", "index.meta"] {
                let p = idx_dir.join(name);
                if let Ok(meta) = std::fs::metadata(&p) {
                    eprintln!("  {}: {} KB", name, meta.len() / 1024);
                }
            }
        }

        Command::Daemon { paths } => {
            let roots: Vec<PathBuf> = paths
                .iter()
                .filter_map(|p| p.canonicalize().ok())
                .collect();
            daemon::start_central(&roots)?;
        }

        Command::Status => {
            match daemon::query_status() {
                Ok(status) => {
                    if status.repos.is_empty() {
                        eprintln!("Daemon running, no repos loaded.");
                    } else {
                        eprintln!("Daemon: {} repos", status.repos.len());
                        for r in &status.repos {
                            eprintln!(
                                "  {} ({}, {} files, {} overlay, {} tombstones)",
                                r.root, r.mode, r.indexed_files, r.overlay_files, r.tombstones
                            );
                        }
                    }
                }
                Err(e) => eprintln!("Daemon not running: {}", e),
            }
        }

        Command::Sync => {
            eprintln!("Syncing all repos...");
            match daemon::query_sync() {
                Ok(resp) => {
                    eprintln!("Checked {} repos:", resp.total);
                    if resp.updated.is_empty() {
                        eprintln!("  All up-to-date.");
                    } else {
                        for u in &resp.updated {
                            eprintln!("  Updated: {}", u);
                        }
                    }
                    if resp.skipped > 0 {
                        eprintln!("  {} skipped (dirty or detached)", resp.skipped);
                    }
                    for e in &resp.errors {
                        eprintln!("  Error: {}", e);
                    }
                }
                Err(e) => eprintln!("Daemon not running: {}", e),
            }
        }
    }

    Ok(())
}

fn print_index_stats(stats: &index::IndexStats) {
    eprintln!("\nIndex built ({:?} mode):", stats.mode);
    eprintln!("  Files:      {} found, {} indexed", stats.file_count, stats.indexed_count);
    eprintln!("  Tokens:     {}", stats.token_count);
    eprintln!("  Lookup:     {} KB", stats.lookup_bytes / 1024);
    eprintln!("  Postings:   {} KB", stats.postings_bytes / 1024);
    if let Some(ref commit) = stats.git_commit {
        eprintln!("  Git HEAD:   {}", &commit[..12.min(commit.len())]);
    }
    eprintln!("  Time:       {} ms", stats.elapsed_ms);
}
