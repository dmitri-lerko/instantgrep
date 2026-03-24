/// Central daemon: single process managing multiple repo indexes.
///
/// Architecture:
///   - Central socket at ~/.instantgrep/daemon.sock
///   - Each repo gets its own base index + overlay + file watcher
///   - Repos auto-load on first search (index built if missing)
///   - Periodic compaction per repo
///
/// Protocol (newline-delimited JSON over Unix socket):
///   Search:   {"action": "search", "root": "/path/to/repo", "pattern": "..."}
///   Status:   {"action": "status"}
///   Response: {"matches": [...], "candidate_count": N, "total_files": N, "elapsed_us": N}

use anyhow::Result;
use notify::{Event, EventKind, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::gitsync;
use crate::index::{self, Index, IndexMode};
use crate::overlay::Overlay;
use crate::querylog;
use crate::search;
use crate::sparse_ngram;
use crate::trigram;

#[derive(Serialize, Deserialize)]
struct Request {
    action: String,
    #[serde(default)]
    pattern: String,
    #[serde(default)]
    root: String,
}

#[derive(Serialize, Deserialize)]
pub struct SearchResponse {
    pub matches: Vec<MatchEntry>,
    pub candidate_count: usize,
    pub total_files: usize,
    pub elapsed_us: u64,
    pub literals: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlay_info: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub struct MatchEntry {
    pub path: String,
    pub line_number: usize,
    pub line: String,
}

#[derive(Serialize, Deserialize)]
pub struct StatusResponse {
    pub repos: Vec<RepoStatus>,
}

#[derive(Serialize, Deserialize)]
pub struct RepoStatus {
    pub root: String,
    pub mode: String,
    pub indexed_files: usize,
    pub overlay_files: usize,
    pub tombstones: usize,
}

#[derive(Serialize, Deserialize)]
pub struct SyncResponse {
    pub total: usize,
    pub updated: Vec<String>,
    pub skipped: usize,
    pub errors: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct ErrorResponse {
    error: String,
}

/// Per-repo searchable state (shared across threads).
struct RepoState {
    index: Index,
    overlay: Overlay,
    root: PathBuf,
    index_dir: PathBuf,
}

/// Central daemon state managing multiple repos.
struct CentralState {
    repos: Mutex<HashMap<String, Arc<RepoState>>>,
    /// Watchers kept alive but not shared across threads.
    _watchers: Mutex<Vec<Box<dyn Watcher + Send>>>,
}

pub fn central_socket_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let dir = Path::new(&home).join(".instantgrep");
    dir.join("daemon.sock")
}

const MAX_FILES_EAGER: usize = 50_000;

fn load_repo(root: &Path) -> Result<(Arc<RepoState>, Box<dyn Watcher + Send>)> {
    let root = root.canonicalize()?;
    let index_dir = root.join(".instantgrep");

    // Build index if missing
    let idx = match Index::open(&index_dir) {
        Ok(idx) => idx,
        Err(_) => {
            // Quick file count check before committing to a full index build
            let file_count = ignore::WalkBuilder::new(&root)
                .hidden(true)
                .git_ignore(true)
                .build()
                .take(MAX_FILES_EAGER + 1)
                .count();
            if file_count > MAX_FILES_EAGER {
                anyhow::bail!(
                    "Skipping {} ({} files exceeds {} limit, use `instantgrep index` manually)",
                    root.display(), file_count, MAX_FILES_EAGER
                );
            }
            eprintln!("  Building index for {}...", root.display());
            index::build(&root, &index_dir, IndexMode::Sparse)?;
            Index::open(&index_dir)?
        }
    };

    let overlay = Overlay::new(&idx);

    eprintln!(
        "  Loaded: {} ({:?}, {} files)",
        root.display(),
        idx.meta.mode,
        idx.meta.indexed_count
    );

    // Start file watcher for this repo
    let overlay_ref = unsafe {
        // Safety: RepoState owns both the overlay and the watcher.
        // The watcher callback references the overlay, and both live
        // in the Arc<RepoState> which outlives the watcher.
        &*(&overlay as *const Overlay)
    };

    let index_dir_clone = index_dir.clone();
    let mut watcher = notify::recommended_watcher(move |res: Result<Event, notify::Error>| {
        let event = match res {
            Ok(e) => e,
            Err(_) => return,
        };

        for path in &event.paths {
            if path.starts_with(&index_dir_clone) {
                continue;
            }
            if path
                .file_name()
                .map_or(false, |n| n.to_string_lossy().starts_with('.'))
            {
                continue;
            }
            if path.is_dir() {
                continue;
            }

            match event.kind {
                EventKind::Create(_) | EventKind::Modify(_) => {
                    overlay_ref.upsert(path);
                }
                EventKind::Remove(_) => {
                    overlay_ref.remove(path);
                }
                _ => {}
            }
        }
    })?;

    watcher.watch(&root, RecursiveMode::Recursive)?;
    eprintln!("  Watching: {}", root.display());

    Ok((
        Arc::new(RepoState {
            index: idx,
            overlay,
            root: root.to_path_buf(),
            index_dir,
        }),
        Box::new(watcher),
    ))
}

pub fn start_central(initial_roots: &[PathBuf]) -> Result<()> {
    let sock_path = central_socket_path();
    let sock_dir = sock_path.parent().unwrap();
    std::fs::create_dir_all(sock_dir)?;

    if sock_path.exists() {
        std::fs::remove_file(&sock_path)?;
    }

    let state = Arc::new(CentralState {
        repos: Mutex::new(HashMap::new()),
        _watchers: Mutex::new(Vec::new()),
    });

    // Load initial repos
    for root in initial_roots {
        match load_repo(root) {
            Ok((repo, watcher)) => {
                let key = repo.root.display().to_string();
                state.repos.lock().unwrap().insert(key, repo);
                state._watchers.lock().unwrap().push(watcher);
            }
            Err(e) => eprintln!("Warning: failed to load {}: {}", root.display(), e),
        }
    }

    let repo_count = state.repos.lock().unwrap().len();
    eprintln!(
        "\nCentral daemon started: {} repos loaded",
        repo_count
    );

    // Compaction thread
    let compact_state = state.clone();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(300));
            let repos: Vec<Arc<RepoState>> = compact_state
                .repos
                .lock()
                .unwrap()
                .values()
                .cloned()
                .collect();
            for repo in repos {
                let overlay_count = repo.overlay.overlay_count();
                let tombstone_count = repo.overlay.tombstone_count();
                if overlay_count + tombstone_count > 500 {
                    eprintln!(
                        "Compacting {}: {} overlay, {} tombstones",
                        repo.root.display(),
                        overlay_count,
                        tombstone_count
                    );
                    match index::build(&repo.root, &repo.index_dir, repo.index.meta.mode) {
                        Ok(stats) => {
                            eprintln!(
                                "Compaction done: {} files in {}ms",
                                stats.indexed_count, stats.elapsed_ms
                            );
                        }
                        Err(e) => eprintln!("Compaction failed: {}", e),
                    }
                }
            }
        }
    });

    // Git sync thread — fetch & fast-forward pull every 10 minutes
    let sync_state = state.clone();
    std::thread::spawn(move || {
        // Wait 2 minutes before first sync to let startup complete
        std::thread::sleep(std::time::Duration::from_secs(120));
        loop {
            let roots: Vec<PathBuf> = sync_state
                .repos
                .lock()
                .unwrap()
                .values()
                .map(|r| r.root.clone())
                .collect();

            let results = gitsync::sync_repos_parallel(&roots);
            let mut updated = 0;
            let mut skipped = 0;
            let mut errors = 0;

            for (root, result) in &results {
                match result {
                    gitsync::SyncResult::Updated { from, to } => {
                        eprintln!("  git-sync: {} updated {}..{}", root.display(), from, to);
                        updated += 1;
                    }
                    gitsync::SyncResult::AlreadyUpToDate | gitsync::SyncResult::NotAGitRepo => {}
                    gitsync::SyncResult::Skipped(_) => skipped += 1,
                    gitsync::SyncResult::Error(e) => {
                        eprintln!("  git-sync error {}: {}", root.display(), e);
                        errors += 1;
                    }
                }
            }

            if updated > 0 || errors > 0 {
                eprintln!(
                    "git-sync: {} repos checked, {} updated, {} skipped, {} errors",
                    roots.len(), updated, skipped, errors
                );
            }

            std::thread::sleep(std::time::Duration::from_secs(600));
        }
    });

    eprintln!("Listening on: {}", sock_path.display());
    let listener = UnixListener::bind(&sock_path)?;

    for stream in listener.incoming() {
        let stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Accept error: {}", e);
                continue;
            }
        };

        let state = state.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_client(stream, &state) {
                eprintln!("Client error: {}", e);
            }
        });
    }

    Ok(())
}

fn get_or_load_repo(state: &CentralState, root_str: &str) -> Result<Arc<RepoState>> {
    let root = PathBuf::from(root_str)
        .canonicalize()
        .map_err(|e| anyhow::anyhow!("Invalid root path '{}': {}", root_str, e))?;
    let key = root.display().to_string();

    // Fast path: already loaded
    {
        let repos = state.repos.lock().unwrap();
        if let Some(repo) = repos.get(&key) {
            return Ok(repo.clone());
        }
    }

    // Slow path: load and register
    eprintln!("Auto-loading repo: {}", root.display());
    let (repo, watcher) = load_repo(&root)?;
    state.repos.lock().unwrap().insert(key, repo.clone());
    state._watchers.lock().unwrap().push(watcher);
    Ok(repo)
}

fn handle_client(stream: UnixStream, state: &CentralState) -> Result<()> {
    let reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                let resp = ErrorResponse {
                    error: format!("Invalid request: {}", e),
                };
                writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                continue;
            }
        };

        match req.action.as_str() {
            "search" => {
                if req.root.is_empty() {
                    let resp = ErrorResponse {
                        error: "Missing 'root' field".to_string(),
                    };
                    writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                    continue;
                }

                let repo = match get_or_load_repo(state, &req.root) {
                    Ok(r) => r,
                    Err(e) => {
                        let resp = ErrorResponse {
                            error: format!("Failed to load repo: {}", e),
                        };
                        writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                        continue;
                    }
                };

                let resp = do_search(&repo, &req.pattern)?;

                writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                writer.flush()?;
            }
            "status" => {
                let repos = state.repos.lock().unwrap();
                let statuses: Vec<RepoStatus> = repos
                    .values()
                    .map(|r| RepoStatus {
                        root: r.root.display().to_string(),
                        mode: format!("{:?}", r.index.meta.mode),
                        indexed_files: r.index.file_count(),
                        overlay_files: r.overlay.overlay_count(),
                        tombstones: r.overlay.tombstone_count(),
                    })
                    .collect();
                let resp = StatusResponse { repos: statuses };
                writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                writer.flush()?;
            }
            "sync" => {
                let roots: Vec<PathBuf> = state
                    .repos
                    .lock()
                    .unwrap()
                    .values()
                    .map(|r| r.root.clone())
                    .collect();

                let results = gitsync::sync_repos_parallel(&roots);
                let mut updated = Vec::new();
                let mut skipped = 0usize;
                let mut errors = Vec::new();

                for (root, result) in &results {
                    match result {
                        gitsync::SyncResult::Updated { from, to } => {
                            updated.push(format!("{} ({}..{})", root.display(), from, to));
                        }
                        gitsync::SyncResult::AlreadyUpToDate | gitsync::SyncResult::NotAGitRepo => {}
                        gitsync::SyncResult::Skipped(_) => skipped += 1,
                        gitsync::SyncResult::Error(e) => {
                            errors.push(format!("{}: {}", root.display(), e));
                        }
                    }
                }

                let resp = SyncResponse {
                    total: roots.len(),
                    updated,
                    skipped,
                    errors,
                };
                writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                writer.flush()?;
            }
            other => {
                let resp = ErrorResponse {
                    error: format!("Unknown action: '{}'. Use 'search', 'status', or 'sync'.", other),
                };
                writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
            }
        }
    }

    Ok(())
}

fn do_search(repo: &RepoState, pattern: &str) -> Result<SearchResponse> {
    let start = Instant::now();

    let literals = search::extract_literals(pattern);

    let base_candidates = match repo.index.meta.mode {
        IndexMode::Trigram => {
            let mut tokens: Vec<u32> = Vec::new();
            for lit in &literals {
                if let Some(t) = trigram::extract_from_pattern(lit) {
                    tokens.extend(t);
                }
            }
            tokens.sort_unstable();
            tokens.dedup();
            search::find_base_candidates_trigram(&repo.index, &tokens)
        }
        IndexMode::Sparse => {
            let mut hashes: Vec<u64> = Vec::new();
            for lit in &literals {
                hashes.extend(sparse_ngram::extract_from_query(lit));
            }
            hashes.sort_unstable();
            hashes.dedup();
            search::find_base_candidates_sparse(&repo.index, &hashes)
        }
    };

    let filtered = repo.overlay.filter_base_candidates(&base_candidates);

    let overlay_indices = match repo.index.meta.mode {
        IndexMode::Trigram => {
            let mut tokens: Vec<u32> = Vec::new();
            for lit in &literals {
                if let Some(t) = trigram::extract_from_pattern(lit) {
                    tokens.extend(t);
                }
            }
            repo.overlay.find_overlay_trigram(&tokens)
        }
        IndexMode::Sparse => {
            let mut hashes: Vec<u64> = Vec::new();
            for lit in &literals {
                hashes.extend(sparse_ngram::extract_from_query(lit));
            }
            repo.overlay.find_overlay_sparse(&hashes)
        }
    };

    let candidate_count = filtered.len() + overlay_indices.len();

    let re = regex::bytes::Regex::new(pattern)
        .map_err(|e| anyhow::anyhow!("Invalid regex: {}", e))?;

    let mut matches = Vec::new();

    for &file_id in &filtered {
        let path_str = repo.index.file_path(file_id);
        let data = match std::fs::File::open(path_str)
            .and_then(|f| unsafe { memmap2::MmapOptions::new().map(&f) })
        {
            Ok(m) => m,
            Err(_) => continue,
        };

        for (line_idx, line) in data.split(|&b| b == b'\n').enumerate() {
            if re.is_match(line) {
                matches.push(MatchEntry {
                    path: path_str.to_string(),
                    line_number: line_idx + 1,
                    line: String::from_utf8_lossy(line).to_string(),
                });
            }
        }
    }

    for idx in &overlay_indices {
        if let Some((path, data)) = repo.overlay.get_overlay_file(*idx) {
            for (line_idx, line) in data.split(|&b| b == b'\n').enumerate() {
                if re.is_match(line) {
                    matches.push(MatchEntry {
                        path: path.clone(),
                        line_number: line_idx + 1,
                        line: String::from_utf8_lossy(line).to_string(),
                    });
                }
            }
        }
    }

    matches.sort_by(|a, b| a.path.cmp(&b.path).then(a.line_number.cmp(&b.line_number)));

    let elapsed = start.elapsed();
    let overlay_count = repo.overlay.overlay_count();
    let tombstone_count = repo.overlay.tombstone_count();

    let resp = SearchResponse {
        candidate_count,
        total_files: repo.index.file_count(),
        elapsed_us: elapsed.as_micros() as u64,
        literals: literals.clone(),
        overlay_info: if overlay_count > 0 || tombstone_count > 0 {
            Some(format!(
                "{} overlay files, {} tombstones",
                overlay_count, tombstone_count
            ))
        } else {
            None
        },
        matches,
    };

    querylog::log_query(&repo.root, &querylog::QueryLogEntry {
        timestamp: querylog::now_iso8601(),
        pattern: pattern.to_string(),
        root: repo.root.display().to_string(),
        duration_ms: elapsed.as_secs_f64() * 1000.0,
        match_count: resp.matches.len(),
        candidate_count: resp.candidate_count,
        total_files: resp.total_files,
        mode: format!("{:?}", repo.index.meta.mode),
        source: "daemon".to_string(),
    });

    Ok(resp)
}

/// Send a search request to the central daemon and return the response.
pub fn query(root: &Path, pattern: &str) -> Result<SearchResponse> {
    let sock_path = central_socket_path();
    let mut stream = UnixStream::connect(&sock_path)
        .map_err(|_| anyhow::anyhow!("Daemon not running (no socket at {})", sock_path.display()))?;

    let req = Request {
        action: "search".to_string(),
        pattern: pattern.to_string(),
        root: root.to_string_lossy().to_string(),
    };
    writeln!(stream, "{}", serde_json::to_string(&req)?)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;

    if line.contains("\"error\"") {
        let err: ErrorResponse = serde_json::from_str(&line)?;
        anyhow::bail!("{}", err.error);
    }

    let resp: SearchResponse = serde_json::from_str(&line)?;
    Ok(resp)
}

/// Query daemon status.
pub fn query_status() -> Result<StatusResponse> {
    let sock_path = central_socket_path();
    let mut stream = UnixStream::connect(&sock_path)
        .map_err(|_| anyhow::anyhow!("Daemon not running (no socket at {})", sock_path.display()))?;

    let req = Request {
        action: "status".to_string(),
        pattern: String::new(),
        root: String::new(),
    };
    writeln!(stream, "{}", serde_json::to_string(&req)?)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;

    let resp: StatusResponse = serde_json::from_str(&line)?;
    Ok(resp)
}

/// Trigger a git sync on all repos.
pub fn query_sync() -> Result<SyncResponse> {
    let sock_path = central_socket_path();
    let mut stream = UnixStream::connect(&sock_path)
        .map_err(|_| anyhow::anyhow!("Daemon not running (no socket at {})", sock_path.display()))?;

    let req = Request {
        action: "sync".to_string(),
        pattern: String::new(),
        root: String::new(),
    };
    writeln!(stream, "{}", serde_json::to_string(&req)?)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;

    let resp: SyncResponse = serde_json::from_str(&line)?;
    Ok(resp)
}
