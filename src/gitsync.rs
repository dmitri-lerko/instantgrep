/// Git sync: periodically fetch and fast-forward pull repos to stay current
/// with remote changes (e.g., your organisation's GitHub repos).
///
/// Safety rules:
///   - Only fast-forward merges (no conflict risk)
///   - Skip repos with uncommitted changes (dirty working tree)
///   - Skip repos not on a branch (detached HEAD)
///   - Log all actions for visibility

use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

#[derive(Debug)]
pub enum SyncResult {
    Updated { from: String, to: String },
    AlreadyUpToDate,
    Skipped(String),
    NotAGitRepo,
    Error(String),
}

/// Check if a directory is a git repository.
fn is_git_repo(root: &Path) -> bool {
    root.join(".git").exists()
}

/// Check if the working tree has uncommitted changes.
/// Ignores untracked .instantgrep/ directories.
fn has_dirty_working_tree(root: &Path) -> bool {
    Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(root)
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .any(|line| !line.ends_with(".instantgrep/"))
        })
        .unwrap_or(true)
}

/// Get the current branch name.
fn current_branch(root: &Path) -> Option<String> {
    Command::new("git")
        .args(["symbolic-ref", "--short", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// Get the current HEAD commit (short hash).
fn head_short(root: &Path) -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Get the tracking remote for the current branch.
fn tracking_remote(root: &Path, branch: &str) -> Option<String> {
    Command::new("git")
        .args(["config", &format!("branch.{}.remote", branch)])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// Fetch from a specific remote.
fn git_fetch(root: &Path, remote: &str) -> Result<(), String> {
    let output = Command::new("git")
        .args(["fetch", remote, "--quiet"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("Failed to run git fetch: {}", e))?;

    if output.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).trim().to_string())
    }
}

/// Check how many commits the local branch is behind the remote.
fn commits_behind(root: &Path, branch: &str, remote: &str) -> usize {
    let range = format!("HEAD..{}/{}", remote, branch);
    Command::new("git")
        .args(["rev-list", "--count", &range])
        .current_dir(root)
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                String::from_utf8_lossy(&o.stdout).trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0)
}

/// Fast-forward pull the current branch.
fn git_ff_pull(root: &Path) -> Result<(), String> {
    let output = Command::new("git")
        .args(["pull", "--ff-only", "--quiet"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("Failed to run git pull: {}", e))?;

    if output.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).trim().to_string())
    }
}

/// Sync multiple repos in parallel (8 concurrent fetches).
pub fn sync_repos_parallel(roots: &[PathBuf]) -> Vec<(PathBuf, SyncResult)> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();

    let results = Mutex::new(Vec::new());
    pool.install(|| {
        roots.par_iter().for_each(|root| {
            let result = sync_repo(root);
            results.lock().unwrap().push((root.clone(), result));
        });
    });

    results.into_inner().unwrap()
}

/// Sync a single repo: fetch, check if behind, fast-forward pull.
pub fn sync_repo(root: &Path) -> SyncResult {
    if !is_git_repo(root) {
        return SyncResult::NotAGitRepo;
    }

    let branch = match current_branch(root) {
        Some(b) => b,
        None => return SyncResult::Skipped("detached HEAD".to_string()),
    };

    let remote = match tracking_remote(root, &branch) {
        Some(r) => r,
        None => return SyncResult::Skipped(format!("no tracking remote for {}", branch)),
    };

    if has_dirty_working_tree(root) {
        return SyncResult::Skipped("dirty working tree".to_string());
    }

    // Fetch
    if let Err(e) = git_fetch(root, &remote) {
        return SyncResult::Error(format!("fetch failed: {}", e));
    }

    // Check if behind
    let behind = commits_behind(root, &branch, &remote);
    if behind == 0 {
        return SyncResult::AlreadyUpToDate;
    }

    // Fast-forward pull
    let before = head_short(root);
    match git_ff_pull(root) {
        Ok(()) => {
            let after = head_short(root);
            SyncResult::Updated { from: before, to: after }
        }
        Err(e) => SyncResult::Error(format!("ff-pull failed ({}..{}/{}): {}", branch, remote, branch, e)),
    }
}
