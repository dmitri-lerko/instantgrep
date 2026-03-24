# instantgrep

**This is a prototype.** Built in an afternoon, ships with sharp edges.

## Backstory

The great engineering minds at Cursor put together an [excellent write-up](https://cursor.com/blog/fast-regex-search) about optimising code search — building an inverted index that maps character sequences to files, so you only scan files that *could* match instead of reading every byte. Their approach achieves huge improvements over ripgrep by trading a one-time index build for dramatically faster queries.

I fed their write-up to Claude Code and had a working CLI in 30 minutes, written in Rust. 15 minutes later I had it running as a daemon and staying up-to-date with all locally checked out repos. I've added telemetry logging and pointed my `CLAUDE.md` to use `instantgrep` instead of `ripgrep` first. I will now observe how fast it is and whether I'd like to evolve it further.

## How it works

```
Query: "handleRequest"
  |
  1. Parse regex AST, extract required literal fragments
  |    -> ["handleRequest"]
  |
  2. Decompose literals into index tokens (trigrams or sparse n-grams)
  |    -> [han, and, ndl, dle, leR, eRe, Req, equ, que, ues, est]
  |
  3. Binary search each token in mmap'd lookup table -> posting lists
  |    -> han: [4, 12, 88, 201, ...], and: [1, 4, 12, 15, ...], ...
  |
  4. Galloping intersection of posting lists -> candidate file set
  |    -> [4, 12] (2 files out of 13,349)
  |
  5. mmap candidate files, run full regex in parallel (rayon)
       -> results
```

For a rare identifier in a 13k-file repo, this reduces 13,349 files down to 16 candidates — a 99.9% reduction.

## Performance

| Pattern | Repo | Matches | ripgrep | instantgrep | Speedup |
|---|---|---|---|---|---|
| `SinkConfig` | vector (5.5GB, 13k files) | 623 | 83ms | **3.4ms** | **24x** |
| `transform_one` | vector | 70 | 75ms | **0.6ms** | **125x** |
| `AirbyteMessage` | airbyte (1.5GB, 16k files) | 3,633 | 159ms | **21ms** | **8x** |
| `sourceDefinitionId` | airbyte | 500 | 125ms | **2.8ms** | **45x** |
| `ApplicationSet` | argo-cd (149MB, 3k files) | 3,617 | 83ms | **8.6ms** | **10x** |
| `fn\s+\w*Sync\w*\(` | argo-cd (regex) | 171 | 82ms | **5.3ms** | **15x** |

## Usage: CLI

```bash
# Build
cargo build --release

# Search (auto-builds index if missing)
instantgrep search "pattern" /path/to/repo

# Regex search
instantgrep search "fn\s+\w*test\w*\(" /path/to/repo

# Build/rebuild index explicitly
instantgrep index /path/to/repo

# Show index stats
instantgrep stats /path/to/repo
```

## Usage: Daemon

The daemon is a single long-lived process that manages multiple repos — indexes stay hot in memory, file watchers track changes in real-time, and periodic git sync keeps you current with remote.

```bash
# Start the daemon with repos you work on
instantgrep daemon ~/dev/repo1 ~/dev/repo2 ~/repos/*

# Search via daemon (sub-millisecond for rare patterns)
instantgrep search -d "pattern" /path/to/repo

# Any repo you search gets auto-loaded (index built if needed)
instantgrep search -d "someFunction" ~/dev/new-repo  # just works

# Check what's loaded
instantgrep status

# Trigger git fetch + fast-forward pull across all repos
instantgrep sync
```

The daemon:
- Listens on `~/.instantgrep/daemon.sock`
- Watches all loaded repos via FSEvents (macOS) / inotify (Linux)
- Maintains an in-memory overlay for changed files (searchable within ~1s of save)
- Runs git sync every 10 minutes (8 concurrent fetches)
- Compacts overlay back into base index every 5 minutes when >500 files change
- Skips repos >50k files during eager load (use `instantgrep index` manually for those)

## What's next

- ~30 minutes to pull from a GitHub organisation and keep local index reasonably up-to-date
- ~1-2 hours to deploy instantgrep to Cloud Run and point GitHub webhooks to keep index up-to-date in near-realtime
- ~6 months to forget I've built this

## References

- [Cursor: Fast Regex Search](https://cursor.com/blog/fast-regex-search) — the inspiration
- [Google Code Search (Russ Cox)](https://swtch.com/~rsc/regexp/regexp4.html) — trigram index for regex
- [GitHub: Project Blackbird](https://github.blog/engineering/architecture-optimization/how-we-built-github-code-search/) — phrase-aware trigrams
- [Zoekt](https://github.com/sourcegraph/zoekt) — Sourcegraph's trigram search engine
