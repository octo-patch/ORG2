//! Kimi Code CLI imported-history reader.
//!
//! Store layout (verified against the upstream MoonshotAI/kimi-code source —
//! `packages/agent-core-v2/src/app/bootstrap/bootstrap.ts::resolveKimiHome`,
//! `bootstrapService.ts::sessionDir`, `_base/utils/workdir-slug.ts`,
//! `packages/agent-core/src/session/store/session-index.ts`):
//!
//! - Root: `$KIMI_CODE_HOME` (env override), default `~/.kimi-code`.
//! - `session_index.jsonl` at the root — one JSON per line with
//!   `{sessionId, sessionDir, workDir}` plus `{sessionId, deleted: true}`
//!   tombstones. Enrichment/fallback only; discovery walks the directories.
//! - `sessions/<wd_key>/<sessionId>/` where `wd_key = "wd_<slug>_<hash>"`:
//!   slug = the working dir's basename lowercased with non-`[a-z0-9._-]`
//!   runs collapsed to `-` (max 40 chars), hash = first 12 hex chars of
//!   sha256 over the slash-normalized full path.
//!   - `state.json` — session metadata (`SessionMeta` in
//!     `session/sessionMetadata/sessionMetadata.ts`): `id`, `version` (2),
//!     `title?`, `isCustomTitle?`, `lastPrompt?`, `createdAt`/`updatedAt`
//!     (epoch **ms numbers**; legacy v1 documents may carry ISO strings —
//!     `normalizeSessionMeta` parses both), `archived`, `cwd?` (legacy name
//!     `workDir`), `forkedFrom?`, `agents{}`, `custom{}`.
//!   - `agents/main/wire.jsonl` — the main agent's persisted op journal:
//!     THE transcript (`MAIN_AGENT_ID = 'main'`; both the v1 and v2 engines
//!     write it there).
//!   - `agents/agent-<N>/wire.jsonl` — subagent journals. Skipped in v1 of
//!     this reader (main agent only).
//!   - Other files (`upcoming-goals.json`, `logs/`, `tasks/`, `cron/`,
//!     `plans/`) are ignored.
//!
//! `wire.jsonl` (wire protocol 1.x, `packages/agent-core-v2/src/wire/record.ts`):
//! line 1 is `{"type":"metadata","protocol_version":"1.5","created_at":<ms>}`;
//! every other line is `{"type":<op>, ...payload, "time":<ms>}` — object
//! payloads spread at the top level, scalar payloads nest under `"payload"`.
//! Upstream's reader (`persistence/backends/node-fs/appendLogStore.ts`) drops
//! a torn final line (crash mid-flush) and throws on mid-file corruption; this
//! importer drops the torn tail the same way and skips corrupt middle lines
//! best-effort instead of failing the session.
//!
//! Transcript records (verified in `agent/contextMemory/contextOps.ts` and
//! `loopEventFold.ts`): user prompts, injections, and hook/task notices go on
//! the wire as `context.append_message` (so `turn.prompt` is a duplicate of
//! the user prompt and is skipped here), while the agent loop **never writes a
//! folded assistant message** — it streams each turn as
//! `context.append_loop_event` records (`step.begin` / `content.part` /
//! `tool.call` / `tool.result` / `step.end`) that both engines fold back into
//! assistant/tool messages on replay. This reader folds both shapes.
//!
//! `usage.record` payloads (`agent/usage/usageOps.ts`) are per-LLM-call deltas
//! `{model, usage: {inputOther, output, inputCacheRead, inputCacheCreation}}`
//! folded additively into session totals, so summing every record reproduces
//! the CLI's own accounting; each becomes one imported round-usage row.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use core_types::activity::ActivityChunk;
use rusqlite::Connection;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::sources::imported_history::{
    self, cache as imported_cache, managed_mirror,
    metadata::{
        ImportedHistoryCacheInput, ImportedHistoryDiscoveredRecord, ImportedHistoryImpactStats,
        RoundUsage, SOURCE_KIMI,
    },
    paths as imported_paths, ImportedHistoryRecentPath, ImportedHistorySessionPage,
    ImportedHistorySessionRow, ImportedToolCall,
};

use super::{canonical_session_id, SESSION_PREFIX};

const KIMI_PROVIDER_SLUG: &str = "kimi";
/// `code_sessions.cli_agent_type` for GUI-managed Kimi runs. The managed
/// binding uses `kimi_cli` while the imported-history source id is `kimi`.
const KIMI_CLI_AGENT_TYPE: &str = "kimi_cli";
const KIMI_METADATA_PARSER_VERSION: i64 = 1;
const SESSIONS_DIR: &str = "sessions";
const AGENTS_DIR: &str = "agents";
/// `MAIN_AGENT_ID` in upstream `session/agentLifecycle/agentLifecycle.ts`.
const MAIN_AGENT_DIR: &str = "main";
const WIRE_FILENAME: &str = "wire.jsonl";
const STATE_FILENAME: &str = "state.json";
const SESSION_INDEX_FILENAME: &str = "session_index.jsonl";
/// Cap a single tool-result body so a runaway command output can't bloat the
/// cache/replay payload. The replay UI virtualizes long text anyway.
const MAX_TOOL_OUTPUT_CHARS: usize = 50_000;

pub type KimiHistorySessionRow = ImportedHistorySessionRow;
pub type KimiHistorySessionPage = ImportedHistorySessionPage;
pub type KimiRecentPath = ImportedHistoryRecentPath;

pub fn list_kimi_history_sessions_paginated(
    conn: &mut Connection,
    limit: usize,
    offset: usize,
) -> Result<KimiHistorySessionPage, String> {
    sync_kimi_history_cache(conn)?;
    imported_cache::query_imported_session_page_from_conn(conn, SOURCE_KIMI, limit, offset)
}

pub fn list_kimi_recent_paths(
    conn: &mut Connection,
    limit: usize,
) -> Result<Vec<KimiRecentPath>, String> {
    sync_kimi_history_cache(conn)?;
    imported_cache::query_imported_recent_paths_from_conn(conn, SOURCE_KIMI, limit)
}

pub fn load_kimi_history_for_session(
    conn: &Connection,
    session_id: &str,
) -> Result<Vec<ActivityChunk>, String> {
    let source_session_id = kimi_source_id_from_session_id(session_id)?;
    let path = resolve_kimi_wire_path(conn, source_session_id)?;
    let wire = read_kimi_wire_file(&path)?;
    Ok(kimi_chunks_from_records(session_id, &wire.records))
}

// ---------------------------------------------------------------------------
// Root resolution
// ---------------------------------------------------------------------------

fn kimi_home_dirs() -> Vec<PathBuf> {
    kimi_home_dirs_from(
        std::env::var("KIMI_CODE_HOME").ok().as_deref(),
        dirs::home_dir().as_deref(),
    )
}

/// Upstream `resolveKimiHome`: `$KIMI_CODE_HOME` wins, else `~/.kimi-code`.
/// Pure so tests can exercise both branches without touching process env.
fn kimi_home_dirs_from(env_override: Option<&str>, os_home: Option<&Path>) -> Vec<PathBuf> {
    if let Some(root) = env_override.map(str::trim).filter(|root| !root.is_empty()) {
        return vec![PathBuf::from(root)];
    }
    os_home
        .map(|home| vec![home.join(".kimi-code")])
        .unwrap_or_default()
}

fn kimi_source_id_from_session_id(session_id: &str) -> Result<&str, String> {
    session_id
        .strip_prefix(SESSION_PREFIX)
        .filter(|rest| !rest.is_empty())
        .ok_or_else(|| format!("Invalid Kimi history session id: {session_id}"))
}

fn kimi_wire_path_for_session_dir(session_dir: &Path) -> PathBuf {
    session_dir
        .join(AGENTS_DIR)
        .join(MAIN_AGENT_DIR)
        .join(WIRE_FILENAME)
}

fn resolve_kimi_wire_path(conn: &Connection, source_session_id: &str) -> Result<PathBuf, String> {
    if let Some(path) =
        imported_cache::get_cached_source_path_from_conn(conn, SOURCE_KIMI, source_session_id)?
    {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
    }
    for home_dir in kimi_home_dirs() {
        let sessions_root = home_dir.join(SESSIONS_DIR);
        let Ok(buckets) = fs::read_dir(&sessions_root) else {
            continue;
        };
        for bucket in buckets.flatten() {
            let candidate = kimi_wire_path_for_session_dir(&bucket.path().join(source_session_id));
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "Kimi Code history file not found for session: {source_session_id}"
    ))
}

// ---------------------------------------------------------------------------
// Discovery + cache sync
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct KimiHistoryMeta {
    source_session_id: String,
    session_id: String,
    source_path: String,
    source_record_key: String,
    source_mtime_ms: i64,
    source_size_bytes: i64,
    source_fingerprint: String,
    name: String,
    created_at_ms: i64,
    updated_at_ms: i64,
    model: Option<String>,
    repo_path: Option<String>,
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    impact: ImportedHistoryImpactStats,
    rounds: Vec<RoundUsage>,
}

fn sync_kimi_history_cache(conn: &mut Connection) -> Result<(), String> {
    sync_kimi_history_cache_at_home_dirs(conn, &kimi_home_dirs())
}

fn sync_kimi_history_cache_at_home_dirs(
    conn: &mut Connection,
    home_dirs: &[PathBuf],
) -> Result<(), String> {
    let mut discovered = discover_kimi_history_records(home_dirs)?;
    let index_workdirs = kimi_session_index_workdirs(home_dirs);
    // Managed (GUI-launched) sessions surface through their code_sessions
    // row; the imported twin goes unlistable. Folding the verdict into the
    // fingerprint re-parses a session whose managed status flips.
    let managed_ids = managed_mirror::managed_source_session_ids_from_conn(
        conn,
        KIMI_CLI_AGENT_TYPE,
        SOURCE_KIMI,
    )?;
    for record in &mut discovered {
        managed_mirror::append_managed_fingerprint(
            &mut record.source_fingerprint,
            managed_ids.contains(&record.source_session_id),
        );
    }
    let signatures = discovered
        .iter()
        .map(ImportedHistoryDiscoveredRecord::signature)
        .collect::<Vec<_>>();
    let changed =
        imported_cache::changed_records_from_conn(conn, SOURCE_KIMI, &discovered, |record| {
            record.signature()
        })?;
    let mut inputs = Vec::new();
    let mut rounds = Vec::new();
    let mut reparsed_ids = Vec::new();
    for record in changed {
        // A single unreadable/corrupt session must not hide every other
        // session; skipped records keep an unmatched signature and retry on
        // the next scan.
        let index_workdir = index_workdirs
            .get(&record.source_session_id)
            .map(String::as_str);
        match parse_kimi_session_meta(record, index_workdir) {
            Ok(Some(mut meta)) => {
                let is_managed_history_mirror = managed_ids.contains(&meta.source_session_id);
                reparsed_ids.push(meta.session_id.clone());
                rounds.append(&mut meta.rounds);
                let mut input = session_meta_to_cache_input(meta);
                input.listable = input.listable && !is_managed_history_mirror;
                inputs.push(input);
            }
            Ok(None) | Err(_) => continue,
        }
    }
    imported_cache::sync_source_cache_from_conn(
        conn,
        SOURCE_KIMI,
        imported_cache::live_ids_from_signatures(&signatures),
        inputs,
    )?;
    imported_cache::write_session_rounds_from_conn(conn, &reparsed_ids, &rounds)
}

fn discover_kimi_history_records(
    home_dirs: &[PathBuf],
) -> Result<Vec<ImportedHistoryDiscoveredRecord>, String> {
    let mut records = Vec::new();
    // The same session id can theoretically appear under two roots or two
    // workdir buckets; first hit wins to keep ids unique.
    let mut seen_session_ids = HashSet::new();
    for home_dir in home_dirs {
        let sessions_root = home_dir.join(SESSIONS_DIR);
        let Ok(buckets) = fs::read_dir(&sessions_root) else {
            continue;
        };
        for bucket in buckets.flatten() {
            let bucket_dir = bucket.path();
            if !bucket_dir.is_dir() {
                continue;
            }
            let Ok(sessions) = fs::read_dir(&bucket_dir) else {
                continue;
            };
            for session in sessions.flatten() {
                let session_dir = session.path();
                if !session_dir.is_dir() {
                    continue;
                }
                let wire_path = kimi_wire_path_for_session_dir(&session_dir);
                if !wire_path.is_file() {
                    continue;
                }
                let Some(source_session_id) =
                    session_dir.file_name().and_then(|name| name.to_str())
                else {
                    continue;
                };
                if !seen_session_ids.insert(source_session_id.to_string()) {
                    continue;
                }
                let (source_mtime_ms, source_size_bytes) =
                    imported_paths::file_metadata_signature(&wire_path, "Kimi Code")?;
                records.push(ImportedHistoryDiscoveredRecord {
                    source_session_id: source_session_id.to_string(),
                    source_record_key: source_session_id.to_string(),
                    // A title rename only touches state.json, so fold its
                    // signature in for re-parse without a wire.jsonl change.
                    source_fingerprint: state_json_fingerprint(&session_dir),
                    source_path: wire_path,
                    source_mtime_ms,
                    source_size_bytes,
                    parser_version: KIMI_METADATA_PARSER_VERSION,
                });
            }
        }
    }
    Ok(records)
}

fn state_json_fingerprint(session_dir: &Path) -> String {
    match session_dir.join(STATE_FILENAME).metadata() {
        Ok(metadata) => {
            let mtime_ns = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|since| since.as_nanos() as i64)
                .unwrap_or_default();
            format!("state:{}:{mtime_ns}", metadata.len())
        }
        Err(_) => "state:-".to_string(),
    }
}

/// `sessionId -> workDir` from every root's `session_index.jsonl`. Later
/// entries win and `{deleted: true}` tombstones remove — the same fold
/// upstream `readSessionIndex` applies. Fallback data only.
fn kimi_session_index_workdirs(home_dirs: &[PathBuf]) -> HashMap<String, String> {
    let mut workdirs = HashMap::new();
    for home_dir in home_dirs {
        let Ok(raw) = fs::read_to_string(home_dir.join(SESSION_INDEX_FILENAME)) else {
            continue;
        };
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(entry) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(session_id) = entry
                .get("sessionId")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
            else {
                continue;
            };
            if entry.get("deleted").and_then(Value::as_bool) == Some(true) {
                workdirs.remove(session_id);
                continue;
            }
            if let Some(work_dir) = entry
                .get("workDir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|dir| !dir.is_empty())
            {
                workdirs.insert(session_id.to_string(), work_dir.to_string());
            }
        }
    }
    workdirs
}

/// `state.json` — see the module docs for the verified upstream field set.
#[derive(Debug, Default, Deserialize)]
struct KimiStateJson {
    #[serde(default)]
    title: Option<String>,
    #[serde(default, rename = "lastPrompt")]
    last_prompt: Option<String>,
    /// Epoch ms number in v2 documents; legacy v1 documents carry ISO strings
    /// (upstream `toEpochMs` parses both).
    #[serde(default, rename = "createdAt")]
    created_at: Option<Value>,
    #[serde(default, rename = "updatedAt")]
    updated_at: Option<Value>,
    #[serde(default)]
    cwd: Option<String>,
    /// Legacy v1 name for `cwd`.
    #[serde(default, rename = "workDir")]
    work_dir: Option<String>,
}

fn state_time_to_ms(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|ms| ms.round() as i64))
            .filter(|ms| *ms > 0),
        Value::String(raw) => {
            imported_history::parse_iso_to_epoch_ms_opt(raw).filter(|ms| *ms > 0)
        }
        _ => None,
    }
}

fn parse_kimi_session_meta(
    record: &ImportedHistoryDiscoveredRecord,
    index_workdir: Option<&str>,
) -> Result<Option<KimiHistoryMeta>, String> {
    let wire_path = &record.source_path;
    let wire = read_kimi_wire_file(wire_path)?;
    let session_id = canonical_session_id(&record.source_session_id);

    // <session>/agents/main/wire.jsonl -> <session>
    let session_dir = wire_path
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent);
    let state: KimiStateJson = session_dir
        .map(|dir| dir.join(STATE_FILENAME))
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default();

    let scan = scan_kimi_wire_meta(&wire.records, &record.source_session_id, &session_id);
    let chunks = kimi_chunks_from_records(&session_id, &wire.records);
    let impact = imported_history::impact_from_edit_chunks(&chunks);

    let name = state
        .title
        .as_deref()
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .map(str::to_string)
        .or_else(|| {
            state
                .last_prompt
                .as_deref()
                .map(str::trim)
                .filter(|prompt| !prompt.is_empty())
                .map(str::to_string)
        })
        .or_else(|| first_user_text_from_chunks(&chunks))
        .map(|value| imported_history::truncate_name(&value, 200))
        .unwrap_or_else(|| record.source_session_id.clone());

    // `source_mtime_ms` carries nanoseconds (see `file_metadata_signature`);
    // scale to ms for the timestamp fallback.
    let mtime_fallback_ms = record.source_mtime_ms / 1_000_000;
    let created_at_ms = state_time_to_ms(state.created_at.as_ref())
        .or(wire.metadata_created_at_ms)
        .or(scan.first_record_time_ms)
        .unwrap_or(mtime_fallback_ms);
    let updated_at_ms = scan
        .last_record_time_ms
        .or_else(|| state_time_to_ms(state.updated_at.as_ref()))
        .unwrap_or(mtime_fallback_ms)
        .max(created_at_ms);

    let repo_path = scan
        .first_cwd
        .or_else(|| {
            state
                .cwd
                .as_deref()
                .or(state.work_dir.as_deref())
                .map(str::trim)
                .filter(|dir| !dir.is_empty())
                .map(str::to_string)
        })
        .or_else(|| index_workdir.map(str::to_string));

    let model = scan.last_usage_model.or(scan.last_model_alias);

    Ok(Some(KimiHistoryMeta {
        source_session_id: record.source_session_id.clone(),
        session_id,
        source_path: wire_path.to_string_lossy().to_string(),
        source_record_key: record.source_record_key.clone(),
        source_mtime_ms: record.source_mtime_ms,
        source_size_bytes: record.source_size_bytes,
        source_fingerprint: record.source_fingerprint.clone(),
        name,
        created_at_ms,
        updated_at_ms,
        model,
        repo_path,
        input_tokens: scan.input_tokens,
        output_tokens: scan.output_tokens,
        cache_read_tokens: scan.cache_read_tokens,
        cache_write_tokens: scan.cache_write_tokens,
        impact,
        rounds: scan.rounds,
    }))
}

fn session_meta_to_cache_input(meta: KimiHistoryMeta) -> ImportedHistoryCacheInput {
    ImportedHistoryCacheInput {
        source: SOURCE_KIMI,
        source_session_id: meta.source_session_id,
        session_id: meta.session_id,
        source_path: meta.source_path,
        source_record_key: meta.source_record_key,
        source_mtime_ms: meta.source_mtime_ms,
        source_size_bytes: meta.source_size_bytes,
        source_fingerprint: meta.source_fingerprint,
        parser_version: KIMI_METADATA_PARSER_VERSION,
        name: meta.name,
        created_at_ms: meta.created_at_ms,
        updated_at_ms: meta.updated_at_ms,
        model: meta.model,
        input_tokens: meta.input_tokens,
        output_tokens: meta.output_tokens,
        cache_read_tokens: meta.cache_read_tokens,
        cache_write_tokens: meta.cache_write_tokens,
        repo_path: meta.repo_path,
        branch: None,
        impact: meta.impact,
        listable: true,
        source_metadata_json: None,
        // `state.json.forkedFrom` exists but forks copy the full journal, so
        // a fork is a self-contained top-level session; no parent link in v1.
        parent_session_id: None,
    }
}

// ---------------------------------------------------------------------------
// Wire journal reading
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct KimiWireFile {
    /// `created_at` from the `{"type":"metadata"}` envelope on line 1.
    metadata_created_at_ms: Option<i64>,
    /// Every non-metadata record, in journal order.
    records: Vec<Value>,
}

/// Read a wire journal, dropping the torn final line (crash mid-flush) the
/// same way upstream's `AppendLogStore.read` does. Corrupt middle lines are
/// skipped best-effort instead of failing the whole session — an importer
/// must never panic on foreign data.
fn read_kimi_wire_file(path: &Path) -> Result<KimiWireFile, String> {
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("Failed to open Kimi Code history {}: {err}", path.display()))?;
    let mut wire = KimiWireFile::default();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(record) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if record_type(&record) == "metadata" {
            if wire.metadata_created_at_ms.is_none() {
                wire.metadata_created_at_ms = record
                    .get("created_at")
                    .and_then(json_i64)
                    .filter(|ms| *ms > 0);
            }
            continue;
        }
        if !record_type(&record).is_empty() {
            wire.records.push(record);
        }
    }
    Ok(wire)
}

fn record_type(record: &Value) -> &str {
    record.get("type").and_then(Value::as_str).unwrap_or("")
}

fn record_time_ms(record: &Value) -> Option<i64> {
    record.get("time").and_then(json_i64).filter(|ms| *ms > 0)
}

fn json_i64(value: &Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_u64().and_then(|number| i64::try_from(number).ok()))
        .or_else(|| value.as_f64().map(|number| number.round() as i64))
}

// ---------------------------------------------------------------------------
// Usage / config scan
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct KimiWireScan {
    first_record_time_ms: Option<i64>,
    last_record_time_ms: Option<i64>,
    first_cwd: Option<String>,
    last_model_alias: Option<String>,
    last_usage_model: Option<String>,
    /// Cache-inclusive (`inputOther + inputCacheRead + inputCacheCreation`),
    /// matching `ImportedHistoryCacheInput`'s contract.
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    rounds: Vec<RoundUsage>,
}

fn scan_kimi_wire_meta(
    records: &[Value],
    source_session_id: &str,
    session_id: &str,
) -> KimiWireScan {
    let mut scan = KimiWireScan::default();
    for record in records {
        if let Some(time_ms) = record_time_ms(record) {
            if scan.first_record_time_ms.is_none() {
                scan.first_record_time_ms = Some(time_ms);
            }
            scan.last_record_time_ms = Some(time_ms);
        }
        match record_type(record) {
            "usage.record" => {
                let model = record
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|model| !model.is_empty())
                    .map(str::to_string);
                let usage = record.get("usage");
                let field = |key: &str| -> i64 {
                    usage
                        .and_then(|usage| usage.get(key))
                        .and_then(json_i64)
                        .unwrap_or_default()
                };
                let input_other = field("inputOther");
                let output = field("output");
                let cache_read = field("inputCacheRead");
                let cache_write = field("inputCacheCreation");
                scan.input_tokens += input_other + cache_read + cache_write;
                scan.output_tokens += output;
                scan.cache_read_tokens += cache_read;
                scan.cache_write_tokens += cache_write;
                if model.is_some() {
                    scan.last_usage_model = model.clone();
                }
                if input_other > 0 || output > 0 || cache_read > 0 || cache_write > 0 {
                    scan.rounds.push(RoundUsage {
                        source: SOURCE_KIMI,
                        source_session_id: source_session_id.to_string(),
                        session_id: session_id.to_string(),
                        seq: scan.rounds.len() as i64,
                        model,
                        // Round rows carry FRESH input; the cache columns
                        // carry the split (see `RoundUsage` docs).
                        input_tokens: input_other,
                        output_tokens: output,
                        cache_read_tokens: cache_read,
                        cache_write_tokens: cache_write,
                        created_at_ms: record_time_ms(record).unwrap_or_default(),
                    });
                }
            }
            // `config.update` and `profile.bind` share the profile model and
            // both may carry `cwd` / `modelAlias` (profileOps.ts).
            "config.update" | "profile.bind" => {
                if scan.first_cwd.is_none() {
                    scan.first_cwd = record
                        .get("cwd")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|cwd| !cwd.is_empty())
                        .map(str::to_string);
                }
                if let Some(alias) = record
                    .get("modelAlias")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|alias| !alias.is_empty())
                {
                    scan.last_model_alias = Some(alias.to_string());
                }
            }
            _ => {}
        }
    }
    scan
}

// ---------------------------------------------------------------------------
// Transcript folding (context.append_message + context.append_loop_event)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct KimiFoldedToolCall {
    id: String,
    name: String,
    /// Parsed argument object. `append_message` carries `arguments` as a JSON
    /// string; loop `tool.call` events carry `args` as a raw value.
    args: Value,
}

#[derive(Debug, Default)]
struct KimiFoldedMessage {
    role: String,
    /// `origin.kind` — upstream `PromptOrigin` is an object; a bare string is
    /// tolerated defensively.
    origin_kind: Option<String>,
    time_ms: Option<i64>,
    /// ContentPart values (`text` / `think` / media URL parts).
    parts: Vec<Value>,
    tool_calls: Vec<KimiFoldedToolCall>,
    tool_call_id: Option<String>,
    is_error: bool,
}

/// Fold the journal back into an ordered message list, mirroring upstream
/// `foldAppendMessage` / `foldLoopEvent` (`contextMemory/loopEventFold.ts`):
/// `step.begin` opens an assistant message, `content.part` / `tool.call`
/// append to it, `tool.result` pushes a tool message, `step.end` closes it.
/// Parts and tool calls with no open assistant are dropped like upstream;
/// content-free assistants fall out naturally at chunk emission.
fn fold_wire_messages(records: &[Value]) -> Vec<KimiFoldedMessage> {
    let mut messages: Vec<KimiFoldedMessage> = Vec::new();
    let mut open_assistant: Option<usize> = None;
    for record in records {
        let time_ms = record_time_ms(record);
        match record_type(record) {
            "context.append_message" => {
                let Some(message) = record.get("message") else {
                    continue;
                };
                messages.push(folded_from_context_message(message, time_ms));
            }
            "context.append_loop_event" => {
                let Some(event) = record.get("event") else {
                    continue;
                };
                match event.get("type").and_then(Value::as_str).unwrap_or("") {
                    "step.begin" => {
                        open_assistant = Some(messages.len());
                        messages.push(KimiFoldedMessage {
                            role: "assistant".to_string(),
                            time_ms,
                            ..KimiFoldedMessage::default()
                        });
                    }
                    "step.end" => {
                        open_assistant = None;
                    }
                    "content.part" => {
                        if let (Some(index), Some(part)) = (open_assistant, event.get("part")) {
                            messages[index].parts.push(part.clone());
                        }
                    }
                    "tool.call" => {
                        if let Some(index) = open_assistant {
                            messages[index].tool_calls.push(KimiFoldedToolCall {
                                id: event
                                    .get("toolCallId")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_string(),
                                name: event
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("tool")
                                    .to_string(),
                                args: event.get("args").cloned().unwrap_or(Value::Null),
                            });
                        }
                    }
                    "tool.result" => {
                        // Upstream drops results whose call is not pending;
                        // pairing here is by id, so an orphan simply never
                        // matches a tool_call chunk.
                        messages.push(folded_from_tool_result_event(event, time_ms));
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    messages
}

fn folded_from_context_message(message: &Value, time_ms: Option<i64>) -> KimiFoldedMessage {
    let parts = match message.get("content") {
        Some(Value::Array(items)) => items.clone(),
        // kosong content is always ContentPart[]; tolerate a bare string.
        Some(Value::String(text)) => vec![json!({ "type": "text", "text": text })],
        _ => Vec::new(),
    };
    let tool_calls = message
        .get("toolCalls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .map(|call| KimiFoldedToolCall {
                    id: call
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    name: call
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool")
                        .to_string(),
                    args: match call.get("arguments") {
                        Some(Value::String(raw)) => imported_history::parse_inner_json(raw),
                        _ => json!({}),
                    },
                })
                .collect()
        })
        .unwrap_or_default();
    KimiFoldedMessage {
        role: message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        origin_kind: message
            .get("origin")
            .and_then(|origin| {
                origin
                    .get("kind")
                    .and_then(Value::as_str)
                    .or_else(|| origin.as_str())
            })
            .map(str::to_string),
        time_ms,
        parts,
        tool_calls,
        tool_call_id: message
            .get("toolCallId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_string),
        is_error: message.get("isError").and_then(Value::as_bool) == Some(true),
    }
}

fn folded_from_tool_result_event(event: &Value, time_ms: Option<i64>) -> KimiFoldedMessage {
    let result = event.get("result");
    let parts = match result.and_then(|result| result.get("output")) {
        Some(Value::String(text)) => vec![json!({ "type": "text", "text": text })],
        Some(Value::Array(items)) => items.clone(),
        _ => Vec::new(),
    };
    KimiFoldedMessage {
        role: "tool".to_string(),
        time_ms,
        parts,
        tool_call_id: event
            .get("toolCallId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_string),
        is_error: result
            .and_then(|result| result.get("isError"))
            .and_then(Value::as_bool)
            == Some(true),
        ..KimiFoldedMessage::default()
    }
}

// ---------------------------------------------------------------------------
// Chunk emission
// ---------------------------------------------------------------------------

/// User-turn `origin.kind`s kept as chat bubbles. Everything else on a user
/// row is machinery injected into the model conversation and is skipped:
/// `skill_activation` / `plugin_command` (expanded slash-command bodies),
/// `injection`, `shell_command`, `compaction_summary`, `system_trigger`,
/// `task`, `cron_job`, `cron_missed`, `hook_result`, `retry`. An absent
/// origin is a plain user prompt (oldest journals predate the field).
fn is_user_prompt_origin(origin_kind: Option<&str>) -> bool {
    matches!(origin_kind, None | Some("user"))
}

fn kimi_chunks_from_records(session_id: &str, records: &[Value]) -> Vec<ActivityChunk> {
    let messages = fold_wire_messages(records);

    // Pass 1: index every tool result by call id so a tool_call chunk can be
    // paired with its output regardless of journal distance (cline-style).
    let mut tool_outputs: HashMap<String, String> = HashMap::new();
    let mut tool_failures: HashMap<String, bool> = HashMap::new();
    for message in &messages {
        if message.role != "tool" {
            continue;
        }
        let Some(call_id) = message.tool_call_id.as_deref() else {
            continue;
        };
        tool_outputs.insert(call_id.to_string(), flatten_parts_text(&message.parts));
        tool_failures.insert(call_id.to_string(), message.is_error);
    }

    // Pass 2: emit chunks in folded order.
    let mut chunks = Vec::new();
    let mut sequence = 0usize;
    for message in &messages {
        let created_at = message
            .time_ms
            .map(imported_history::epoch_ms_to_iso)
            .unwrap_or_default();
        match message.role.as_str() {
            "user" => {
                if !is_user_prompt_origin(message.origin_kind.as_deref()) {
                    continue;
                }
                for part in &message.parts {
                    // Media URL parts (image/audio/video) are skipped; the
                    // replay UI has no inline media surface for imports yet.
                    let Some(text) = text_part_text(part) else {
                        continue;
                    };
                    if text.is_empty() {
                        continue;
                    }
                    chunks.push(imported_history::user_message_chunk(
                        session_id,
                        KIMI_PROVIDER_SLUG,
                        sequence,
                        &created_at,
                        text,
                    ));
                    sequence += 1;
                }
            }
            "assistant" => {
                for part in &message.parts {
                    match part.get("type").and_then(Value::as_str).unwrap_or("") {
                        "text" => {
                            let text = part
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .trim();
                            if text.is_empty() {
                                continue;
                            }
                            chunks.push(imported_history::assistant_message_chunk(
                                session_id,
                                KIMI_PROVIDER_SLUG,
                                sequence,
                                &created_at,
                                text,
                            ));
                            sequence += 1;
                        }
                        // ThinkPart's field is `think` (kosong/contract
                        // message.ts); `text` is tolerated defensively.
                        "think" => {
                            let thought = part
                                .get("think")
                                .or_else(|| part.get("text"))
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .trim();
                            if thought.is_empty() {
                                continue;
                            }
                            chunks.push(imported_history::thinking_chunk(
                                session_id,
                                KIMI_PROVIDER_SLUG,
                                sequence,
                                &created_at,
                                thought,
                            ));
                            sequence += 1;
                        }
                        _ => {}
                    }
                }
                for tool_call in &message.tool_calls {
                    let (canonical_name, args) =
                        normalize_kimi_tool_call(&tool_call.name, &tool_call.args);
                    let call = ImportedToolCall {
                        call_id: tool_call.id.clone(),
                        raw_name: tool_call.name.clone(),
                        canonical_name,
                        args,
                        created_at: created_at.clone(),
                    };
                    let output = tool_outputs
                        .get(&tool_call.id)
                        .cloned()
                        .unwrap_or_default();
                    let mut chunk = imported_history::tool_call_chunk(
                        session_id,
                        KIMI_PROVIDER_SLUG,
                        sequence,
                        &call,
                        &output,
                    );
                    if tool_failures.get(&tool_call.id).copied().unwrap_or_default() {
                        if let Some(result) = chunk.result.as_object_mut() {
                            result.insert("success".to_string(), Value::Bool(false));
                            result
                                .insert("status".to_string(), Value::String("failed".to_string()));
                        }
                    }
                    chunks.push(chunk);
                    sequence += 1;
                }
            }
            // Tool results were consumed in pass 1; system rows are prompt
            // scaffolding, not conversation.
            _ => {}
        }
    }
    chunks
}

/// Map Kimi's builtin tool names (identical in v1 and v2 — `Bash`, `Read`,
/// `Write`, `Grep`, `Glob` under `agent/tools/os`, `Edit` under
/// `agent/tools/edit`) onto the canonical functions the replay UI renders as
/// typed cards. Unknown tools (Task/Agent/AgentSwarm/WebSearch/FetchURL/…)
/// pass through under their raw name so nothing is dropped.
fn normalize_kimi_tool_call(raw_name: &str, args: &Value) -> (String, Value) {
    match raw_name {
        "Bash" => {
            let command = args.get("command").cloned().unwrap_or(Value::Null);
            (
                imported_history::FUNCTION_RUN_COMMAND_LINE.to_string(),
                json!({ "command": command.clone(), "cmd": command }),
            )
        }
        "Read" => (
            imported_history::FUNCTION_READ_FILE.to_string(),
            json!({ "file_path": args.get("path").cloned().unwrap_or(Value::Null) }),
        ),
        // `Edit` is exact string replacement {path, old_string, new_string};
        // `Write` creates/overwrites (or appends) whole files {path, content}
        // and maps to an empty old_string so the diff UI shows an addition.
        "Edit" => (
            imported_history::FUNCTION_EDIT_FILE.to_string(),
            json!({
                "file_path": args.get("path").cloned().unwrap_or(Value::Null),
                "old_string": args
                    .get("old_string")
                    .cloned()
                    .filter(|value| !value.is_null())
                    .unwrap_or_else(|| json!("")),
                "new_string": args
                    .get("new_string")
                    .cloned()
                    .filter(|value| !value.is_null())
                    .unwrap_or_else(|| json!("")),
            }),
        ),
        "Write" => (
            imported_history::FUNCTION_EDIT_FILE.to_string(),
            json!({
                "file_path": args.get("path").cloned().unwrap_or(Value::Null),
                "old_string": "",
                "new_string": args
                    .get("content")
                    .cloned()
                    .filter(|value| !value.is_null())
                    .unwrap_or_else(|| json!("")),
            }),
        ),
        "Grep" => (
            imported_history::FUNCTION_CODE_SEARCH.to_string(),
            json!({ "query": args.get("pattern").cloned().unwrap_or(Value::Null) }),
        ),
        "Glob" => (
            imported_history::FUNCTION_GLOB_FILE_SEARCH.to_string(),
            args.clone(),
        ),
        _ => (raw_name.to_string(), args.clone()),
    }
}

fn text_part_text(part: &Value) -> Option<&str> {
    if part.get("type").and_then(Value::as_str) != Some("text") {
        return None;
    }
    part.get("text").and_then(Value::as_str).map(str::trim)
}

/// Flatten a tool result's ContentPart list into readable text, capped so a
/// runaway command output can't bloat the payload.
fn flatten_parts_text(parts: &[Value]) -> String {
    let mut out = String::new();
    for part in parts {
        let Some(text) = text_part_text(part) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(text);
    }
    if out.chars().count() > MAX_TOOL_OUTPUT_CHARS {
        let truncated: String = out.chars().take(MAX_TOOL_OUTPUT_CHARS).collect();
        format!("{truncated}\n… (truncated)")
    } else {
        out
    }
}

fn first_user_text_from_chunks(chunks: &[ActivityChunk]) -> Option<String> {
    chunks
        .iter()
        .find(|chunk| chunk.function == imported_history::FUNCTION_USER_MESSAGE)
        .and_then(|chunk| {
            chunk
                .result
                .get("message")
                .and_then(|message| message.get("content"))
                .and_then(Value::as_str)
        })
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
#[path = "history_tests.rs"]
mod tests;
