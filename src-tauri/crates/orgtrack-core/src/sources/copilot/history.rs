//! GitHub Copilot CLI imported-history reader.
//!
//! Copilot CLI (1.x, verified against 1.0.69–1.0.75 stores) writes one
//! directory per session under `~/.copilot/session-state/<uuid>/`:
//!   - `events.jsonl`    — the full event stream, one JSON object per line:
//!     `{"type", "data", "id", "timestamp", "parentId"}`. Replay uses
//!     `user.message`, `assistant.message` (text + `toolRequests`), and the
//!     `tool.execution_start` / `tool.execution_complete` pair; lifecycle and
//!     hook events (`session.*`, `hook.*`, `assistant.turn_*`,
//!     `system.message`) are skipped, and unknown types are ignored so newer
//!     CLIs cannot break the parser.
//!   - `workspace.yaml`  — flat metadata sidecar (`id`, `cwd`, `name`,
//!     `created_at`, `updated_at`, …), hand-parsed here to avoid a YAML
//!     dependency.
//!
//! A sibling `~/.copilot/session-store.db` (SQLite, WAL, possibly held open
//! by a live CLI) enriches rows with `sessions.branch`/`repository` and
//! per-request token usage from `assistant_usage_events`. The db is strictly
//! best-effort: locked/missing/partial stores degrade to zero tokens and no
//! branch rather than failing the scan.
//!
//! Token semantics, verified empirically against the real store (session
//! `e40a5c3d…`, CLI printout "↑ 26.0k (3.8k cached) ↓ 449 (320 reasoning)"):
//!   - `assistant_usage_events.input_tokens` is already CACHE-INCLUSIVE:
//!     `token_details_json` showed fresh input 10601 + cache_read 2176 =
//!     column value 12777 (and 11579 + 1664 = 13243 on the second request;
//!     12777 + 13243 = 26020 = the printed "↑ 26.0k"). So the column is used
//!     as-is for [`ImportedHistoryCacheInput::input_tokens`] (which must be
//!     cache-inclusive) with `cache_read/write_tokens` reported separately.
//!   - `output_tokens` already INCLUDES `reasoning_tokens`: rows summed to
//!     449 output / 320 reasoning, matching the printed "↓ 449 (320
//!     reasoning)", so reasoning is NOT added on top.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use core_types::activity::ActivityChunk;
use rusqlite::{Connection, OpenFlags};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::sources::imported_history::{
    self, cache as imported_cache, managed_mirror,
    metadata::{
        ImportedHistoryCacheInput, ImportedHistoryDiscoveredRecord, ImportedHistoryImpactStats,
        ImportedHistoryRecordSignature, RoundUsage, SOURCE_COPILOT,
    },
    paths as imported_paths, ImportedHistoryRecentPath, ImportedHistorySessionPage,
    ImportedHistorySessionRow, ImportedToolCall,
};

use super::SESSION_PREFIX as COPILOT_SESSION_PREFIX;

const COPILOT_PROVIDER_SLUG: &str = "copilot";
/// `code_sessions.cli_agent_type` for managed (GUI-launched) Copilot runs.
const COPILOT_AGENT_TYPE: &str = "copilot";
const COPILOT_METADATA_PARSER_VERSION: i64 = 1;
const EVENTS_FILENAME: &str = "events.jsonl";
const WORKSPACE_FILENAME: &str = "workspace.yaml";
/// Cap a single tool-result body so a runaway command output can't bloat the
/// cache/replay payload (same cap as the Cline reader).
const MAX_TOOL_OUTPUT_CHARS: usize = 50_000;

pub type CopilotHistorySessionRow = ImportedHistorySessionRow;
pub type CopilotHistorySessionPage = ImportedHistorySessionPage;
pub type CopilotRecentPath = ImportedHistoryRecentPath;

/// One `events.jsonl` line. `data` stays an untyped [`Value`] so unknown
/// event types (and new fields on known ones) parse without erroring.
#[derive(Debug, Default, Deserialize)]
struct CopilotEventLine {
    #[serde(default)]
    r#type: String,
    #[serde(default)]
    data: Value,
    #[serde(default)]
    timestamp: String,
}

/// Fields read from the flat `workspace.yaml` sidecar.
#[derive(Debug, Default)]
struct CopilotWorkspaceMeta {
    cwd: Option<String>,
    name: Option<String>,
    created_at: Option<String>,
    updated_at: Option<String>,
}

/// One `assistant_usage_events` row (already in db order).
#[derive(Debug, Clone, Default)]
struct CopilotUsageRow {
    model: Option<String>,
    /// CACHE-INCLUSIVE input (fresh + cache_read + cache_write); see the
    /// module docs for the empirical verification.
    input_tokens: i64,
    /// Reasoning-INCLUSIVE output; reasoning is a reported subset, not an
    /// addend.
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    created_at_ms: i64,
}

/// Best-effort per-session enrichment from `session-store.db`.
#[derive(Debug, Clone, Default)]
struct CopilotDbEnrichment {
    repository: Option<String>,
    branch: Option<String>,
    usage: Vec<CopilotUsageRow>,
}

impl CopilotDbEnrichment {
    /// Minimal usage/branch signature folded into the discovery fingerprint,
    /// so out-of-band db writes (usage rows land after `events.jsonl` stops
    /// changing at shutdown, or the db was locked on the previous scan)
    /// trigger a re-parse on the next scan.
    fn fingerprint(&self) -> String {
        let input: i64 = self.usage.iter().map(|row| row.input_tokens).sum();
        let output: i64 = self.usage.iter().map(|row| row.output_tokens).sum();
        format!(
            "db:{}|{}|usage:{}:{input}:{output}",
            self.repository.as_deref().unwrap_or_default(),
            self.branch.as_deref().unwrap_or_default(),
            self.usage.len(),
        )
    }
}

#[derive(Debug, Clone)]
struct CopilotDiscoveredRecord {
    record: ImportedHistoryDiscoveredRecord,
    enrichment: CopilotDbEnrichment,
}

impl CopilotDiscoveredRecord {
    fn signature(&self) -> ImportedHistoryRecordSignature {
        self.record.signature()
    }
}

#[derive(Debug, Clone)]
struct CopilotHistoryMeta {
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
    branch: Option<String>,
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    rounds: Vec<RoundUsage>,
    impact: ImportedHistoryImpactStats,
}

pub fn list_copilot_history_sessions_paginated(
    conn: &mut Connection,
    limit: usize,
    offset: usize,
) -> Result<CopilotHistorySessionPage, String> {
    sync_copilot_history_cache(conn)?;
    imported_cache::query_imported_session_page_from_conn(conn, SOURCE_COPILOT, limit, offset)
}

pub fn list_copilot_recent_paths(
    conn: &mut Connection,
    limit: usize,
) -> Result<Vec<CopilotRecentPath>, String> {
    sync_copilot_history_cache(conn)?;
    imported_cache::query_imported_recent_paths_from_conn(conn, SOURCE_COPILOT, limit)
}

pub fn load_copilot_history_for_session(
    conn: &Connection,
    session_id: &str,
) -> Result<Vec<ActivityChunk>, String> {
    let source_session_id = copilot_source_id_from_session_id(session_id)?;
    let path = resolve_copilot_events_path(conn, source_session_id)?;
    load_copilot_history_from_path(session_id, &path)
}

// ---------------------------------------------------------------------------
// Discovery + cache sync
// ---------------------------------------------------------------------------

fn sync_copilot_history_cache(conn: &mut Connection) -> Result<(), String> {
    let roots = copilot_session_state_dirs()?;
    sync_copilot_history_cache_in_roots(conn, &roots, copilot_session_store_db_path().as_deref())
}

/// Root/db-injectable sync core, so tests can point discovery at a fixture
/// directory and a synthetic `session-store.db`.
fn sync_copilot_history_cache_in_roots(
    conn: &mut Connection,
    roots: &[PathBuf],
    store_db_path: Option<&Path>,
) -> Result<(), String> {
    let enrichment = read_copilot_store_enrichment(store_db_path);
    let mut discovered = discover_copilot_history_records(roots, &enrichment)?;
    // Managed (GUI-launched) sessions surface through their code_sessions
    // row; the imported twin goes unlistable. Folding the verdict into the
    // fingerprint re-parses a session whose managed status flips.
    let managed_ids = managed_mirror::managed_source_session_ids_from_conn(
        conn,
        COPILOT_AGENT_TYPE,
        SOURCE_COPILOT,
    )?;
    for record in &mut discovered {
        managed_mirror::append_managed_fingerprint(
            &mut record.record.source_fingerprint,
            managed_ids.contains(&record.record.source_session_id),
        );
    }
    let signatures = discovered
        .iter()
        .map(CopilotDiscoveredRecord::signature)
        .collect::<Vec<_>>();
    let changed =
        imported_cache::changed_records_from_conn(conn, SOURCE_COPILOT, &discovered, |record| {
            record.signature()
        })?;
    let mut inputs = Vec::new();
    let mut rounds = Vec::new();
    let mut reparsed_ids = Vec::new();
    for record in changed {
        let Some(mut meta) = parse_copilot_session_meta(record)? else {
            continue;
        };
        let is_managed_history_mirror = managed_ids.contains(&meta.source_session_id);
        reparsed_ids.push(meta.session_id.clone());
        rounds.append(&mut meta.rounds);
        let mut input = session_meta_to_cache_input(meta);
        input.listable = input.listable && !is_managed_history_mirror;
        inputs.push(input);
    }
    imported_cache::sync_source_cache_from_conn(
        conn,
        SOURCE_COPILOT,
        imported_cache::live_ids_from_signatures(&signatures),
        inputs,
    )?;
    imported_cache::write_session_rounds_from_conn(conn, &reparsed_ids, &rounds)
}

fn discover_copilot_history_records(
    roots: &[PathBuf],
    enrichment: &HashMap<String, CopilotDbEnrichment>,
) -> Result<Vec<CopilotDiscoveredRecord>, String> {
    let mut records = Vec::new();
    let mut seen_session_ids = HashSet::new();
    for root in roots {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let Some(id) = dir.file_name().and_then(|value| value.to_str()) else {
                continue;
            };
            // Only plain session-id dirs count. The CLI also writes junk
            // siblings ("optimistic-chat-<uuid>", "pending-session:draft:…")
            // and metadata-only dirs for aborted/`--help` invocations, which
            // have no `events.jsonl`.
            if !is_plain_session_dir_name(id) {
                continue;
            }
            let events_path = dir.join(EVENTS_FILENAME);
            if !events_path.is_file() || !seen_session_ids.insert(id.to_string()) {
                continue;
            }
            let (source_mtime_ms, source_size_bytes) =
                imported_paths::file_metadata_signature(&events_path, "Copilot")?;
            let session_enrichment = enrichment.get(id).cloned().unwrap_or_default();
            records.push(CopilotDiscoveredRecord {
                record: ImportedHistoryDiscoveredRecord {
                    source_session_id: id.to_string(),
                    source_record_key: id.to_string(),
                    source_fingerprint: session_enrichment.fingerprint(),
                    source_path: events_path,
                    source_mtime_ms,
                    source_size_bytes,
                    parser_version: COPILOT_METADATA_PARSER_VERSION,
                },
                enrichment: session_enrichment,
            });
        }
    }
    Ok(records)
}

/// Copilot session ids are plain lowercase-hex uuids (`8-4-4-4-12`); the
/// junk dirs ("optimistic-chat-<uuid>", "pending-session:draft:<uuid>") never
/// match this shape.
fn is_plain_session_dir_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(index, byte)| match index {
            8 | 13 | 18 | 23 => *byte == b'-',
            _ => byte.is_ascii_hexdigit(),
        })
}

fn parse_copilot_session_meta(
    discovered: &CopilotDiscoveredRecord,
) -> Result<Option<CopilotHistoryMeta>, String> {
    let record = &discovered.record;
    let enrichment = &discovered.enrichment;
    let events_path = &record.source_path;
    let workspace = events_path
        .parent()
        .map(|dir| dir.join(WORKSPACE_FILENAME))
        .and_then(|path| fs::read_to_string(path).ok())
        .map(|raw| parse_workspace_yaml(&raw))
        .unwrap_or_default();
    let events = read_copilot_events(events_path).unwrap_or_default();
    let scan = scan_copilot_events(&events);

    let created_at_ms = workspace
        .created_at
        .as_deref()
        .and_then(imported_history::parse_iso_to_epoch_ms_opt)
        .or(scan.start_time_ms)
        .or(scan.first_event_ms)
        // `source_mtime_ms` carries NANOSECONDS (see `file_metadata_signature`);
        // scale down for this ms-granularity fallback.
        .unwrap_or(record.source_mtime_ms / 1_000_000);
    let updated_at_ms = scan
        .last_event_ms
        .or_else(|| {
            workspace
                .updated_at
                .as_deref()
                .and_then(imported_history::parse_iso_to_epoch_ms_opt)
        })
        .unwrap_or(created_at_ms)
        .max(created_at_ms);

    let name = workspace
        .name
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or(scan.first_user_text)
        .map(|value| imported_history::truncate_name(&value, 200))
        .unwrap_or_else(|| record.source_record_key.clone());

    let repo_path = workspace
        .cwd
        .clone()
        .or(scan.session_start_cwd)
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    let model = scan
        .last_assistant_model
        .or(scan.last_model_change)
        .or_else(|| {
            enrichment
                .usage
                .iter()
                .rev()
                .find_map(|row| row.model.clone())
        });

    // Cache-row totals: db `input_tokens` is already cache-inclusive and
    // `output_tokens` already includes reasoning (module docs), so both sum
    // directly into the cache-input convention.
    let input_tokens: i64 = enrichment.usage.iter().map(|row| row.input_tokens).sum();
    let output_tokens: i64 = enrichment.usage.iter().map(|row| row.output_tokens).sum();
    let cache_read_tokens: i64 = enrichment
        .usage
        .iter()
        .map(|row| row.cache_read_tokens)
        .sum();
    let cache_write_tokens: i64 = enrichment
        .usage
        .iter()
        .map(|row| row.cache_write_tokens)
        .sum();

    let session_id = super::canonical_session_id(&record.source_session_id);
    // Per-round rows use FRESH input (cache excluded) per the
    // `imported_history_round_usage` convention, so the cache-inclusive db
    // column is unfolded again here.
    let rounds = enrichment
        .usage
        .iter()
        .enumerate()
        .filter(|(_, row)| {
            row.input_tokens > 0
                || row.output_tokens > 0
                || row.cache_read_tokens > 0
                || row.cache_write_tokens > 0
        })
        .map(|(seq, row)| RoundUsage {
            source: SOURCE_COPILOT,
            source_session_id: record.source_session_id.clone(),
            session_id: session_id.clone(),
            seq: seq as i64,
            model: row.model.clone().or_else(|| model.clone()),
            input_tokens: (row.input_tokens - row.cache_read_tokens - row.cache_write_tokens)
                .max(0),
            output_tokens: row.output_tokens,
            cache_read_tokens: row.cache_read_tokens,
            cache_write_tokens: row.cache_write_tokens,
            created_at_ms: row.created_at_ms,
        })
        .collect();

    let impact = imported_history::impact_from_edit_chunks(&events_to_chunks(&session_id, &events));

    Ok(Some(CopilotHistoryMeta {
        source_session_id: record.source_session_id.clone(),
        session_id,
        source_path: events_path.to_string_lossy().to_string(),
        source_record_key: record.source_record_key.clone(),
        source_mtime_ms: record.source_mtime_ms,
        source_size_bytes: record.source_size_bytes,
        source_fingerprint: record.source_fingerprint.clone(),
        name,
        created_at_ms,
        updated_at_ms,
        model,
        repo_path,
        branch: enrichment.branch.clone(),
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        rounds,
        impact,
    }))
}

fn session_meta_to_cache_input(meta: CopilotHistoryMeta) -> ImportedHistoryCacheInput {
    ImportedHistoryCacheInput {
        source: SOURCE_COPILOT,
        source_session_id: meta.source_session_id,
        session_id: meta.session_id,
        source_path: meta.source_path,
        source_record_key: meta.source_record_key,
        source_mtime_ms: meta.source_mtime_ms,
        source_size_bytes: meta.source_size_bytes,
        source_fingerprint: meta.source_fingerprint,
        parser_version: COPILOT_METADATA_PARSER_VERSION,
        name: meta.name,
        created_at_ms: meta.created_at_ms,
        updated_at_ms: meta.updated_at_ms,
        model: meta.model,
        input_tokens: meta.input_tokens,
        output_tokens: meta.output_tokens,
        cache_read_tokens: meta.cache_read_tokens,
        cache_write_tokens: meta.cache_write_tokens,
        repo_path: meta.repo_path,
        branch: meta.branch,
        impact: meta.impact,
        listable: true,
        source_metadata_json: None,
        parent_session_id: None,
    }
}

// ---------------------------------------------------------------------------
// session-store.db enrichment (best-effort)
// ---------------------------------------------------------------------------

/// Read branch/repository and per-request usage for every session. Degrades
/// to an empty map (no branch, zero tokens) on ANY failure — missing file,
/// locked db, missing table — because the live CLI may hold the store open.
fn read_copilot_store_enrichment(db_path: Option<&Path>) -> HashMap<String, CopilotDbEnrichment> {
    let mut enrichment = HashMap::new();
    let Some(db_path) = db_path else {
        return enrichment;
    };
    if !db_path.is_file() {
        return enrichment;
    }
    let Ok(conn) = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    ) else {
        return enrichment;
    };
    // Short busy timeout: tolerate a briefly-writing live CLI without ever
    // stalling a scan on a held lock.
    let _ = conn.busy_timeout(Duration::from_millis(250));
    // Each read is independently best-effort so a missing usage table still
    // yields branch enrichment (and vice versa).
    let _ = read_copilot_session_rows(&conn, &mut enrichment);
    let _ = read_copilot_usage_rows(&conn, &mut enrichment);
    enrichment
}

fn read_copilot_session_rows(
    conn: &Connection,
    enrichment: &mut HashMap<String, CopilotDbEnrichment>,
) -> Result<(), rusqlite::Error> {
    let mut stmt = conn.prepare("SELECT id, repository, branch FROM sessions")?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, Option<String>>(0)?.unwrap_or_default(),
            row.get::<_, Option<String>>(1)?,
            row.get::<_, Option<String>>(2)?,
        ))
    })?;
    for row in rows {
        let (id, repository, branch) = row?;
        if id.trim().is_empty() {
            continue;
        }
        let entry = enrichment.entry(id).or_default();
        entry.repository = repository
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        entry.branch = branch
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
    }
    Ok(())
}

fn read_copilot_usage_rows(
    conn: &Connection,
    enrichment: &mut HashMap<String, CopilotDbEnrichment>,
) -> Result<(), rusqlite::Error> {
    // Rowid order is the round ordinal (`seq`); `created_at` rides along as
    // the round timestamp.
    let mut stmt = conn.prepare(
        "SELECT session_id, model, input_tokens, output_tokens, \
                cache_read_tokens, cache_write_tokens, created_at \
         FROM assistant_usage_events ORDER BY id",
    )?;
    let rows = stmt.query_map([], |row| {
        let session_id = row.get::<_, Option<String>>(0)?.unwrap_or_default();
        let created_at = row.get::<_, Option<String>>(6)?.unwrap_or_default();
        Ok((
            session_id,
            CopilotUsageRow {
                model: row
                    .get::<_, Option<String>>(1)?
                    .map(|value| value.trim().to_string())
                    .filter(|value| !value.is_empty()),
                input_tokens: row.get::<_, Option<i64>>(2)?.unwrap_or_default(),
                output_tokens: row.get::<_, Option<i64>>(3)?.unwrap_or_default(),
                cache_read_tokens: row.get::<_, Option<i64>>(4)?.unwrap_or_default(),
                cache_write_tokens: row.get::<_, Option<i64>>(5)?.unwrap_or_default(),
                created_at_ms: imported_history::parse_iso_to_epoch_ms_opt(created_at.trim())
                    .unwrap_or_default(),
            },
        ))
    })?;
    for row in rows {
        let (session_id, usage) = row?;
        if session_id.trim().is_empty() {
            continue;
        }
        enrichment.entry(session_id).or_default().usage.push(usage);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// events.jsonl → ActivityChunk conversion
// ---------------------------------------------------------------------------

fn load_copilot_history_from_path(
    session_id: &str,
    path: &Path,
) -> Result<Vec<ActivityChunk>, String> {
    let events = read_copilot_events(path)?;
    Ok(events_to_chunks(session_id, &events))
}

/// Parse `events.jsonl`, skipping blank/malformed lines (a live CLI can leave
/// a truncated tail) so one bad line never hides the rest of the session.
fn read_copilot_events(path: &Path) -> Result<Vec<CopilotEventLine>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("Failed to open Copilot history {}: {err}", path.display()))?;
    Ok(raw
        .lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str::<CopilotEventLine>(line).ok())
        .collect())
}

/// Session-level fallbacks scraped from the event stream in one pass.
#[derive(Debug, Default)]
struct CopilotEventScan {
    session_start_cwd: Option<String>,
    start_time_ms: Option<i64>,
    first_event_ms: Option<i64>,
    last_event_ms: Option<i64>,
    first_user_text: Option<String>,
    last_assistant_model: Option<String>,
    last_model_change: Option<String>,
}

fn scan_copilot_events(events: &[CopilotEventLine]) -> CopilotEventScan {
    let mut scan = CopilotEventScan::default();
    for event in events {
        if let Some(ms) = imported_history::parse_iso_to_epoch_ms_opt(event.timestamp.trim()) {
            scan.first_event_ms.get_or_insert(ms);
            scan.last_event_ms = Some(ms);
        }
        match event.r#type.as_str() {
            "session.start" => {
                if scan.session_start_cwd.is_none() {
                    scan.session_start_cwd = event
                        .data
                        .get("context")
                        .and_then(|context| context.get("cwd"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                }
                if scan.start_time_ms.is_none() {
                    scan.start_time_ms = event
                        .data
                        .get("startTime")
                        .and_then(Value::as_str)
                        .and_then(imported_history::parse_iso_to_epoch_ms_opt);
                }
            }
            "session.model_change" => {
                if let Some(model) = nonempty_data_str(&event.data, "newModel") {
                    scan.last_model_change = Some(model);
                }
            }
            "user.message" => {
                if scan.first_user_text.is_none() {
                    scan.first_user_text = nonempty_data_str(&event.data, "content");
                }
            }
            "assistant.message" => {
                if let Some(model) = nonempty_data_str(&event.data, "model") {
                    scan.last_assistant_model = Some(model);
                }
            }
            _ => {}
        }
    }
    scan
}

fn events_to_chunks(session_id: &str, events: &[CopilotEventLine]) -> Vec<ActivityChunk> {
    // Pass 1: index tool executions by toolCallId — completion result/success
    // for pairing, and start-time arguments as a fallback when the
    // `assistant.message` toolRequest omitted them.
    let mut tool_results: HashMap<String, (Option<bool>, String)> = HashMap::new();
    let mut tool_start_args: HashMap<String, Value> = HashMap::new();
    for event in events {
        match event.r#type.as_str() {
            "tool.execution_complete" => {
                if let Some(call_id) = nonempty_data_str(&event.data, "toolCallId") {
                    let success = event.data.get("success").and_then(Value::as_bool);
                    let output = tool_result_text(
                        event
                            .data
                            .get("result")
                            .and_then(|result| result.get("content")),
                    );
                    tool_results.insert(call_id, (success, output));
                }
            }
            "tool.execution_start" => {
                if let Some(call_id) = nonempty_data_str(&event.data, "toolCallId") {
                    if let Some(arguments) = event.data.get("arguments") {
                        tool_start_args.insert(call_id, arguments.clone());
                    }
                }
            }
            _ => {}
        }
    }

    // Pass 2: emit chunks in stream order. Everything except user/assistant
    // messages ("system.message", "hook.*", "assistant.turn_*",
    // "session.*", …) is deliberately skipped, and unknown event types fall
    // through the same arm — forward-compatible by construction.
    let mut chunks = Vec::new();
    let mut sequence = 0usize;
    for event in events {
        let created_at = event.timestamp.trim().to_string();
        match event.r#type.as_str() {
            "user.message" => {
                // `content` is what the user typed; `transformedContent`
                // carries injected wrappers (datetime, system reminders) and
                // is intentionally NOT used.
                let Some(text) = nonempty_data_str(&event.data, "content") else {
                    continue;
                };
                chunks.push(imported_history::user_message_chunk(
                    session_id,
                    COPILOT_PROVIDER_SLUG,
                    sequence,
                    &created_at,
                    &text,
                ));
                sequence += 1;
            }
            "assistant.message" => {
                if let Some(text) = nonempty_data_str(&event.data, "content") {
                    chunks.push(imported_history::assistant_message_chunk(
                        session_id,
                        COPILOT_PROVIDER_SLUG,
                        sequence,
                        &created_at,
                        &text,
                    ));
                    sequence += 1;
                }
                let requests = event
                    .data
                    .get("toolRequests")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                for request in requests {
                    let call_id = request
                        .get("toolCallId")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let raw_name = request
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool")
                        .to_string();
                    let arguments = request
                        .get("arguments")
                        .filter(|value| !value.is_null())
                        .cloned()
                        .or_else(|| tool_start_args.get(&call_id).cloned())
                        .unwrap_or(Value::Null);
                    let (canonical_name, args) = map_copilot_tool_call(&raw_name, &arguments);
                    let paired = tool_results.get(&call_id);
                    let output = paired.map(|(_, output)| output.as_str()).unwrap_or("");
                    let call = ImportedToolCall {
                        call_id: call_id.clone(),
                        raw_name,
                        canonical_name,
                        args,
                        created_at: created_at.clone(),
                    };
                    let mut chunk = imported_history::tool_call_chunk(
                        session_id,
                        COPILOT_PROVIDER_SLUG,
                        sequence,
                        &call,
                        output,
                    );
                    if paired.and_then(|(success, _)| *success) == Some(false) {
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
            _ => {}
        }
    }
    chunks
}

/// Map a Copilot tool request onto the canonical function names the frontend
/// extractors read. Best-effort: `bash` and the `str_replace_editor` family
/// (`view` / `create` / `str_replace` / `edit` / `insert`, args `path` /
/// `old_str` / `new_str` / `file_text`) reshape into typed cards; anything
/// unknown passes through with its raw name and args so nothing is dropped.
fn map_copilot_tool_call(name: &str, arguments: &Value) -> (String, Value) {
    let args_str = |key: &str| {
        arguments
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    let editor_command = |command: &str| match command {
        "view" => Some((
            imported_history::FUNCTION_READ_FILE.to_string(),
            json!({ "file_path": args_str("path") }),
        )),
        "create" => Some((
            imported_history::FUNCTION_EDIT_FILE.to_string(),
            json!({
                "file_path": args_str("path"),
                "old_string": "",
                "new_string": args_str("file_text"),
            }),
        )),
        "str_replace" | "edit" | "insert" => Some((
            imported_history::FUNCTION_EDIT_FILE.to_string(),
            json!({
                "file_path": args_str("path"),
                "old_string": args_str("old_str"),
                "new_string": args_str("new_str"),
            }),
        )),
        _ => None,
    };

    let mapped = match name {
        "bash" | "shell" => {
            let command = args_str("command");
            (!command.is_empty()).then(|| {
                (
                    imported_history::FUNCTION_RUN_COMMAND_LINE.to_string(),
                    json!({ "command": command.clone(), "cmd": command }),
                )
            })
        }
        "str_replace_editor" => editor_command(&args_str("command")),
        "view" | "create" | "str_replace" | "edit" => editor_command(name),
        "grep" => Some((
            imported_history::FUNCTION_CODE_SEARCH.to_string(),
            arguments.clone(),
        )),
        "glob" => Some((
            imported_history::FUNCTION_GLOB_FILE_SEARCH.to_string(),
            arguments.clone(),
        )),
        _ => None,
    };
    mapped.unwrap_or_else(|| (name.to_string(), arguments.clone()))
}

/// Flatten a `tool.execution_complete` `result.content` value (a plain string
/// in every observed store; tolerate arrays/objects defensively) into capped
/// text.
fn tool_result_text(content: Option<&Value>) -> String {
    fn append(value: &Value, out: &mut String) {
        match value {
            Value::String(text) => {
                if !text.trim().is_empty() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(text.trim());
                }
            }
            Value::Array(items) => {
                for item in items {
                    append(item, out);
                }
            }
            Value::Null => {}
            other => append(&Value::String(other.to_string()), out),
        }
    }
    let mut out = String::new();
    if let Some(content) = content {
        append(content, &mut out);
    }
    if out.chars().count() > MAX_TOOL_OUTPUT_CHARS {
        let truncated: String = out.chars().take(MAX_TOOL_OUTPUT_CHARS).collect();
        format!("{truncated}\n… (truncated)")
    } else {
        out
    }
}

fn nonempty_data_str(data: &Value, key: &str) -> Option<String> {
    data.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

// ---------------------------------------------------------------------------
// workspace.yaml (flat, hand-parsed — no YAML dependency)
// ---------------------------------------------------------------------------

fn parse_workspace_yaml(raw: &str) -> CopilotWorkspaceMeta {
    let mut meta = CopilotWorkspaceMeta::default();
    for line in raw.lines() {
        // The sidecar is flat `key: value`; skip blanks, comments, and any
        // indented (nested) line defensively.
        if line.trim().is_empty() || line.trim_start().starts_with('#') || line.starts_with(' ') {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = unquote_yaml_scalar(value);
        let value = (!value.is_empty()).then_some(value);
        match key.trim() {
            "cwd" => meta.cwd = value,
            "name" => meta.name = value,
            "created_at" => meta.created_at = value,
            "updated_at" => meta.updated_at = value,
            _ => {}
        }
    }
    meta
}

/// Trim and unquote a YAML scalar: single-quoted values (the CLI's style,
/// e.g. `name: 'Reply with exactly: OK'`) un-double their embedded `''`;
/// double-quoted values unescape `\"`. Plain scalars pass through trimmed.
fn unquote_yaml_scalar(value: &str) -> String {
    let trimmed = value.trim();
    if let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|rest| rest.strip_suffix('\''))
    {
        return inner.replace("''", "'");
    }
    if let Some(inner) = trimmed
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    {
        return inner.replace("\\\"", "\"");
    }
    trimmed.to_string()
}

// ---------------------------------------------------------------------------
// Paths + id resolution
// ---------------------------------------------------------------------------

fn copilot_source_id_from_session_id(session_id: &str) -> Result<&str, String> {
    let Some(rest) = session_id.strip_prefix(COPILOT_SESSION_PREFIX) else {
        return Err(format!("Invalid Copilot history session id: {session_id}"));
    };
    if rest.is_empty() {
        return Err("Copilot history session id is missing its source id".to_string());
    }
    Ok(rest)
}

fn resolve_copilot_events_path(
    conn: &Connection,
    source_session_id: &str,
) -> Result<PathBuf, String> {
    if let Some(path) =
        imported_cache::get_cached_source_path_from_conn(conn, SOURCE_COPILOT, source_session_id)?
    {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
    }
    for root in copilot_session_state_dirs()? {
        let candidate = root.join(source_session_id).join(EVENTS_FILENAME);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "Copilot history file not found for session: {source_session_id}"
    ))
}

fn copilot_session_state_dirs() -> Result<Vec<PathBuf>, String> {
    let home = dirs::home_dir().ok_or_else(|| "Home directory not found".to_string())?;
    Ok(copilot_session_state_dir_candidates(&home))
}

/// `~/.copilot/session-state` — one dir per session.
fn copilot_session_state_dir_candidates(home: &Path) -> Vec<PathBuf> {
    vec![home.join(".copilot").join("session-state")]
}

fn copilot_session_store_db_path() -> Option<PathBuf> {
    dirs::home_dir().map(|home| home.join(".copilot").join("session-store.db"))
}

#[cfg(test)]
#[path = "history_tests.rs"]
mod tests;
