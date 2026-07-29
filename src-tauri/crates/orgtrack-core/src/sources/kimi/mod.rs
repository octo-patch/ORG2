//! Kimi Code CLI session data — per-session `wire.jsonl` journal reader.
//!
//! Kimi Code CLI stores sessions under `$KIMI_CODE_HOME` (default
//! `~/.kimi-code`): `sessions/<wd_key>/<sessionId>/` holds `state.json`
//! (title/timestamps) and `agents/main/wire.jsonl` — the persisted op
//! journal the CLI itself replays on `kimi --session <id>`. Format pinned
//! against the upstream source (MoonshotAI/kimi-code, wire protocol 1.x):
//! line 1 is a `{"type":"metadata",...}` envelope; every other line is
//! `{"type":<op>, ...payload, "time":<ms>}`.

pub mod history;

pub const SESSION_PREFIX: &str = "kimiapp-";

pub fn canonical_session_id(source_session_id: &str) -> String {
    format!("{SESSION_PREFIX}{source_session_id}")
}
