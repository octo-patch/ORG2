use super::*;

fn fixture_conn() -> Connection {
    let conn = Connection::open_in_memory().expect("open in-memory db");
    crate::store::sqlite::SqliteRecordStore::init_tables(&conn).expect("init core tables");
    crate::store::sqlite::SqliteRecordStore::init_source_cache_tables(&conn)
        .expect("init source cache tables");
    conn
}

fn temp_home(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("orgii-kimi-{tag}-{unique}"));
    fs::create_dir_all(&dir).expect("create temp home");
    dir
}

/// Write `sessions/<bucket>/<id>/` with `agents/main/wire.jsonl` and an
/// optional `state.json`, mirroring the real store layout.
fn write_session(
    home: &Path,
    bucket: &str,
    id: &str,
    state_json: Option<&str>,
    wire_content: &str,
) -> PathBuf {
    let session_dir = home.join(SESSIONS_DIR).join(bucket).join(id);
    let main_dir = session_dir.join(AGENTS_DIR).join(MAIN_AGENT_DIR);
    fs::create_dir_all(&main_dir).expect("create session dirs");
    if let Some(state) = state_json {
        fs::write(session_dir.join(STATE_FILENAME), state).expect("write state.json");
    }
    fs::write(main_dir.join(WIRE_FILENAME), wire_content).expect("write wire.jsonl");
    session_dir
}

#[test]
fn home_dirs_prefer_env_override_then_default() {
    let home = Path::new("/home/u");
    assert_eq!(
        kimi_home_dirs_from(Some("/custom/kimi"), Some(home)),
        vec![PathBuf::from("/custom/kimi")]
    );
    // Blank override falls back to ~/.kimi-code.
    assert_eq!(
        kimi_home_dirs_from(Some("   "), Some(home)),
        vec![home.join(".kimi-code")]
    );
    assert_eq!(
        kimi_home_dirs_from(None, Some(home)),
        vec![home.join(".kimi-code")]
    );
    assert!(kimi_home_dirs_from(None, None).is_empty());
}

#[test]
fn source_id_round_trips_through_prefix() {
    let session_id = canonical_session_id("b3a1");
    assert_eq!(session_id, "kimiapp-b3a1");
    assert_eq!(kimi_source_id_from_session_id(&session_id).unwrap(), "b3a1");
    assert!(kimi_source_id_from_session_id("bogus").is_err());
    assert!(kimi_source_id_from_session_id(SESSION_PREFIX).is_err());
}

#[test]
fn state_time_accepts_epoch_ms_and_legacy_iso() {
    assert_eq!(
        state_time_to_ms(Some(&json!(1770000000000_i64))),
        Some(1770000000000)
    );
    // Legacy v1 state.json carried ISO strings.
    assert_eq!(
        state_time_to_ms(Some(&json!("2026-02-02T00:00:00Z"))),
        Some(1769990400000)
    );
    assert_eq!(state_time_to_ms(Some(&json!(0))), None);
    assert_eq!(state_time_to_ms(Some(&json!("not a date"))), None);
    assert_eq!(state_time_to_ms(None), None);
}

/// The main end-to-end fixture: metadata line, config.update (cwd + alias),
/// user prompt, assistant append_message with text + think + toolCalls, a
/// tool-role result, usage.record, several skip-type ops, an unknown op, and
/// a TORN final line.
fn full_fixture_wire() -> String {
    [
        r#"{"type":"metadata","protocol_version":"1.5","created_at":1770000000000}"#,
        r#"{"type":"config.update","cwd":"/repo/from-config","modelAlias":"kimi-alias","time":1770000000100}"#,
        r#"{"type":"turn.prompt","input":[{"type":"text","text":"fix the bug"}],"origin":"user","time":1770000000200}"#,
        r#"{"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"fix the bug"}],"toolCalls":[],"origin":{"kind":"user"}},"time":1770000000300}"#,
        r#"{"type":"permission.set_mode","mode":"yolo","time":1770000000400}"#,
        r#"{"type":"context.append_message","message":{"role":"assistant","content":[{"type":"think","think":"let me look at main.rs"},{"type":"text","text":"On it."}],"toolCalls":[{"type":"function","id":"call-1","name":"Edit","arguments":"{\"path\":\"src/main.rs\",\"old_string\":\"old line\",\"new_string\":\"new line\\nextra line\"}"}]},"time":1770000001000}"#,
        r#"{"type":"context.append_message","message":{"role":"tool","content":[{"type":"text","text":"edited src/main.rs"}],"toolCalls":[],"toolCallId":"call-1"},"time":1770000002000}"#,
        r#"{"type":"usage.record","model":"kimi-k2","usage":{"inputOther":100,"output":40,"inputCacheRead":25,"inputCacheCreation":10},"usageScope":"turn","time":1770000003000}"#,
        r#"{"type":"plan_mode.enter","id":"plan-1","time":1770000003100}"#,
        r#"{"type":"llm.request","kind":"loop","provider":"moonshot","model":"kimi-k2","toolSelect":false,"systemPromptHash":"h","toolsHash":"t","messageCount":3,"time":1770000003200}"#,
        r#"{"type":"goal.create","goalId":"g1","objective":"o","time":1770000003300}"#,
        r#"{"type":"some.future_op","payload":42,"time":1770000003400}"#,
        // Torn final line: crash mid-flush, no trailing newline.
        r#"{"type":"context.append_message","message":{"role":"assistant","co"#,
    ]
    .join("\n")
}

#[test]
fn syncs_wire_session_into_cache_with_state_title_usage_and_rounds() {
    let home = temp_home("full");
    write_session(
        &home,
        "wd_repo_0123456789ab",
        "sess-1",
        Some(
            r#"{"id":"sess-1","version":2,"title":"My kimi session","lastPrompt":"fix the bug","createdAt":1769999990000,"updatedAt":1770000004000,"archived":false,"cwd":"/repo/from-state","agents":{},"custom":{}}"#,
        ),
        &full_fixture_wire(),
    );

    let mut conn = fixture_conn();
    sync_kimi_history_cache_at_home_dirs(&mut conn, std::slice::from_ref(&home)).expect("sync");
    let page =
        imported_cache::query_imported_session_page_from_conn(&conn, SOURCE_KIMI, 10, 0)
            .expect("page");

    assert_eq!(page.sessions.len(), 1);
    let row = &page.sessions[0];
    assert_eq!(row.session_id, "kimiapp-sess-1");
    assert_eq!(row.name, "My kimi session");
    // config.update cwd wins over state.json cwd.
    assert_eq!(row.repo_path.as_deref(), Some("/repo/from-config"));
    assert_eq!(row.model.as_deref(), Some("kimi-k2"));
    // Cache-inclusive input (100 + 25 + 10) + output 40.
    assert_eq!(row.total_tokens, 175);
    // The Edit tool call feeds impact: 1 file, 2 added, 1 removed.
    assert_eq!(row.files_changed, 1);
    assert_eq!(row.lines_added, 2);
    assert_eq!(row.lines_removed, 1);
    assert_eq!(row.touched_files, vec!["src/main.rs"]);
    // state.json createdAt wins; last record time wins for updated_at.
    assert_eq!(row.created_at, imported_history::epoch_ms_to_iso(1769999990000));
    assert_eq!(row.updated_at, imported_history::epoch_ms_to_iso(1770000003400));
    assert!(row.storage_path.as_deref().unwrap_or("").ends_with("wire.jsonl"));

    // Per-round usage: fresh input with the cache split broken out.
    let (seq, model, input, output, cache_read, cache_write): (
        i64,
        String,
        i64,
        i64,
        i64,
        i64,
    ) = conn
        .query_row(
            "SELECT seq, model, input_tokens, output_tokens, cache_read_tokens, \
                    cache_write_tokens \
             FROM imported_history_round_usage WHERE session_id = 'kimiapp-sess-1'",
            [],
            |db_row| {
                Ok((
                    db_row.get(0)?,
                    db_row.get(1)?,
                    db_row.get(2)?,
                    db_row.get(3)?,
                    db_row.get(4)?,
                    db_row.get(5)?,
                ))
            },
        )
        .expect("round row");
    assert_eq!(seq, 0);
    assert_eq!(model, "kimi-k2");
    assert_eq!(input, 100);
    assert_eq!(output, 40);
    assert_eq!(cache_read, 25);
    assert_eq!(cache_write, 10);

    // Replay through the cached source path.
    let chunks = load_kimi_history_for_session(&conn, "kimiapp-sess-1").expect("chunks");
    // user + thinking + assistant + tool call = 4; skip-type ops, the
    // unknown op, and the torn final line contribute nothing.
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0].function, imported_history::FUNCTION_USER_MESSAGE);
    assert_eq!(chunks[0].result["message"]["content"], "fix the bug");
    assert_eq!(chunks[1].action_type, imported_history::ACTION_TYPE_THINKING);
    assert_eq!(chunks[1].result["thought"], "let me look at main.rs");
    assert_eq!(chunks[2].action_type, imported_history::ACTION_TYPE_ASSISTANT);
    assert_eq!(chunks[2].result["content"], "On it.");
    let tool = &chunks[3];
    assert_eq!(tool.action_type, imported_history::ACTION_TYPE_TOOL_CALL);
    assert_eq!(tool.function, imported_history::FUNCTION_EDIT_FILE);
    assert_eq!(tool.args["file_path"], "src/main.rs");
    assert_eq!(tool.args["old_string"], "old line");
    assert_eq!(tool.args["new_string"], "new line\nextra line");
    assert_eq!(tool.result["output"], "edited src/main.rs");
    assert_eq!(tool.result["raw_tool_name"], "Edit");

    fs::remove_dir_all(home).expect("remove temp home");
}

#[test]
fn folds_loop_events_into_assistant_and_tool_chunks() {
    // The live loop (v1 and v2) never writes a folded assistant message: it
    // streams step.begin / content.part / tool.call / tool.result / step.end.
    let records = [
        json!({"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"run the tests"}],"toolCalls":[]},"time":1000}),
        json!({"type":"context.append_loop_event","event":{"type":"step.begin","uuid":"s1","turnId":"0","step":0},"time":2000}),
        json!({"type":"context.append_loop_event","event":{"type":"content.part","stepUuid":"s1","part":{"type":"think","think":"cargo test should do"}},"time":2100}),
        json!({"type":"context.append_loop_event","event":{"type":"content.part","stepUuid":"s1","part":{"type":"text","text":"Running tests."}},"time":2200}),
        // Loop tool.call carries args as a raw value, not a JSON string.
        json!({"type":"context.append_loop_event","event":{"type":"tool.call","stepUuid":"s1","toolCallId":"tc-1","name":"Bash","args":{"command":"cargo test"}},"time":2300}),
        json!({"type":"context.append_loop_event","event":{"type":"tool.result","toolCallId":"tc-1","result":{"output":"ok. 12 passed","isError":false}},"time":2400}),
        json!({"type":"context.append_loop_event","event":{"type":"step.end","uuid":"s1","finishReason":"tool_calls"},"time":2500}),
        // Second step with no sendable content: settles into nothing.
        json!({"type":"context.append_loop_event","event":{"type":"step.begin","uuid":"s2"},"time":3000}),
        json!({"type":"context.append_loop_event","event":{"type":"step.end","uuid":"s2"},"time":3100}),
    ];

    let chunks = kimi_chunks_from_records("kimiapp-abc", &records);
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0].function, imported_history::FUNCTION_USER_MESSAGE);
    assert_eq!(chunks[1].action_type, imported_history::ACTION_TYPE_THINKING);
    assert_eq!(chunks[1].result["thought"], "cargo test should do");
    assert_eq!(chunks[2].result["content"], "Running tests.");
    let tool = &chunks[3];
    assert_eq!(tool.function, imported_history::FUNCTION_RUN_COMMAND_LINE);
    assert_eq!(tool.args["command"], "cargo test");
    assert_eq!(tool.result["output"], "ok. 12 passed");
    assert_eq!(tool.created_at, imported_history::epoch_ms_to_iso(2000));
}

#[test]
fn failed_tool_result_marks_chunk_failed() {
    let records = [
        json!({"type":"context.append_loop_event","event":{"type":"step.begin","uuid":"s1"},"time":1000}),
        json!({"type":"context.append_loop_event","event":{"type":"tool.call","stepUuid":"s1","toolCallId":"tc-1","name":"Edit","args":{"path":"a.rs","old_string":"x","new_string":"y"}},"time":1100}),
        json!({"type":"context.append_loop_event","event":{"type":"tool.result","toolCallId":"tc-1","result":{"output":"old_string not found","isError":true}},"time":1200}),
        json!({"type":"context.append_loop_event","event":{"type":"step.end","uuid":"s1"},"time":1300}),
    ];
    let chunks = kimi_chunks_from_records("kimiapp-abc", &records);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].result["success"], false);
    assert_eq!(chunks[0].result["status"], "failed");
    // Failed edits are excluded from impact.
    assert_eq!(imported_history::impact_from_edit_chunks(&chunks).files_changed, 0);
}

#[test]
fn skips_injected_origins_system_rows_and_unknown_ops() {
    let records = [
        json!({"type":"context.append_message","message":{"role":"system","content":[{"type":"text","text":"You are Kimi."}],"toolCalls":[]},"time":100}),
        json!({"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"<system-reminder>hook output</system-reminder>"}],"toolCalls":[],"origin":{"kind":"hook_result","event":"PostToolUse"}},"time":200}),
        json!({"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"compacted summary"}],"toolCalls":[],"origin":{"kind":"compaction_summary"}},"time":300}),
        // Bare-string origin tolerated (wire-manifest sketch form).
        json!({"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"real question"}],"toolCalls":[],"origin":"user"},"time":400}),
        // Media-only user turn contributes nothing.
        json!({"type":"context.append_message","message":{"role":"user","content":[{"type":"image_url","imageUrl":{"url":"blobref:abc"}}],"toolCalls":[],"origin":{"kind":"user"}},"time":500}),
        json!({"type":"mcp.tools_discovered","serverName":"s","hash":"h","tools":[],"enabledNames":[],"time":600}),
        json!({"type":"totally.unknown","payload":"x","time":700}),
    ];
    let chunks = kimi_chunks_from_records("kimiapp-abc", &records);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].result["message"]["content"], "real question");
}

#[test]
fn read_wire_file_drops_torn_and_corrupt_lines() {
    let home = temp_home("torn");
    let session_dir = write_session(
        &home,
        "wd_x_000000000000",
        "sess-torn",
        None,
        concat!(
            "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":123}\n",
            "{\"type\":\"context.append_message\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}],\"toolCalls\":[]},\"time\":1000}\n",
            "{corrupt-middle-line}\n",
            "{\"type\":\"usage.record\",\"model\":\"m\",\"usage\":{\"inputOther\":1,\"output\":2,\"inputCacheRead\":0,\"inputCacheCreation\":0},\"time\":2000}\n",
            "{\"type\":\"context.append_message\",\"mess"
        ),
    );

    let wire = read_kimi_wire_file(&kimi_wire_path_for_session_dir(&session_dir)).expect("read");
    assert_eq!(wire.metadata_created_at_ms, Some(123));
    assert_eq!(wire.records.len(), 2);
    assert_eq!(record_type(&wire.records[0]), "context.append_message");
    assert_eq!(record_type(&wire.records[1]), "usage.record");

    fs::remove_dir_all(home).expect("remove temp home");
}

#[test]
fn name_falls_back_from_last_prompt_to_first_user_message() {
    let home = temp_home("name");
    // No title -> lastPrompt wins.
    write_session(
        &home,
        "wd_a_000000000001",
        "sess-a",
        Some(r#"{"id":"sess-a","lastPrompt":"prompt from state","createdAt":1,"updatedAt":2,"archived":false}"#),
        concat!(
            "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":1000}\n",
            "{\"type\":\"context.append_message\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"typed prompt\"}],\"toolCalls\":[],\"origin\":{\"kind\":\"user\"}},\"time\":1000}\n"
        ),
    );
    // No state.json at all -> first user message wins.
    write_session(
        &home,
        "wd_a_000000000001",
        "sess-b",
        None,
        concat!(
            "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":2000}\n",
            "{\"type\":\"context.append_message\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"first user words\"}],\"toolCalls\":[],\"origin\":{\"kind\":\"user\"}},\"time\":2000}\n"
        ),
    );

    let mut conn = fixture_conn();
    sync_kimi_history_cache_at_home_dirs(&mut conn, std::slice::from_ref(&home)).expect("sync");
    let page =
        imported_cache::query_imported_session_page_from_conn(&conn, SOURCE_KIMI, 10, 0)
            .expect("page");
    let names = page
        .sessions
        .iter()
        .map(|row| (row.session_id.as_str(), row.name.as_str()))
        .collect::<HashMap<_, _>>();
    assert_eq!(names["kimiapp-sess-a"], "prompt from state");
    assert_eq!(names["kimiapp-sess-b"], "first user words");

    fs::remove_dir_all(home).expect("remove temp home");
}

#[test]
fn discovers_sessions_across_multiple_workdir_buckets() {
    let home = temp_home("buckets");
    // Two wd_<slug>_<hash12> buckets, one session each; sess-2 has no cwd
    // anywhere in wire/state, so session_index.jsonl workDir is the fallback.
    write_session(
        &home,
        "wd_repo-a_aaaaaaaaaaaa",
        "sess-1",
        Some(r#"{"id":"sess-1","title":"A","createdAt":1000,"updatedAt":1000,"archived":false,"cwd":"/repo/a"}"#),
        "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":1000}\n",
    );
    write_session(
        &home,
        "wd_repo-b_bbbbbbbbbbbb",
        "sess-2",
        Some(r#"{"id":"sess-2","title":"B","createdAt":2000,"updatedAt":2000,"archived":false}"#),
        "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":2000}\n",
    );
    fs::write(
        home.join(SESSION_INDEX_FILENAME),
        concat!(
            "{\"sessionId\":\"sess-2\",\"sessionDir\":\"/x/sessions/wd_repo-b_bbbbbbbbbbbb/sess-2\",\"workDir\":\"/repo/b\"}\n",
            "{\"sessionId\":\"sess-gone\",\"sessionDir\":\"/x/sessions/wd_z_cccccccccccc/sess-gone\",\"workDir\":\"/repo/z\"}\n",
            "{\"sessionId\":\"sess-gone\",\"deleted\":true}\n",
        ),
    )
    .expect("write session index");

    let mut conn = fixture_conn();
    sync_kimi_history_cache_at_home_dirs(&mut conn, std::slice::from_ref(&home)).expect("sync");
    let page =
        imported_cache::query_imported_session_page_from_conn(&conn, SOURCE_KIMI, 10, 0)
            .expect("page");
    assert_eq!(page.sessions.len(), 2);
    let repos = page
        .sessions
        .iter()
        .map(|row| (row.session_id.as_str(), row.repo_path.as_deref()))
        .collect::<HashMap<_, _>>();
    assert_eq!(repos["kimiapp-sess-1"], Some("/repo/a"));
    assert_eq!(repos["kimiapp-sess-2"], Some("/repo/b"));

    fs::remove_dir_all(home).expect("remove temp home");
}

#[test]
fn managed_mirror_sessions_are_hidden() {
    let home = temp_home("managed");
    let wire = concat!(
        "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":1000}\n",
        "{\"type\":\"context.append_message\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hello\"}],\"toolCalls\":[],\"origin\":{\"kind\":\"user\"}},\"time\":1000}\n"
    );
    write_session(&home, "wd_r_000000000001", "managed-live", None, wire);
    write_session(&home, "wd_r_000000000001", "managed-ledger", None, wire);
    write_session(&home, "wd_r_000000000001", "unmanaged", None, wire);

    let mut conn = fixture_conn();
    conn.execute_batch(
        "CREATE TABLE code_sessions (
             session_id TEXT PRIMARY KEY,
             cli_agent_type TEXT,
             cli_session_id TEXT
         );
         CREATE TABLE code_session_native_transcript_ids (
             session_id TEXT, source TEXT, source_session_id TEXT, bound_at TEXT
         );
         INSERT INTO code_sessions VALUES ('m1', 'kimi_cli', 'managed-live');
         INSERT INTO code_session_native_transcript_ids
             VALUES ('m2', 'kimi', 'managed-ledger', '2026-07-29T00:00:00Z');",
    )
    .expect("seed managed tables");

    sync_kimi_history_cache_at_home_dirs(&mut conn, std::slice::from_ref(&home)).expect("sync");
    let page =
        imported_cache::query_imported_session_page_from_conn(&conn, SOURCE_KIMI, 10, 0)
            .expect("page");
    assert_eq!(page.sessions.len(), 1);
    assert_eq!(page.sessions[0].session_id, "kimiapp-unmanaged");

    fs::remove_dir_all(home).expect("remove temp home");
}

#[test]
fn unchanged_rescan_is_noop_and_edits_reparse() {
    let home = temp_home("rescan");
    let session_dir = write_session(
        &home,
        "wd_r_000000000001",
        "sess-1",
        None,
        "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":1000}\n",
    );

    let mut conn = fixture_conn();
    sync_kimi_history_cache_at_home_dirs(&mut conn, std::slice::from_ref(&home)).expect("first sync");

    // Discover exactly like the sync path does: the managed verdict is part
    // of the stored fingerprint, so it must be folded in before comparing.
    let discover_with_managed_fold = |home: &PathBuf| {
        let mut discovered =
            discover_kimi_history_records(std::slice::from_ref(home)).expect("discover");
        for record in &mut discovered {
            managed_mirror::append_managed_fingerprint(&mut record.source_fingerprint, false);
        }
        discovered
    };

    // Unchanged store: nothing left to re-parse.
    let discovered = discover_with_managed_fold(&home);
    let changed =
        imported_cache::changed_records_from_conn(&conn, SOURCE_KIMI, &discovered, |record| {
            record.signature()
        })
        .expect("changed");
    assert!(changed.is_empty(), "unchanged rescan must be a no-op");

    // Appending a record changes the signature and re-parses the session.
    let wire_path = kimi_wire_path_for_session_dir(&session_dir);
    let mut raw = fs::read_to_string(&wire_path).expect("read wire");
    raw.push_str(
        "{\"type\":\"context.append_message\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"more\"}],\"toolCalls\":[],\"origin\":{\"kind\":\"user\"}},\"time\":2000}\n",
    );
    fs::write(&wire_path, raw).expect("append wire");
    let discovered = discover_with_managed_fold(&home);
    let changed =
        imported_cache::changed_records_from_conn(&conn, SOURCE_KIMI, &discovered, |record| {
            record.signature()
        })
        .expect("changed again");
    assert_eq!(changed.len(), 1);

    // A pruned store empties the cache on the next sync.
    fs::remove_dir_all(&home).expect("remove temp home");
    sync_kimi_history_cache_at_home_dirs(&mut conn, &[home]).expect("sync after removal");
    let page =
        imported_cache::query_imported_session_page_from_conn(&conn, SOURCE_KIMI, 10, 0)
            .expect("page");
    assert!(page.sessions.is_empty());
}

#[test]
fn subagent_journals_are_not_discovered_as_sessions() {
    let home = temp_home("subagent");
    let session_dir = write_session(
        &home,
        "wd_r_000000000001",
        "sess-1",
        None,
        "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":1000}\n",
    );
    // Subagent journal inside the same session: main-only in v1.
    let subagent_dir = session_dir.join(AGENTS_DIR).join("agent-1");
    fs::create_dir_all(&subagent_dir).expect("create subagent dir");
    fs::write(
        subagent_dir.join(WIRE_FILENAME),
        "{\"type\":\"metadata\",\"protocol_version\":\"1.5\",\"created_at\":2000}\n",
    )
    .expect("write subagent wire");

    let discovered = discover_kimi_history_records(std::slice::from_ref(&home)).expect("discover");
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].source_session_id, "sess-1");
    assert!(discovered[0]
        .source_path
        .to_string_lossy()
        .contains("agents/main"));

    fs::remove_dir_all(home).expect("remove temp home");
}

#[test]
fn normalizes_builtin_tool_names_to_canonical_functions() {
    let (name, args) =
        normalize_kimi_tool_call("Bash", &json!({"command": "ls -la", "timeout": 5}));
    assert_eq!(name, imported_history::FUNCTION_RUN_COMMAND_LINE);
    assert_eq!(args["command"], "ls -la");
    assert_eq!(args["cmd"], "ls -la");

    let (name, args) = normalize_kimi_tool_call("Read", &json!({"path": "/a.rs"}));
    assert_eq!(name, imported_history::FUNCTION_READ_FILE);
    assert_eq!(args["file_path"], "/a.rs");

    let (name, args) =
        normalize_kimi_tool_call("Write", &json!({"path": "/new.rs", "content": "fn main() {}"}));
    assert_eq!(name, imported_history::FUNCTION_EDIT_FILE);
    assert_eq!(args["old_string"], "");
    assert_eq!(args["new_string"], "fn main() {}");

    let (name, args) = normalize_kimi_tool_call("Grep", &json!({"pattern": "TODO", "glob": "*.rs"}));
    assert_eq!(name, imported_history::FUNCTION_CODE_SEARCH);
    assert_eq!(args["query"], "TODO");

    let (name, _args) = normalize_kimi_tool_call("Glob", &json!({"pattern": "**/*.rs"}));
    assert_eq!(name, imported_history::FUNCTION_GLOB_FILE_SEARCH);

    // Unknown tools pass through untouched.
    let (name, args) = normalize_kimi_tool_call("WebSearch", &json!({"query": "rust"}));
    assert_eq!(name, "WebSearch");
    assert_eq!(args["query"], "rust");
}
