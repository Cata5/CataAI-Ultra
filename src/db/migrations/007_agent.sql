-- NeuralFoundry Local AI Agent persistence and FTS5 knowledge index.
-- Shared by both Python (sqlite3) and Rust (rusqlite) migration runners.

CREATE TABLE IF NOT EXISTS agent_threads (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL DEFAULT 'New conversation',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_threads_workspace_updated
    ON agent_threads(workspace_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS agent_messages (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    pending_action_json TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    FOREIGN KEY(thread_id) REFERENCES agent_threads(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_agent_messages_thread_created
    ON agent_messages(thread_id, created_at ASC);

CREATE TABLE IF NOT EXISTS agent_pending_actions (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    action TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    result_json TEXT,
    created_at REAL NOT NULL,
    resolved_at REAL,
    FOREIGN KEY(thread_id) REFERENCES agent_threads(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_agent_pending_actions_thread_status
    ON agent_pending_actions(thread_id, status);

CREATE VIRTUAL TABLE IF NOT EXISTS agent_kb_fts USING fts5(
    doc_id UNINDEXED,
    source UNINDEXED,
    title,
    body
);
