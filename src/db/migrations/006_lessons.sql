-- Persistent experimental knowledge base for the Training Playbook.
-- Lessons are JSON documents with indexed columns for fast filtering;
-- full documents keep the schema extensible for import/export/sharing.

CREATE TABLE IF NOT EXISTS lessons (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    outcome TEXT NOT NULL DEFAULT 'unknown',
    model_name TEXT,
    architecture TEXT,
    parameter_count INTEGER,
    lesson_date TEXT,
    source_kind TEXT NOT NULL DEFAULT 'manual',
    source_run_id TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    issue_tags_json TEXT NOT NULL DEFAULT '[]',
    document_json TEXT NOT NULL DEFAULT '{}',
    is_example INTEGER NOT NULL DEFAULT 0,
    example_key TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    archived_at REAL
);

CREATE INDEX IF NOT EXISTS idx_lessons_workspace_updated
    ON lessons(workspace_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_lessons_workspace_status
    ON lessons(workspace_id, status);
CREATE INDEX IF NOT EXISTS idx_lessons_source_run ON lessons(source_run_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_lessons_example_key
    ON lessons(workspace_id, example_key) WHERE example_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS lesson_revisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lesson_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    snapshot_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE(lesson_id, version),
    FOREIGN KEY(lesson_id) REFERENCES lessons(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_lesson_revisions_lesson
    ON lesson_revisions(lesson_id, version DESC);
