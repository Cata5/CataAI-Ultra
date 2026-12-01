-- Persist the terminal error for a run so the UI can explain failures.
-- Previously a failed worker was only visible in transient WebSocket events.
ALTER TABLE runs ADD COLUMN error_message TEXT;
