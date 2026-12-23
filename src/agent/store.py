"""SQLite persistence for Agent chat threads, messages, and signed confirmation proposals."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from ..db.database import StudioDatabase


class AgentStore:
    """Thin CRUD layer over studio.db tables created in 007_agent.sql."""

    def __init__(self, db: StudioDatabase) -> None:
        self.db = db

    # ------------------- Threads -------------------

    def list_threads(self, workspace_id: str = "default", limit: int = 50) -> List[Dict[str, Any]]:
        with self.db._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.workspace_id, t.title, t.created_at, t.updated_at,
                       (SELECT COUNT(*) FROM agent_messages m WHERE m.thread_id = t.id) AS message_count
                FROM agent_threads t
                WHERE t.workspace_id = ?
                ORDER BY t.updated_at DESC
                LIMIT ?
                """,
                (workspace_id, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> Optional[Dict[str, Any]]:
        with self.db._get_connection() as conn:
            row = conn.execute(
                "SELECT id, workspace_id, title, created_at, updated_at FROM agent_threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
            return dict(row) if row else None

    def create_thread(
        self,
        workspace_id: str = "default",
        title: str = "New conversation",
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        tid = thread_id or f"thr_{uuid.uuid4().hex[:12]}"
        now = time.time()
        clean_title = (title or "New conversation").strip()[:120]
        with self.db._lock, self.db._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_threads (id, workspace_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tid, workspace_id, clean_title, now, now),
            )
        return {
            "id": tid,
            "workspace_id": workspace_id,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def update_thread_title(self, thread_id: str, title: str) -> None:
        clean_title = (title or "New conversation").strip()[:120]
        with self.db._lock, self.db._get_connection() as conn:
            conn.execute(
                "UPDATE agent_threads SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, time.time(), thread_id),
            )

    def delete_thread(self, thread_id: str) -> bool:
        with self.db._lock, self.db._get_connection() as conn:
            cur = conn.execute("DELETE FROM agent_threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0

    # ------------------- Messages -------------------

    def list_messages(self, thread_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        with self.db._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, thread_id, role, content, tool_calls_json, pending_action_json, meta_json, created_at
                FROM agent_messages
                WHERE thread_id = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (thread_id, int(limit)),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["tool_calls"] = _safe_json(d.pop("tool_calls_json"), [])
            d["pending_action"] = _safe_json(d.pop("pending_action_json"), None)
            d["meta"] = _safe_json(d.pop("meta_json"), {})
            out.append(d)
        return out

    def append_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        *,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        pending_action: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self.db._lock, self.db._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_messages
                    (id, thread_id, role, content, tool_calls_json, pending_action_json, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    thread_id,
                    role,
                    content,
                    json.dumps(tool_calls or []),
                    json.dumps(pending_action) if pending_action is not None else None,
                    json.dumps(meta or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE agent_threads SET updated_at = ? WHERE id = ?",
                (now, thread_id),
            )
        return {
            "id": mid,
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "tool_calls": tool_calls or [],
            "pending_action": pending_action,
            "meta": meta or {},
            "created_at": now,
        }

    # ------------------- Pending Confirmation Proposals -------------------

    def create_proposal(
        self,
        thread_id: str,
        action: str,
        params: Dict[str, Any],
        reason: str,
    ) -> Dict[str, Any]:
        pid = f"act_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self.db._lock, self.db._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_pending_actions
                    (id, thread_id, action, params_json, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (pid, thread_id, action, json.dumps(params or {}), reason, now),
            )
        return {
            "id": pid,
            "thread_id": thread_id,
            "action": action,
            "params": params or {},
            "reason": reason,
            "status": "pending",
            "result": None,
            "created_at": now,
            "resolved_at": None,
        }

    def get_proposal(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        with self.db._get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, thread_id, action, params_json, reason, status, result_json, created_at, resolved_at
                FROM agent_pending_actions
                WHERE id = ?
                """,
                (proposal_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["params"] = _safe_json(d.pop("params_json"), {})
        d["result"] = _safe_json(d.pop("result_json"), None)
        return d

    def resolve_proposal(
        self,
        proposal_id: str,
        status: str,
        result: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self.db._lock, self.db._get_connection() as conn:
            conn.execute(
                """
                UPDATE agent_pending_actions
                SET status = ?, result_json = ?, resolved_at = ?
                WHERE id = ?
                """,
                (status, json.dumps(result) if result is not None else None, now, proposal_id),
            )
            # Keep any embedded pending_action_json in agent_messages synchronized
            rows = conn.execute(
                "SELECT id, pending_action_json FROM agent_messages WHERE pending_action_json IS NOT NULL"
            ).fetchall()
            for r in rows:
                pa = _safe_json(r["pending_action_json"], None)
                if isinstance(pa, dict) and pa.get("id") == proposal_id:
                    pa["status"] = status
                    pa["result"] = result
                    pa["resolved_at"] = now
                    conn.execute(
                        "UPDATE agent_messages SET pending_action_json = ? WHERE id = ?",
                        (json.dumps(pa), r["id"]),
                    )
        return self.get_proposal(proposal_id)


def _safe_json(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback
