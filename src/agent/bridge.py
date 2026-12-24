"""Persistent stdio JSON-RPC bridge for Tauri desktop AI Agent (mirrors Academy bridge)."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict

from ..db.database import StudioDatabase
from .orchestrator import AgentOrchestrator
from .runtime import get_agent_runtime

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)


def _write_json(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def main() -> None:
    db = StudioDatabase()
    runtime = get_agent_runtime(db=db)
    orch = AgentOrchestrator(db=db, runtime=runtime)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = str(req.get("action") or "")
            payload = req.get("payload") or {}

            if action == "status":
                _write_json({"id": req_id, "ok": True, "data": runtime.get_status()})
            elif action == "settings_save":
                saved = runtime.save_settings(payload)
                _write_json({"id": req_id, "ok": True, "data": {"settings": saved, "status": runtime.get_status()}})
            elif action == "download_start":
                prog = runtime.downloader.start_download(model_id=payload.get("model_id"))
                _write_json({"id": req_id, "ok": True, "data": prog})
            elif action == "download_cancel":
                runtime.downloader.cancel()
                _write_json({"id": req_id, "ok": True, "data": runtime.downloader.get_progress()})
            elif action == "load":
                status = runtime.load(model_id=payload.get("model_id"))
                _write_json({"id": req_id, "ok": True, "data": status})
            elif action == "unload":
                status = runtime.unload()
                _write_json({"id": req_id, "ok": True, "data": status})
            elif action == "suspend_for_training":
                runtime.suspend_for_training()
                _write_json({"id": req_id, "ok": True, "data": runtime.get_status()})
            elif action == "resume_from_training":
                runtime.resume_from_training()
                _write_json({"id": req_id, "ok": True, "data": runtime.get_status()})
            elif action == "threads_list":
                ws_id = str(payload.get("workspace_id") or "default")
                _write_json({"id": req_id, "ok": True, "data": {"threads": orch.store.list_threads(ws_id)}})
            elif action == "thread_create":
                ws_id = str(payload.get("workspace_id") or "default")
                title = str(payload.get("title") or "New conversation")
                _write_json({"id": req_id, "ok": True, "data": {"thread": orch.store.create_thread(ws_id, title)}})
            elif action == "thread_messages":
                tid = str(payload.get("thread_id") or "")
                _write_json({"id": req_id, "ok": True, "data": {"messages": orch.store.list_messages(tid)}})
            elif action == "thread_delete":
                tid = str(payload.get("thread_id") or "")
                _write_json({"id": req_id, "ok": True, "data": {"deleted": orch.store.delete_thread(tid)}})
            elif action == "chat_stream":
                final_payload: Dict[str, Any] = {}
                for evt in orch.stream_turn(
                    user_message=str(payload.get("message") or ""),
                    thread_id=payload.get("thread_id"),
                    workspace_id=str(payload.get("workspace_id") or "default"),
                    page_context=payload.get("page_context"),
                ):
                    _write_json({"id": req_id, "stream": True, "event": evt})
                    if evt.get("type") in ("done", "error"):
                        final_payload = evt
                _write_json({"id": req_id, "ok": True, "data": final_payload})
            elif action == "action_confirm":
                pid = str(payload.get("proposal_id") or "")
                ws_id = str(payload.get("workspace_id") or "default")

                def _emit_action_progress(evt: Dict[str, Any]) -> None:
                    _write_json(
                        {
                            "id": req_id,
                            "stream": True,
                            "event": {
                                "type": "action_progress",
                                "proposal_id": pid,
                                **evt,
                            },
                        }
                    )

                res = orch.executor.confirm_proposal(pid, workspace_id=ws_id, on_progress=_emit_action_progress)
                _write_json({"id": req_id, "ok": True, "data": res})
            elif action == "action_reject":
                pid = str(payload.get("proposal_id") or "")
                res = orch.executor.reject_proposal(pid)
                _write_json({"id": req_id, "ok": True, "data": res})
            elif action == "shutdown":
                runtime.unload()
                _write_json({"id": req_id, "ok": True, "data": {"stopped": True}})
                break
            else:
                _write_json({"id": req_id, "ok": False, "error": f"Unknown agent action: {action}"})
        except Exception as exc:
            _write_json({"id": req_id, "ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
