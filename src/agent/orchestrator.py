"""Streaming multi-turn tool-calling orchestrator for the NeuralFoundry AI Agent."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Iterator, List, Optional

from ..db.database import StudioDatabase
from .kb import AgentKB
from .runtime import AgentNotReadyError, AgentRuntime, AgentSuspendedError
from .store import AgentStore
from .tools import TOOL_DEFINITIONS, AgentToolExecutor

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 6
MAX_HISTORY_MESSAGES = 14
MAX_TOOL_RESULT_CHARS = 3500

BASE_SYSTEM_PROMPT = (
    "You are NeuralFoundry's local AI Assistant running directly on the user's workstation.\n"
    "You combine three roles: (1) ML Tutor (tied into Academy), (2) Training & Experiment Diagnostician "
    "(backed by the deterministic Training Playbook), and (3) Safe App Copilot.\n"
    "Strict Rules:\n"
    "1. Call tools ONLY when live workspace data, diagnostics, dataset research, web search, navigation, draft edits, saving lessons, or actions are needed.\n"
    "2. For pure ML concept questions you already know well, answer directly without calling tools. If you do not know something, need recent papers/models/benchmarks, or are unsure about external facts, call `web_search(query=...)`.\n"
    "3. NEVER fabricate metrics, hardware specs, parameter math, or claim an action/command finished before its tool result returns ok=true.\n"
    "4. NEVER write commentary or claim completion while calling tools — wait until every command finishes.\n"
    "5. To check GPU specs or max trainable parameters, call `inspect_workspace(target='hardware')` ONCE — it returns deterministic MemoryEstimator numbers. Do NOT calculate transformer params by hand.\n"
    "6. To design or build a model architecture in Network Studio, call `inspect_workspace(target='components')` when asked for the most modern architecture so you use NeuralFoundry's real 103-component catalog (e.g. `architecture_style='hybrid_ssm'` for 3:1 Gated SSM + GQA + SwiGLU + QK-Norm, `'moe'` for Sparse MoE + GQA + QK-Norm, `'transformer_pp'` for RoPE + GQA + QK-Norm + LocalConv + SwiGLU + ResidualScale, or `'llama'` for stock llama.cpp GGUF export). Call `edit_studio_draft(operation='create_architecture', config={'name': ..., 'target_params': '50M', 'architecture_style': ...})` ONCE, then `edit_studio_draft(operation='save_network', config={'name': ...})` directly (no confirmation required to save a model).\n"
    "7. For online datasets: call `search_hf_datasets(query=...)` to research verified Hugging Face text datasets. Explain the top verified options clearly (downloads, row count, columns, sample content, why it fits) and propose downloading the best one via `propose_action(action='download_hf_dataset', params={'repo_id': ..., 'config': ..., 'split': ..., 'max_rows': 2000})`. After download finishes, propose `clean_dataset`, and after cleaning (or whenever the user asks to tokenize any dataset), propose `tokenize_dataset` with the exact `dataset_id`.\n"
    "8. Destructive, download, or heavy actions (start/stop training, queue pipeline, download_hf_dataset, clean_dataset, tokenize_dataset, delete run/dataset/model) "
    "MUST go through `propose_action` with exact structured `params`. Never claim they already executed.\n"
    "9. Always match the user's language (English or Romanian; ML terms may remain in English). Be concise and direct."
)

_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


class AgentOrchestrator:
    """Runs streaming chat + tool-calling turns and persists conversations in studio.db."""

    def __init__(
        self,
        db: StudioDatabase,
        runtime: AgentRuntime,
        *,
        worker_mgr: Optional[Any] = None,
    ) -> None:
        self.db = db
        self.runtime = runtime
        self.store = AgentStore(db)
        self.kb = AgentKB(db)
        self.executor = AgentToolExecutor(db, self.store, self.kb, worker_mgr=worker_mgr)

    def stream_turn(
        self,
        *,
        user_message: str,
        thread_id: Optional[str] = None,
        workspace_id: str = "default",
        page_context: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        text = str(user_message or "").strip()
        if not text:
            yield {"type": "error", "error": "Message cannot be empty."}
            return

        ctx = page_context if isinstance(page_context, dict) else {}
        thread = self.store.get_thread(thread_id) if thread_id else None
        if thread is None:
            title = text[:64] + ("..." if len(text) > 64 else "")
            thread = self.store.create_thread(workspace_id=workspace_id, title=title)
        elif thread["title"] == "New conversation":
            title = text[:64] + ("..." if len(text) > 64 else "")
            self.store.update_thread_title(thread["id"], title)
            thread["title"] = title

        tid = thread["id"]
        yield {"type": "thread", "thread": thread}

        # Persist user message first so it is never lost on runtime errors
        self.store.append_message(tid, "user", text, meta={"route": ctx.get("route")})

        # Build LLM messages from recent history
        history = self.store.list_messages(tid, limit=MAX_HISTORY_MESSAGES)
        system_prompt = _build_system_prompt(ctx, workspace_id)
        llm_messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in history:
            if m["role"] in ("user", "assistant") and m["content"]:
                llm_messages.append({"role": m["role"], "content": m["content"]})

        executed_tools: List[Dict[str, Any]] = []
        pending_proposals: List[Dict[str, Any]] = []
        final_text_parts: List[str] = []
        seen_calls: set[str] = set()
        saw_reasoning_only = False

        try:
            exhausted_tool_rounds = False
            for round_idx in range(MAX_TOOL_ROUNDS):
                if pending_proposals:
                    break
                round_text_parts: List[str] = []
                round_reasoning_parts: List[str] = []
                tool_call_acc: Dict[int, Dict[str, Any]] = {}

                for chunk in self.runtime.stream_chat_completion(llm_messages, tools=TOOL_DEFINITIONS):
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    piece = delta.get("content")
                    if piece:
                        # Buffer text until the round completes so no text is shown before
                        # any tool call in this round has actually run and finished.
                        round_text_parts.append(piece)

                    r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if r_piece:
                        round_reasoning_parts.append(str(r_piece))

                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        slot = tool_call_acc.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{round_idx}_{idx}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]

                round_text = _strip_think_tags("".join(round_text_parts))
                if not tool_call_acc:
                    if round_text:
                        final_text_parts.append(round_text)
                        yield {"type": "delta", "text": round_text}
                    elif round_reasoning_parts:
                        saw_reasoning_only = True
                    break

                if round_idx == MAX_TOOL_ROUNDS - 1:
                    exhausted_tool_rounds = True

                ordered_calls = [tool_call_acc[i] for i in sorted(tool_call_acc.keys())]
                llm_messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": ordered_calls,
                    }
                )

                for tc in ordered_calls:
                    fn_name = tc["function"]["name"].strip()
                    if pending_proposals:
                        # Pause immediately after a confirmation-gated proposal so downstream steps
                        # (e.g. navigating to Training after saving a network) wait for user confirmation.
                        llm_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": fn_name,
                                "content": json.dumps(
                                    {
                                        "deferred": True,
                                        "note": "Deferred until the user confirms the pending action above.",
                                    }
                                ),
                            }
                        )
                        continue
                    raw_args = tc["function"]["arguments"].strip() or "{}"
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}

                    call_sig = f"{fn_name}:{json.dumps(parsed_args, sort_keys=True, ensure_ascii=False)}"
                    if call_sig in seen_calls:
                        llm_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": fn_name,
                                "content": json.dumps(
                                    {
                                        "note": "Already executed with identical arguments earlier in this turn. "
                                        "Do NOT call this tool again; answer the user now using the results above."
                                    }
                                ),
                            }
                        )
                        continue
                    seen_calls.add(call_sig)

                    yield {"type": "tool_start", "name": fn_name, "args": parsed_args}

                    queued_ui: List[Dict[str, Any]] = []
                    queued_props: List[Dict[str, Any]] = []

                    try:
                        result = self.executor.execute(
                            fn_name,
                            parsed_args,
                            thread_id=tid,
                            workspace_id=workspace_id,
                            page_context=ctx,
                            emit_ui_action=queued_ui.append,
                            emit_proposal=queued_props.append,
                        )
                    except Exception as exc:
                        logger.warning("Agent tool %s failed: %s", fn_name, exc)
                        result = {"ok": False, "error": str(exc)}

                    for ui_act in queued_ui:
                        yield {"type": "ui_action", "action": ui_act}
                    for prop in queued_props:
                        pending_proposals.append(prop)
                        yield {"type": "proposal", "proposal": prop}

                    summary_rec = {
                        "name": fn_name,
                        "args": parsed_args,
                        "ok": bool(result.get("ok", True)) if isinstance(result, dict) else True,
                    }
                    executed_tools.append(summary_rec)
                    yield {"type": "tool_result", "name": fn_name, "ok": summary_rec["ok"]}

                    serialized = json.dumps(result, ensure_ascii=False, default=str)
                    if len(serialized) > MAX_TOOL_RESULT_CHARS:
                        serialized = serialized[:MAX_TOOL_RESULT_CHARS] + "...(truncated)"
                    llm_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": fn_name,
                            "content": serialized,
                        }
                    )

            # Guarantee a final text answer whenever tools ran and the model hasn't answered yet.
            # When a confirmation proposal is pending, still give a clear explanation of what the
            # completed research/prep tools found and why this action is proposed — never claiming it ran yet.
            if pending_proposals:
                prop = pending_proposals[-1]
                llm_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Using ONLY the completed tool results above, briefly explain what you found "
                            f"(for datasets: repo name, downloads/rows, what it contains, and why you recommend it) "
                            f"and what `{prop['action']}` will do once the user clicks Accept. "
                            f"Do NOT claim `{prop['action']}` has already run. No more tool calls."
                        ),
                    }
                )
                synth_parts: List[str] = []
                for chunk in self.runtime.stream_chat_completion(llm_messages, tools=None):
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        synth_parts.append(piece)
                        yield {"type": "delta", "text": piece}
                synth_text = _strip_think_tags("".join(synth_parts))
                if synth_text:
                    final_text_parts = [synth_text]
            elif exhausted_tool_rounds or (executed_tools and not final_text_parts):
                llm_messages.append(
                    {
                        "role": "user",
                        "content": "Using only the tool results above, give a concise, direct final answer now (no more tool calls).",
                    }
                )
                synth_parts = []
                for chunk in self.runtime.stream_chat_completion(llm_messages, tools=None):
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        synth_parts.append(piece)
                        yield {"type": "delta", "text": piece}
                synth_text = _strip_think_tags("".join(synth_parts))
                if synth_text:
                    final_text_parts.append(synth_text)

            final_text = "\n\n".join(p.strip() for p in final_text_parts if p.strip()).strip()
            if not final_text and pending_proposals:
                prop = pending_proposals[-1]
                final_text = f"Review and accept `{prop['action']}` below to run it."
            elif not final_text and saw_reasoning_only:
                final_text = (
                    "The connected model spent its entire token budget on internal reasoning without emitting a final reply. "
                    "Switch to the built-in Qwen3.5 4B preset (which runs with thinking disabled for fast replies) or disable reasoning on your custom endpoint."
                )
            elif not final_text and executed_tools:
                final_text = "Completed the requested workspace check, but the model returned no summary text. Please retry or check your model endpoint."
            elif not final_text:
                final_text = "The model returned an empty response. Check that your local endpoint is running and has reasoning/max_tokens configured properly."

            saved_msg = self.store.append_message(
                tid,
                "assistant",
                final_text,
                tool_calls=executed_tools,
                pending_action=pending_proposals[-1] if pending_proposals else None,
            )
            yield {"type": "done", "thread_id": tid, "message": saved_msg}

        except (AgentSuspendedError, AgentNotReadyError) as exc:
            yield {"type": "error", "code": type(exc).__name__, "error": str(exc)}
        except Exception as exc:
            logger.exception("Agent orchestrator turn failed")
            yield {"type": "error", "code": "AgentError", "error": str(exc)}


def _strip_think_tags(text: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", text or "")
    # If an unclosed <think> block leaked, strip from <think> onward
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


def _build_system_prompt(page_context: Dict[str, Any], workspace_id: str) -> str:
    if not page_context:
        return BASE_SYSTEM_PROMPT
    compact = json.dumps(page_context, ensure_ascii=False, default=str)
    if len(compact) > 1200:
        compact = compact[:1200] + "..."
    return (
        f"{BASE_SYSTEM_PROMPT}\n\n"
        f"Active workspace: {workspace_id}\n"
        f"Current UI screen context (live snapshot): {compact}"
    )
