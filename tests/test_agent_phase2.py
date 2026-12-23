"""Phase 2 tests: FTS5 KB, 8 global tools, confirmation gate, and streaming orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.agent.kb import AgentKB
from src.agent.orchestrator import AgentOrchestrator
from src.agent.runtime import AgentRuntime
from src.agent.store import AgentStore
from src.agent.tools import TOOL_DEFINITIONS, AgentToolExecutor
from src.db.database import StudioDatabase


def _make_db(tmp_path: Path) -> StudioDatabase:
    return StudioDatabase(
        db_path=tmp_path / "studio.db",
        secret_key_path=tmp_path / ".secrets.key",
    )


def test_kb_fts5_indexes_playbook_academy_and_handles_special_chars(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    kb = AgentKB(db)
    count = kb.rebuild_index()
    assert count >= 15

    hits = kb.search("SwiGLU RoPE GQA", scope="academy")
    assert len(hits) >= 1
    assert any("modern_decoder" in h["doc_id"] for h in hits)

    # Special FTS5 syntax chars must never raise sqlite3.OperationalError
    weird = kb.search('loss: "spike" (nan*) --- ???', scope="all")
    assert isinstance(weird, list)


def test_tools_and_code_enforced_confirmation_gate(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    store = AgentStore(db)
    kb = AgentKB(db)
    exec_ = AgentToolExecutor(db, store, kb)
    thread = store.create_thread("default", "Tool test")

    assert len(TOOL_DEFINITIONS) == 9
    ui_events: List[Dict[str, Any]] = []
    proposals: List[Dict[str, Any]] = []

    # 1. Create a dummy run so inspect + diagnose work against real SQLite data
    db.create_run("run_test_1", "Smoke Run", current_phase="pretrain", config={"lr": 3e-4, "batch_size": 8})

    insp = exec_.execute(
        "inspect_workspace",
        {"target": "runs"},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={"route": "/runs"},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert any(r["id"] == "run_test_1" for r in insp["runs"])

    diag = exec_.execute(
        "diagnose_training",
        {"run_id": "run_test_1"},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert diag["run_id"] == "run_test_1"
    assert "recommendations" in diag

    # 2. Safe UI draft tools emit ui_action
    exec_.execute(
        "edit_studio_draft",
        {"operation": "add_block", "block_type": "SwiGLU", "config": {"hidden_size": 2048}},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    exec_.execute(
        "configure_training_draft",
        {"lr": 0.0003, "batch_size": 8},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert [e["type"] for e in ui_events] == ["edit_studio_draft", "configure_training_draft"]

    # 3. save_lesson persists to SQLite lessons table and refreshes KB
    saved_lesson = exec_.execute(
        "save_lesson",
        {"title": "RTX 3060 OOM note", "summary": "Use grad_accum=4 with seq_len=512 on 6 GB VRAM."},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert saved_lesson["ok"] is True
    lesson_hits = kb.search("grad_accum seq_len", scope="lessons")
    assert len(lesson_hits) >= 1

    # 4. Destructive delete_run goes through propose_action and MUST NOT delete until confirmed
    prop_res = exec_.execute(
        "propose_action",
        {"action": "delete_run", "params": {"run_id": "run_test_1"}, "reason": "Cleanup smoke run"},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert prop_res["status"] == "pending_confirmation"
    assert db.get_run("run_test_1") is not None  # Still exists before confirmation!

    # Now user confirms
    confirmed = exec_.confirm_proposal(proposals[0]["id"])
    assert confirmed["proposal"]["status"] == "confirmed"
    assert db.get_run("run_test_1") is None  # Deleted ONLY after explicit confirm!


class _FakeRuntime(AgentRuntime):
    def __init__(self, db: StudioDatabase) -> None:
        super().__init__(db=db)
        self.round = 0

    def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 120.0,
    ) -> Iterator[Dict[str, Any]]:
        self.round += 1
        if self.round == 1:
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_nav_1",
                                    "function": {
                                        "name": "navigate_ui",
                                        "arguments": '{"route": "/academy", "academy_lesson": "t5_encdec"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        else:
            yield {"choices": [{"delta": {"content": "Opened "}}]}
            yield {"choices": [{"delta": {"content": "Flan-T5 Academy."}}]}


def test_orchestrator_streams_tool_turn_and_persists(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    rt = _FakeRuntime(db)
    orch = AgentOrchestrator(db=db, runtime=rt)

    events = list(
        orch.stream_turn(
            user_message="Open the T5 lesson in Academy",
            workspace_id="default",
            page_context={"route": "/"},
        )
    )
    types = [e["type"] for e in events]
    assert types == ["thread", "tool_start", "ui_action", "tool_result", "delta", "done"]
    done_evt = events[-1]
    assert done_evt["message"]["content"] == "Opened Flan-T5 Academy."
    assert len(done_evt["message"]["tool_calls"]) == 1

    # Persisted in studio.db
    threads = orch.store.list_threads("default")
    assert len(threads) == 1
    msgs = orch.store.list_messages(threads[0]["id"])
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"


def test_hardware_inspect_create_architecture_and_save_network(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLMMAKER_DATA_DIR", str(tmp_path))
    db = _make_db(tmp_path)
    store = AgentStore(db)
    kb = AgentKB(db)
    exec_ = AgentToolExecutor(db, store, kb)
    # Point NetworkRegistry at tmp_path so tests never touch repo networks/
    exec_.network_reg.registry_dir = tmp_path / "networks"
    exec_.network_reg.registry_dir.mkdir(parents=True, exist_ok=True)
    thread = store.create_thread("default", "Hardware & arch test")

    ui_events: List[Dict[str, Any]] = []
    proposals: List[Dict[str, Any]] = []

    hw_res = exec_.execute(
        "inspect_workspace",
        {"target": "hardware"},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert isinstance(hw_res["hardware"], dict)
    assert hw_res["hardware"].get("device_name") or hw_res["hardware"].get("is_available") is True
    assert "training_capacity_estimates" in hw_res
    assert len(hw_res["training_capacity_estimates"]["tiers"]) == 5

    arch_res = exec_.execute(
        "edit_studio_draft",
        {
            "operation": "create_architecture",
            "config": {"name": "TinyTest-25M", "target_params": "25M"},
        },
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert arch_res["ok"] is True
    assert 22_000_000 <= arch_res["exact_parameters"] <= 28_000_000
    assert arch_res["training_vram_mb_standard"] > 0

    # Saving a model now executes directly with ZERO confirmation needed (both via edit_studio_draft and propose_action)
    save_res = exec_.execute(
        "edit_studio_draft",
        {
            "operation": "save_network",
            "config": {"name": "TinyTest-25M", "d_model": 768, "n_layers": 12},
        },
        thread_id=thread["id"],
        workspace_id="default",
        page_context={"studio": {"config": {"d_model": 768, "n_layers": 12, "n_q": 12, "n_kv": 4, "d_ff": 2048}}},
        emit_ui_action=ui_events.append,
        emit_proposal=proposals.append,
    )
    assert proposals == []  # No confirmation required to save a model!
    assert save_res["saved"] is True
    saved_net = exec_.network_reg.get_network(save_res["network_id"])
    assert saved_net is not None and saved_net["name"] == "TinyTest-25M"
    assert saved_net["d_model"] == 768 and saved_net["n_layers"] == 12


class _LoopingAndReasoningRuntime(AgentRuntime):
    def __init__(self, db: StudioDatabase, mode: str) -> None:
        super().__init__(db=db)
        self.mode = mode
        self.calls = 0

    def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 120.0,
    ) -> Iterator[Dict[str, Any]]:
        self.calls += 1
        if self.mode == "reasoning_only":
            yield {"choices": [{"delta": {"reasoning_content": "thinking very hard..."}}]}
            return
        if tools is not None:
            # Always try to call inspect_workspace(hardware) repeatedly
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": f"call_hw_{self.calls}",
                                    "function": {"name": "inspect_workspace", "arguments": '{"target": "hardware"}'},
                                }
                            ]
                        }
                    }
                ]
            }
        else:
            yield {"choices": [{"delta": {"content": "Final synthesized hardware answer."}}]}


def test_orchestrator_never_returns_done_or_empty_bubble(tmp_path: Path) -> None:
    db = _make_db(tmp_path)

    # 1. Looping tool caller gets deduplicated + guaranteed final synthesis (tools=None)
    orch1 = AgentOrchestrator(db=db, runtime=_LoopingAndReasoningRuntime(db, "loop"))
    events1 = list(orch1.stream_turn(user_message="What are my specs?", workspace_id="default"))
    done1 = [e for e in events1 if e["type"] == "done"][-1]
    assert done1["message"]["content"] == "Final synthesized hardware answer."
    # Hardware inspect should only execute ONCE thanks to dedup!
    assert sum(1 for e in events1 if e["type"] == "tool_start") == 1

    # 2. Reasoning-only endpoint never returns an empty bubble
    orch2 = AgentOrchestrator(db=db, runtime=_LoopingAndReasoningRuntime(db, "reasoning_only"))
    events2 = list(orch2.stream_turn(user_message="Why isn't it listed?", workspace_id="default"))
    done2 = [e for e in events2 if e["type"] == "done"][-1]
    assert len(done2["message"]["content"]) > 30
    assert "reasoning" in done2["message"]["content"].lower()


class _BatchedProposalRuntime(AgentRuntime):
    def __init__(self, db: StudioDatabase) -> None:
        super().__init__(db=db)

    def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 120.0,
    ) -> Iterator[Dict[str, Any]]:
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {
                                    "name": "edit_studio_draft",
                                    "arguments": '{"operation":"create_architecture","config":{"name":"50M_LM","target_params":"50M"}}',
                                },
                            },
                            {
                                "index": 1,
                                "id": "c2",
                                "function": {
                                    "name": "propose_action",
                                    "arguments": '{"action":"download_hf_dataset","params":{"repo_id":"roneneldan/TinyStories"},"reason":"Download TinyStories"}',
                                },
                            },
                            {
                                "index": 2,
                                "id": "c3",
                                "function": {
                                    "name": "navigate_ui",
                                    "arguments": '{"route":"/training"}',
                                },
                            },
                            {
                                "index": 3,
                                "id": "c4",
                                "function": {
                                    "name": "configure_training_draft",
                                    "arguments": '{"network_id":"50m_lm","lr":0.0003,"batch_size":4}',
                                },
                            },
                        ]
                    }
                }
            ]
        }


def test_orchestrator_pauses_at_proposal_before_navigating_to_training(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    orch = AgentOrchestrator(db=db, runtime=_BatchedProposalRuntime(db))
    events = list(orch.stream_turn(user_message="Build 50M, save, then load into training", workspace_id="default"))

    started_tools = [e["name"] for e in events if e["type"] == "tool_start"]
    ui_types = [e["action"]["type"] for e in events if e["type"] == "ui_action"]

    # Must execute create_architecture + propose_action and STOP before navigate_ui / configure_training_draft!
    assert started_tools == ["edit_studio_draft", "propose_action"]
    assert ui_types == ["edit_studio_draft"]
    assert any(e["type"] == "proposal" for e in events)


class _PrematureTextWithToolRuntime(AgentRuntime):
    def __init__(self, db: StudioDatabase) -> None:
        super().__init__(db=db)
        self.round = 0

    def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 120.0,
    ) -> Iterator[Dict[str, Any]]:
        self.round += 1
        if self.round == 1:
            # Simulates a model narrating "All done!" BEFORE calling a tool
            yield {"choices": [{"delta": {"content": "All done! Cleaned and tokenized!"}}]}
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_prop_1",
                                    "function": {
                                        "name": "propose_action",
                                        "arguments": '{"action":"download_hf_dataset","params":{"repo_id":"roneneldan/TinyStories","max_rows":100},"reason":"Download TinyStories"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        elif tools is None:
            yield {
                "choices": [
                    {
                        "delta": {
                            "content": "TinyStories has clean short English stories; accept below to download 100 rows."
                        }
                    }
                ]
            }


def test_no_text_emitted_before_running_command_or_proposal_finishes(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    orch = AgentOrchestrator(db=db, runtime=_PrematureTextWithToolRuntime(db))
    events = list(orch.stream_turn(user_message="Download and clean TinyStories", workspace_id="default"))

    # Speculative pre-tool text must NEVER leak before tool_start/proposal; only post-tool explanation is emitted!
    types = [e["type"] for e in events]
    assert types.index("proposal") < types.index("delta")
    done = [e for e in events if e["type"] == "done"][-1]
    assert "Cleaned and tokenized" not in done["message"]["content"]
    assert "TinyStories" in done["message"]["content"]


def test_prismml_presets_and_hf_dataset_pipeline(tmp_path: Path, monkeypatch) -> None:
    from src.agent import config as agent_cfg
    from src.agent import hf_datasets

    monkeypatch.setenv("LLMMAKER_DATA_DIR", str(tmp_path))

    # 1. PrismML presets use isolated llama-prism runtime dir
    p9 = agent_cfg.get_preset("ternary-bonsai-2-9b")
    p27 = agent_cfg.get_preset("ternary-bonsai-2.5-27b")
    assert p9.runtime_flavor == "prism"
    assert p27.runtime_flavor == "prism"
    assert agent_cfg.agent_runtime_dir("prism").name == "llama-prism"
    assert agent_cfg.agent_runtime_dir("upstream").name == "llama"
    assert "PrismML-Eng/llama.cpp" in agent_cfg.platform_llama_archive_url("prism")

    # 2. Mock HF HTTP endpoints and verify download -> clean -> tokenize through real DatasetManager & worker ops
    def fake_get_json(url: str, timeout: float = 20.0):
        if "api/datasets?" in url:
            return [
                {
                    "id": "demo/stories",
                    "downloads": 5000,
                    "likes": 42,
                    "description": "Clean English short stories for pretraining.",
                    "tags": ["language:en"],
                    "gated": False,
                    "private": False,
                }
            ]
        if "/splits?" in url:
            return {"splits": [{"config": "default", "split": "train"}]}
        if "/rows?" in url:
            sample_rows = [
                {
                    "row": {
                        "text": f"Once upon a time in story number {i}, a young engineer trained a small language model on clean text data and evaluated validation perplexity carefully."
                    }
                }
                for i in range(60)
            ]
            return {
                "features": [{"feature_idx": 0, "name": "text", "type": {"dtype": "string", "_type": "Value"}}],
                "num_rows_total": 60,
                "rows": sample_rows,
            }
        return {}

    monkeypatch.setattr(hf_datasets, "_http_get_json", fake_get_json)

    db = _make_db(tmp_path)
    store = AgentStore(db)
    kb = AgentKB(db)
    exec_ = AgentToolExecutor(db, store, kb)
    exec_.dataset_mgr.upload_dir = tmp_path / "data" / "uploads"
    exec_.dataset_mgr.upload_dir.mkdir(parents=True, exist_ok=True)
    thread = store.create_thread("default", "HF dataset test")

    # Search
    search_res = exec_.execute(
        "search_hf_datasets",
        {"query": "stories", "limit": 3},
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=lambda _: None,
        emit_proposal=lambda _: None,
    )
    assert search_res["ok"] is True
    assert search_res["results"][0]["repo_id"] == "demo/stories"

    # Propose + confirm download
    props: List[Dict[str, Any]] = []
    exec_.execute(
        "propose_action",
        {
            "action": "download_hf_dataset",
            "params": {"repo_id": "demo/stories", "max_rows": 60},
            "reason": "Download demo/stories",
        },
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=lambda _: None,
        emit_proposal=props.append,
    )
    dl = exec_.confirm_proposal(props[-1]["id"])
    assert dl["proposal"]["status"] == "confirmed"
    assert dl["result"]["downloaded"] is True
    assert dl["ui_action"]["action"] == "dataset_updated"
    ds_id = dl["result"]["dataset_id"]

    # Propose + confirm clean
    exec_.execute(
        "propose_action",
        {
            "action": "clean_dataset",
            "params": {"dataset_id": ds_id, "language": False},
            "reason": "Clean dataset",
        },
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=lambda _: None,
        emit_proposal=props.append,
    )
    cl = exec_.confirm_proposal(props[-1]["id"])
    assert cl["proposal"]["status"] == "confirmed"
    assert cl["result"]["cleaned"] is True
    clean_id = cl["result"]["dataset_id"]

    # Propose + confirm tokenize
    exec_.execute(
        "propose_action",
        {
            "action": "tokenize_dataset",
            "params": {"dataset_id": clean_id},
            "reason": "Tokenize cleaned dataset",
        },
        thread_id=thread["id"],
        workspace_id="default",
        page_context={},
        emit_ui_action=lambda _: None,
        emit_proposal=props.append,
    )
    tk = exec_.confirm_proposal(props[-1]["id"])
    assert tk["proposal"]["status"] == "confirmed"
    assert tk["result"]["tokenized"] is True
    assert tk["result"]["token_count"] > 0


