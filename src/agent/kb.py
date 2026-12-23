"""SQLite FTS5 knowledge base indexing Playbook articles, Academy lessons, and user Lessons Learned."""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Dict, List

from ..db.database import StudioDatabase
from ..playbook.knowledge import CHECKLIST_ITEMS, KNOWLEDGE_BASE

_ACADEMY_DOCS: List[Dict[str, str]] = [
    {
        "doc_id": "academy:classic_gpt2",
        "source": "academy",
        "title": "Academy Lesson 1 — Classic Transformer (GPT-2 Small, 124M)",
        "body": (
            "Decoder-only autoregressive Transformer with 12 layers, 768 hidden dimension, 12 attention heads "
            "(64 head dim, MHA), learned absolute positional embeddings W_P added to token embeddings W_E, "
            "Pre-LayerNorm, causal masked self-attention scaled by 1/sqrt(d_k), GELU feed-forward network (3072 intermediate), "
            "residual connections, final LayerNorm, and tied LM head over 50,257 BPE tokens (EOS 50,256)."
        ),
    },
    {
        "doc_id": "academy:modern_decoder",
        "source": "academy",
        "title": "Academy Lesson 2 — Modern Decoder (SmolLM2-135M: RoPE, GQA, RMSNorm, SwiGLU)",
        "body": (
            "Modern Llama-style decoder with 30 layers, 576 hidden dimension, 9 query heads sharing 3 KV heads "
            "(3:1 Grouped-Query Attention GQA saving 3x KV cache memory), Rotary Position Embeddings (RoPE) rotating "
            "Q and K pairs in 2D planes so dot products depend on relative distance m-n, RMSNorm (no mean subtraction), "
            "and SwiGLU gated feed-forward network (SiLU(xW_gate) * xW_up)W_down."
        ),
    },
    {
        "doc_id": "academy:t5_encdec",
        "source": "academy",
        "title": "Academy Lesson 3 — Encoder-Decoder Transformer (Flan-T5 Small)",
        "body": (
            "Sequence-to-sequence Transformer with 6 bidirectional encoder layers and 6 causal decoder layers (512 hidden dim). "
            "Uses three distinct attention streams: bidirectional encoder self-attention [S_src x S_src], "
            "causal decoder self-attention [S_tgt x S_tgt], and rectangular cross-attention [S_tgt x S_src] where decoder "
            "queries attend to encoder keys and values. Uses T5 relative position bias buckets, RMSNorm without bias, and GeGLU FFN."
        ),
    },
    {
        "doc_id": "academy:sampling",
        "source": "academy",
        "title": "Sampling Controls — Temperature, Top-K, Top-P, and Logits",
        "body": (
            "Final hidden states project via LM Head to vocabulary logits z. Temperature T scales logits z/T before softmax "
            "(lower T sharpens peaks, higher T flattens distribution). Top-K keeps only the K highest-probability tokens; "
            "Top-P (nucleus sampling) keeps the smallest set of tokens whose cumulative probability reaches P."
        ),
    },
]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_ăâîșțĂÂÎȘȚ]+")


class AgentKB:
    """Zero-bloat FTS5 retrieval over NeuralFoundry's built-in knowledge and user lessons."""

    def __init__(self, db: StudioDatabase) -> None:
        self.db = db
        self._indexed_once = False

    def rebuild_index(self, workspace_id: str = "default") -> int:
        docs: List[tuple[str, str, str, str]] = []

        for article in KNOWLEDGE_BASE:
            body_parts = [
                str(article.get("summary") or ""),
                str(article.get("beginner") or ""),
                str(article.get("advanced") or ""),
                " ".join(str(s) for s in (article.get("fixes") or [])),
                " ".join(str(s) for s in (article.get("signals") or [])),
            ]
            docs.append(
                (
                    f"playbook:{article.get('id', '')}",
                    "playbook",
                    str(article.get("title") or article.get("id") or ""),
                    "\n".join(p for p in body_parts if p).strip(),
                )
            )

        for item in CHECKLIST_ITEMS:
            body = " ".join(
                str(item.get(k) or "")
                for k in ("question", "why", "beginner", "advanced")
            ).strip()
            docs.append(
                (
                    f"checklist:{item.get('id', '')}",
                    "playbook",
                    str(item.get("label") or item.get("id") or ""),
                    body,
                )
            )

        for doc in _ACADEMY_DOCS:
            docs.append((doc["doc_id"], doc["source"], doc["title"], doc["body"]))

        with self.db._get_connection() as conn:
            lesson_rows = conn.execute(
                """
                SELECT id, title, description, category, outcome, document_json
                FROM lessons
                WHERE workspace_id = ? AND archived_at IS NULL
                ORDER BY updated_at DESC
                LIMIT 200
                """,
                (workspace_id,),
            ).fetchall()
            for r in lesson_rows:
                body = f"[{r['category']} | {r['outcome']}] {r['description'] or ''}".strip()
                docs.append((f"lesson:{r['id']}", "lessons", str(r["title"] or ""), body))

        with self.db._lock, self.db._get_connection() as conn:
            conn.execute("DELETE FROM agent_kb_fts")
            conn.executemany(
                "INSERT INTO agent_kb_fts (doc_id, source, title, body) VALUES (?, ?, ?, ?)",
                docs,
            )
        self._indexed_once = True
        return len(docs)

    def ensure_indexed(self, workspace_id: str = "default") -> None:
        if self._indexed_once:
            return
        try:
            with self.db._get_connection() as conn:
                count = conn.execute("SELECT COUNT(*) FROM agent_kb_fts").fetchone()[0]
            if count > 0:
                self._indexed_once = True
                return
        except sqlite3.Error:
            pass
        self.rebuild_index(workspace_id=workspace_id)

    def search(
        self,
        query: str,
        *,
        scope: str = "all",
        workspace_id: str = "default",
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        self.ensure_indexed(workspace_id=workspace_id)
        tokens = _TOKEN_RE.findall(str(query or ""))[:10]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens)

        sql = (
            "SELECT doc_id, source, title, "
            "snippet(agent_kb_fts, 3, '', '', '...', 36) AS snippet, "
            "bm25(agent_kb_fts) AS rank "
            "FROM agent_kb_fts "
            "WHERE agent_kb_fts MATCH ?"
        )
        params: List[Any] = [fts_query]
        if scope in ("playbook", "academy", "lessons"):
            sql += " AND source = ?"
            params.append(scope)
        sql += " ORDER BY rank LIMIT ?"
        params.append(max(1, min(10, int(limit))))

        with self.db._get_connection() as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.Error:
                return []
        return [
            {
                "doc_id": r["doc_id"],
                "source": r["source"],
                "title": r["title"],
                "snippet": r["snippet"],
            }
            for r in rows
        ]
