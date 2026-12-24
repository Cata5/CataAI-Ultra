"""Hugging Face dataset search (verified text splits + previews) and bounded download."""

from __future__ import annotations

import json
import logging
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..datasets.manager import DatasetManager

logger = logging.getLogger(__name__)

_USER_AGENT = "NeuralFoundry-Agent/0.2"
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?$")
_MAX_DIRECT_FILE_BYTES = 50 * 1024 * 1024  # 50 MB safety cap for direct file download
_DEFAULT_MAX_ROWS = 2000
_HARD_MAX_ROWS = 20000

_NON_TEXT_TAGS = (
    "modality:audio",
    "modality:image",
    "modality:video",
    "modality:3d",
    "task_categories:automatic-speech-recognition",
    "task_categories:text-to-speech",
    "task_categories:audio-classification",
    "task_categories:image-classification",
    "task_categories:object-detection",
    "task_categories:image-to-text",
    "task_categories:text-to-image",
)
_NON_TEXT_NAME_HINTS = ("speech", "tts", "audio", "voice", "whisper", "asr", "piper", "image", "video")


def _http_get_json(url: str, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _validate_repo_id(repo_id: str) -> str:
    cleaned = str(repo_id or "").strip()
    if not cleaned or ".." in cleaned or not _REPO_ID_RE.match(cleaned):
        raise ValueError(f"Invalid Hugging Face dataset repo_id: '{repo_id}'")
    return cleaned


def _fetch_splits(repo_id: str) -> List[Dict[str, str]]:
    url = f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(repo_id, safe='')}"
    try:
        data = _http_get_json(url, timeout=10.0)
        raw = data.get("splits") if isinstance(data, dict) else None
        if isinstance(raw, list):
            return [
                {"config": str(s.get("config") or "default"), "split": str(s.get("split") or "train")}
                for s in raw
                if isinstance(s, dict)
            ]
    except Exception as exc:
        logger.debug("HF splits lookup failed for %s: %s", repo_id, exc)
    return []


def _probe_sample_row(repo_id: str, config: str, split: str) -> Dict[str, Any]:
    """Fetch 1 row to verify text columns exist and grab a short preview for the assistant."""
    qs = urllib.parse.urlencode(
        {"dataset": repo_id, "config": config, "split": split, "offset": "0", "length": "1"}
    )
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    data = _http_get_json(url, timeout=10.0)
    if not isinstance(data, dict):
        return {}
    features = data.get("features") or []
    text_cols: List[str] = []
    for feat in features:
        if not isinstance(feat, dict):
            continue
        ftype = feat.get("type") or {}
        if isinstance(ftype, dict) and ftype.get("dtype") == "string":
            name = str(feat.get("name") or "").strip()
            if name:
                text_cols.append(name)
    rows = data.get("rows") or []
    snippet = ""
    if rows and isinstance(rows[0], dict):
        row_obj = rows[0].get("row")
        if isinstance(row_obj, dict):
            for col in text_cols or list(row_obj.keys()):
                val = row_obj.get(col)
                if isinstance(val, str) and val.strip():
                    clean = " ".join(val.strip().split())
                    snippet = clean[:180] + ("..." if len(clean) > 180 else "")
                    break
    return {
        "text_columns": text_cols[:6],
        "num_rows": data.get("num_rows_total"),
        "sample_snippet": snippet,
    }


def _probe_candidate(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    repo_id = str(item.get("id") or "").strip()
    if not repo_id:
        return None
    splits = _fetch_splits(repo_id)
    if not splits:
        return None
    preferred = next((s for s in splits if s["split"] == "train"), splits[0])
    try:
        probe = _probe_sample_row(repo_id, preferred["config"], preferred["split"])
    except Exception:
        return None
    if not probe.get("text_columns"):
        return None

    tags = [
        t
        for t in (item.get("tags") or [])
        if isinstance(t, str)
        and any(t.startswith(p) for p in ("language:", "task_categories:", "size_categories:", "license:"))
    ][:6]
    desc = str(item.get("description") or "").strip().replace("\r\n", " ").replace("\n", " ")
    if len(desc) > 220:
        desc = desc[:217] + "..."
    return {
        "repo_id": repo_id,
        "downloads": int(item.get("downloads") or 0),
        "likes": int(item.get("likes") or 0),
        "description": desc,
        "tags": tags,
        "default_config": preferred["config"],
        "default_split": preferred["split"],
        "splits": splits[:4],
        "text_columns": probe["text_columns"],
        "num_rows": probe.get("num_rows"),
        "sample_snippet": probe.get("sample_snippet") or "",
        "verified_downloadable": True,
    }


def _is_non_text_repo(item: Dict[str, Any]) -> bool:
    tags = [str(t).lower() for t in (item.get("tags") or [])]
    if any(bad in tags for bad in _NON_TEXT_TAGS):
        return True
    repo_low = str(item.get("id") or "").lower()
    if any(hint in repo_low for hint in _NON_TEXT_NAME_HINTS) and "modality:text" not in tags:
        return True
    return False


def search_hf_datasets(query: str, *, limit: int = 5) -> Dict[str, Any]:
    """Search public non-gated text datasets on Hugging Face Hub and verify downloadable splits + previews."""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "Search query cannot be empty."}
    capped_limit = max(1, min(8, int(limit or 5)))
    params = urllib.parse.urlencode(
        {"search": q, "sort": "downloads", "direction": "-1", "limit": "20"}
    )
    url = f"https://huggingface.co/api/datasets?{params}"
    try:
        raw_items = _http_get_json(url, timeout=15.0)
    except Exception as exc:
        return {"ok": False, "error": f"Hugging Face search failed: {exc}"}

    if not isinstance(raw_items, list):
        return {"ok": True, "query": q, "results": [], "count": 0}

    candidates = [
        item
        for item in raw_items
        if isinstance(item, dict)
        and not (item.get("private") or item.get("disabled") or item.get("gated"))
        and not _is_non_text_repo(item)
    ][:10]

    verified: List[Dict[str, Any]] = []
    if candidates:
        with ThreadPoolExecutor(max_workers=min(6, len(candidates))) as pool:
            for probed in pool.map(_probe_candidate, candidates):
                if probed is not None:
                    verified.append(probed)
                    if len(verified) >= capped_limit:
                        break

    return {
        "ok": True,
        "query": q,
        "results": verified,
        "count": len(verified),
        "note": (
            "All listed datasets are verified public text datasets with live splits and sample previews. "
            "Always explain what the top options offer (rows, columns, sample content, downloads) before proposing a download."
        ),
    }


def download_hf_dataset(
    repo_id: str,
    *,
    dataset_mgr: DatasetManager,
    config: Optional[str] = None,
    split: Optional[str] = None,
    max_rows: int = _DEFAULT_MAX_ROWS,
    name: Optional[str] = None,
    workspace_id: str = "default",
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Download a bounded public Hugging Face dataset into uploads_dir() and register it."""
    def _emit(phase: str, current: int, total: Optional[int], message: str, pct: Optional[float] = None) -> None:
        if on_progress is None:
            return
        if pct is None and total and total > 0:
            pct = min(100.0, max(0.0, (current / total) * 100.0))
        try:
            on_progress(
                {
                    "phase": phase,
                    "current": int(current),
                    "total": int(total) if total is not None else None,
                    "pct": round(float(pct), 1) if pct is not None else 0.0,
                    "message": message,
                }
            )
        except Exception:
            pass

    repo = _validate_repo_id(repo_id)
    target_rows = max(50, min(_HARD_MAX_ROWS, int(max_rows or _DEFAULT_MAX_ROWS)))
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or repo).strip().lower()).strip("_")[:48] or "hf_dataset"

    _emit("preparing", 0, target_rows, f"Inspecting splits for {repo}…", pct=2.0)
    splits = _fetch_splits(repo)
    chosen_config = str(config or "").strip() or None
    chosen_split = str(split or "").strip() or None
    if splits:
        if not chosen_config or not chosen_split:
            preferred = next((s for s in splits if s["split"] == "train"), splits[0])
            chosen_config = chosen_config or preferred["config"]
            chosen_split = chosen_split or preferred["split"]

    with tempfile.TemporaryDirectory(prefix="nf_hf_") as tmpdir:
        tmp_path: Optional[Path] = None
        rows_written = 0

        if chosen_config and chosen_split:
            candidate_path = Path(tmpdir) / f"{slug}.jsonl"
            rows_written = _download_via_datasets_server(
                repo, chosen_config, chosen_split, target_rows, candidate_path, on_progress=_emit
            )
            if rows_written > 0:
                tmp_path = candidate_path

        if tmp_path is None:
            tmp_path, rows_written = _download_direct_repo_file(
                repo, slug, Path(tmpdir), max_rows=target_rows, on_progress=_emit
            )

        _emit("registering", rows_written or target_rows, rows_written or target_rows, "Validating & registering dataset…", pct=96.0)
        display_name = (name or f"{repo} ({chosen_split or 'raw'})").strip()[:100]
        reg = dataset_mgr.register_uploaded_file(
            tmp_path,
            name=display_name,
            workspace_id=workspace_id,
        )
        if not reg.get("success"):
            raise RuntimeError(reg.get("error") or "Downloaded dataset failed validation.")

        _emit("completed", rows_written or target_rows, rows_written or target_rows, f"Downloaded {rows_written or reg.get('sample_count', 0):,} rows", pct=100.0)
        return {
            "downloaded": True,
            "repo_id": repo,
            "config": chosen_config,
            "split": chosen_split,
            "rows_downloaded": rows_written or reg.get("sample_count", 0),
            "dataset_id": reg.get("dataset_id"),
            "name": reg.get("name"),
            "file_path": reg.get("file_path"),
            "token_count": reg.get("token_count"),
            "sample_count": reg.get("sample_count"),
        }


def _download_via_datasets_server(
    repo_id: str,
    config: str,
    split: str,
    max_rows: int,
    dest_jsonl: Path,
    *,
    on_progress: Optional[Callable[[str, int, Optional[int], str, Optional[float]], None]] = None,
) -> int:
    rows_written = 0
    offset = 0
    page_size = 100
    if on_progress:
        on_progress("downloading", 0, max_rows, f"Downloading {repo_id} (0 / {max_rows:,} rows)…", 4.0)
    with open(dest_jsonl, "w", encoding="utf-8") as fh:
        while rows_written < max_rows:
            length = min(page_size, max_rows - rows_written)
            qs = urllib.parse.urlencode(
                {
                    "dataset": repo_id,
                    "config": config,
                    "split": split,
                    "offset": str(offset),
                    "length": str(length),
                }
            )
            url = f"https://datasets-server.huggingface.co/rows?{qs}"
            try:
                payload = _http_get_json(url, timeout=25.0)
            except urllib.error.HTTPError as exc:
                if rows_written > 0:
                    break
                raise RuntimeError(f"HF datasets-server HTTP {exc.code} for {repo_id}") from exc
            rows = payload.get("rows") if isinstance(payload, dict) else None
            if not rows:
                break
            for entry in rows:
                row = entry.get("row") if isinstance(entry, dict) else None
                if not isinstance(row, dict):
                    continue
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_written += 1
            if on_progress:
                pct = min(94.0, 4.0 + (rows_written / max(1, max_rows)) * 90.0)
                on_progress(
                    "downloading",
                    rows_written,
                    max_rows,
                    f"Downloading {repo_id}: {rows_written:,} / {max_rows:,} rows",
                    pct,
                )
            if len(rows) < length:
                break
            offset += len(rows)
    return rows_written


def _download_direct_repo_file(
    repo_id: str,
    slug: str,
    tmpdir: Path,
    *,
    max_rows: int = _DEFAULT_MAX_ROWS,
    on_progress: Optional[Callable[[str, int, Optional[int], str, Optional[float]], None]] = None,
) -> Tuple[Path, int]:
    """Fallback for raw text/jsonl/csv/parquet datasets not indexed by datasets-server."""
    tree_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main?recursive=true"
    entries = _http_get_json(tree_url, timeout=15.0)
    if not isinstance(entries, list):
        raise RuntimeError(f"No downloadable files found in dataset '{repo_id}'.")

    supported = (".jsonl", ".txt", ".json", ".csv", ".parquet")
    candidates = [
        e
        for e in entries
        if isinstance(e, dict)
        and e.get("type") == "file"
        and str(e.get("path") or "").lower().endswith(supported)
        and 0 < int(e.get("size") or 0) <= _MAX_DIRECT_FILE_BYTES
    ]
    if not candidates:
        raise RuntimeError(
            f"Dataset '{repo_id}' has no indexed text splits and no .jsonl/.txt/.csv/.parquet file under 50 MB."
        )
    # Prefer train files, then non-parquet text, then smallest valid file.
    candidates.sort(
        key=lambda e: (
            0 if "train" in str(e.get("path")).lower() else 1,
            1 if str(e.get("path")).lower().endswith(".parquet") else 0,
            int(e.get("size") or 0),
        )
    )
    chosen = candidates[0]
    remote_path = str(chosen["path"])
    ext = Path(remote_path).suffix.lower() or ".jsonl"
    raw_dest = tmpdir / f"{slug}_raw{ext}"

    total_size = int(chosen.get("size") or 0)
    dl_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(remote_path, safe='/')}"
    req = urllib.request.Request(dl_url, headers={"User-Agent": _USER_AGENT})
    downloaded = 0
    with urllib.request.urlopen(req, timeout=60.0) as resp, open(raw_dest, "wb") as out:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            downloaded += len(chunk)
            if downloaded > _MAX_DIRECT_FILE_BYTES:
                raise RuntimeError("Dataset file exceeded 50 MB direct-download safety limit.")
            out.write(chunk)
            if on_progress and total_size > 0:
                pct = min(94.0, 4.0 + (downloaded / total_size) * 90.0)
                on_progress(
                    "downloading",
                    downloaded,
                    total_size,
                    f"Downloading {Path(remote_path).name}: {downloaded / (1024 * 1024):.1f} / {total_size / (1024 * 1024):.1f} MB",
                    pct,
                )

    if ext == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(raw_dest)
        rows = table.slice(0, max_rows).to_pylist()
        dest_jsonl = tmpdir / f"{slug}.jsonl"
        with open(dest_jsonl, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return dest_jsonl, len(rows)

    dest = tmpdir / f"{slug}{ext}"
    raw_dest.replace(dest)
    line_count = 0
    try:
        with open(dest, "r", encoding="utf-8", errors="replace") as fh:
            for _ in fh:
                line_count += 1
    except OSError:
        pass
    return dest, line_count
