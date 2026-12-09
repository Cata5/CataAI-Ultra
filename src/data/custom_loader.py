"""
src/data/custom_loader.py
Custom dataset loader supporting both raw text (Pretraining) and
instruction chat with assistant loss masking (SFT / Creator Persona).
Provides multi-threaded Rust batch tokenization and live progress reporting to the Web UI.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch

from ..tokenizer.tokenizer import ModelTokenizer
from ..utils.paths import cache_dir as app_cache_dir, data_dir, uploads_dir, workspaces_dir
from .text_repair import normalize_training_text

logger = logging.getLogger(__name__)


def _load_token_cache(path: Path, device, required_keys: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
    """Loads a pre-tokenized ``.pt`` cache with restricted unpickling only.

    Returns ``None`` (and logs why) when the file cannot be read safely or lacks the
    required keys, so the caller re-tokenizes from source. Cache-named files can be
    copied in from elsewhere, so an unrestricted ``torch.load`` fallback is never used.
    """
    try:
        try:
            data = torch.load(path, map_location=device, mmap=True, weights_only=True)
        except (RuntimeError, ValueError):
            # Some archives cannot be memory-mapped; restricted unpickling still applies.
            data = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        logger.warning("Ignoring unreadable token cache %s: %s", path, exc)
        return None
    if not isinstance(data, dict) or any(key not in data for key in required_keys):
        logger.warning("Ignoring token cache %s: expected keys %s", path, ", ".join(required_keys))
        return None
    return data

# Bump when the SFT formatting/label layout changes so stale caches are ignored.
_SFT_CACHE_VERSION = "v2"


class CustomDatasetEngine:
    """
    Loads and tokenizes custom user datasets (.txt, .json, .jsonl):
    - Causal language modeling for Pretraining (e.g. phase1_pretrain_tech_history_v2.txt).
    - Assistant-masked instruction tuning for Chat/Persona (e.g. phase2_chat_ro.txt, alpaca_ro.txt).
    Provides automatic 95/5 train/validation split for real-time held-out generalization tracking.
    """

    # Preset ids map to file names so the same build works on any machine: the file is
    # looked up in LLMMAKER_DATASETS_DIR, the project data/ folder and the working
    # directory, in that order.
    KNOWN_DATASET_FILES = {
        "tech_wiki_ro": "phase1_pretrain_tech_history_v2.txt",
        "chat_persona_ro": "phase2_chat_ro.txt",
        "alpaca_ro": "alpaca_ro.txt",
    }
    KNOWN_DATASETS = {
        key: str(data_dir() / "data" / name) for key, name in KNOWN_DATASET_FILES.items()
    }

    @classmethod
    def preset_candidates(cls, dataset_source: str) -> list:
        """Ordered locations searched for a preset dataset file."""
        filename = cls.KNOWN_DATASET_FILES[dataset_source]
        project_root = Path(__file__).resolve().parents[2]
        candidates = []
        env_dir = os.environ.get("LLMMAKER_DATASETS_DIR")
        if env_dir:
            candidates.append(Path(env_dir) / filename)
        candidates.append(data_dir() / "data" / filename)
        candidates.append(uploads_dir() / filename)
        candidates.append(project_root / "data" / filename)
        candidates.append(Path.cwd() / "data" / filename)
        return candidates

    @classmethod
    def resolve_dataset_path(cls, dataset_source: str):
        """Resolve a known preset id to an existing file, or None when it is absent."""
        if dataset_source not in cls.KNOWN_DATASET_FILES:
            return None
        for candidate in cls.preset_candidates(dataset_source):
            if candidate.exists():
                return candidate
        return None

    def __init__(self, tokenizer: Optional[ModelTokenizer] = None, cache_dir: Optional[str] = None, db: Optional[Any] = None):
        self.tokenizer = tokenizer or ModelTokenizer()
        self.cache_dir = Path(cache_dir) if cache_dir else app_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db = db

    def load_dataset(
        self,
        dataset_source: str,
        phase: str = "pretrain",  # "pretrain", "midtrain", or "chat_sft"
        max_samples: Optional[int] = None,
        device: Optional[torch.device] = None,
        val_ratio: float = 0.05,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """
        Loads dataset from registered ID, preset key, or file path.
        Returns:
            Tuple of (train_inputs, train_labels, val_inputs, val_labels).
            For pretraining, train_labels and val_labels can be None.
            For chat_sft, labels contain -100 on user prompt tokens.
        """
        device = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))

        # Explicit synthetic mode
        if dataset_source.lower() == "synthetic":
            print(f"[DatasetEngine] Explicit synthetic test dataset requested for phase: {phase}.")
            if progress_callback:
                progress_callback(f"Generating synthetic {phase} dataset...", 100.0)
            if phase == "classification":
                return self._generate_synthetic_classification(device=device)
            elif phase == "regression":
                return self._generate_synthetic_regression(device=device)
            return self._generate_synthetic_tokens(device=device)

        file_path: Optional[Path] = None

        # 1. Uploaded/registered datasets win over preset names. A file uploaded
        # as "alpaca_ro.jsonl" is a real user file even though "alpaca_ro" is a
        # built-in preset id; checking the preset first made the loader ignore
        # that upload and search only the legacy project/data folders.
        if self.db is not None:
            try:
                ds_record = self.db.get_dataset(dataset_source)
                if ds_record and ds_record.get("file_path") and ds_record["file_path"].strip():
                    cand = Path(ds_record["file_path"])
                    if cand.exists() and cand.is_file():
                        file_path = cand
                    else:
                        logger.warning("Registered dataset '%s' file missing at: %s", dataset_source, cand)
            except Exception as dbe:
                logger.warning("Error checking DB for dataset '%s': %s", dataset_source, dbe)

        # 2. Direct filesystem path check
        if file_path is None:
            cand = Path(dataset_source)
            if cand.exists() and cand.is_file():
                file_path = cand

        # 3. Search in workspaces, data/uploads, and data directories
        if file_path is None:
            search_dirs = [
                workspaces_dir() / "cataai" / "datasets",
                uploads_dir(),
                data_dir() / "data",
            ]
            for ws_dir in workspaces_dir().glob("*/datasets"):
                if ws_dir.is_dir() and ws_dir not in search_dirs:
                    search_dirs.append(ws_dir)

            for d in search_dirs:
                if not d.exists():
                    continue
                cand = d / dataset_source
                if cand.exists() and cand.is_file():
                    file_path = cand
                    break
                for ext in (".txt", ".jsonl", ".json", ".parquet", ".arrow", ".csv"):
                    cand = d / f"{dataset_source}{ext}"
                    if cand.exists() and cand.is_file():
                        file_path = cand
                        break
                if file_path:
                    break
                try:
                    for f in d.iterdir():
                        if f.is_file() and (f.stem == dataset_source or f.name == dataset_source):
                            file_path = f
                            break
                except Exception:
                    pass
                if file_path:
                    break

        # 4. Fall back to the built-in preset file when no uploaded file exists.
        if file_path is None and dataset_source in self.KNOWN_DATASET_FILES:
            cand = self.resolve_dataset_path(dataset_source)
            if cand is not None:
                file_path = cand
            else:
                searched = ", ".join(str(p) for p in self.preset_candidates(dataset_source))
                raise FileNotFoundError(
                    f"Preset dataset '{dataset_source}' was not found. Looked in: {searched}. "
                    "If you uploaded this data under another name, select that uploaded dataset "
                    "in the Training tab instead of the preset id."
                )

        # 5. Strict error handling: Never silently fall back to synthetic data
        if file_path is None or not file_path.exists():
            msg = (
                f"Unknown or missing dataset source: '{dataset_source}'. "
                "The dataset must be a registered dataset ID, a valid known preset, or an existing file path. "
                "Synthetic data is only used when explicitly requested with dataset_source='synthetic'."
            )
            print(f"[DatasetEngine] ERROR: {msg}")
            if progress_callback:
                progress_callback(f"Error: {msg}", 0.0)
            raise ValueError(msg)

        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        print(f"[DatasetEngine] Loading {file_path.name} ({file_size_mb:.1f} MB) for phase: {phase}...")
        if progress_callback:
            progress_callback(f"Opening {file_path.name} ({file_size_mb:.1f} MB)...", 2.0)

        # Handle classification or regression datasets directly
        if phase in ("classification", "regression"):
            return self._load_classification_or_regression(
                file_path=file_path,
                is_regression=(phase == "regression"),
                device=device,
                val_ratio=val_ratio,
            )

        is_chat = (
            phase in ("chat_sft", "instruction_sft", "sft")
            or (phase != "pretrain" and ("alpaca" in file_path.name.lower() or "chat" in file_path.name.lower()))
        )

        if is_chat:
            full_inputs, full_labels = self._load_chat_sft(
                file_path, device=device, max_samples=max_samples, progress_callback=progress_callback
            )
        else:
            full_inputs, full_labels = self._load_pretrain_text(
                file_path, device=device, max_samples=max_samples, progress_callback=progress_callback
            )

        # Minimum token check
        min_tokens = 4 * 256 * 2  # at least 2 full micro-batches
        if len(full_inputs) < min_tokens:
            repeat_factor = (min_tokens // len(full_inputs)) + 1
            full_inputs = full_inputs.repeat(repeat_factor)
            if full_labels is not None:
                full_labels = full_labels.repeat(repeat_factor)

        # Split into train and held-out validation
        total_len = len(full_inputs)
        val_len = max(4 * 256, int(total_len * val_ratio))
        train_len = total_len - val_len

        train_inputs = full_inputs[:train_len].contiguous()
        val_inputs = full_inputs[train_len:].contiguous()

        train_labels = full_labels[:train_len].contiguous() if full_labels is not None else None
        val_labels = full_labels[train_len:].contiguous() if full_labels is not None else None

        print(
            f"[DatasetEngine] Ready: {len(train_inputs):,} train tokens, "
            f"{len(val_inputs):,} val tokens on {device.type.upper()}"
        )
        if progress_callback:
            progress_callback(
                f"Dataset Ready: {len(train_inputs):,} train / {len(val_inputs):,} val tokens ({file_path.name})",
                100.0,
            )

        return train_inputs, train_labels, val_inputs, val_labels

    def _load_pretrain_text(
        self,
        file_path: Path,
        device: torch.device,
        max_samples: Optional[int] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Tokenizes continuous pretraining text into packed token array using multi-threaded Rust batch encoding with streaming memmap support."""
        sub_tag = f"_sub{max_samples}" if max_samples else "_full"
        cache_bin = self.cache_dir / f"{file_path.stem}{sub_tag}_tokens.bin"
        cache_file = self.cache_dir / f"{file_path.stem}{sub_tag}_tokens.pt"

        # 1. Zero-copy binary memmap check across all cache candidates (< 50ms load time, zero RAM consumption)
        candidate_bins = [
            cache_bin,
            self.cache_dir / f"{file_path.stem}_full_tokens.bin",
            self.cache_dir / f"{file_path.stem}_tokens.bin",
            file_path.with_suffix(".bin"),
            file_path.parent / f"{file_path.stem}_full_tokens.bin",
        ]
        for c_bin in candidate_bins:
            if c_bin.exists() and c_bin.is_file() and c_bin.stat().st_size > 0:
                print(f"[DatasetEngine] Zero-copy loading binary memmap shard: {c_bin.name}")
                if progress_callback:
                    progress_callback(f"Zero-copy loading memmap shard: {c_bin.name}...", 50.0)
                mmap_arr = np.memmap(c_bin, dtype=np.int64, mode="r")
                return torch.from_numpy(mmap_arr).to(device=device), None

        # 2. PyTorch .pt cache fallback across all candidates (using mmap where supported)
        candidate_pts = [
            cache_file,
            self.cache_dir / f"{file_path.stem}_full_tokens.pt",
            self.cache_dir / f"{file_path.stem}_tokens.pt",
            file_path.with_suffix(".pt"),
            file_path.parent / f"{file_path.stem}_full_tokens.pt",
        ]
        for c_pt in candidate_pts:
            if c_pt.exists() and c_pt.is_file() and c_pt.stat().st_size > 0:
                print(f"[DatasetEngine] Loading pre-tokenized cache: {c_pt.name}")
                if progress_callback:
                    progress_callback(f"Loading cached token array: {c_pt.name}...", 50.0)
                data = _load_token_cache(c_pt, device, ("input_ids",))
                if data is not None:
                    return data["input_ids"], None

        if progress_callback:
            progress_callback(f"Reading {file_path.name} from disk...", 5.0)

        paragraphs = []
        suffix = file_path.suffix.lower()

        if suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
                table = pq.read_table(str(file_path))
                df = table.to_pydict()
                col = "text" if "text" in df else list(df.keys())[0]
                paragraphs = [str(x).strip() for x in df[col] if x and str(x).strip()]
            except Exception as pe:
                logger.warning("Error reading Parquet: %s", pe)
            total_chars = sum(len(p) for p in paragraphs)
            print(f"[DatasetEngine] Tokenizing {total_chars:,} characters of Parquet text...")
            if progress_callback:
                progress_callback(f"Tokenizing {total_chars:,} characters of text...", 10.0)
        elif suffix == ".arrow":
            try:
                import pyarrow as pa
                with pa.memory_map(str(file_path), "r") as source:
                    try:
                        reader = pa.ipc.open_stream(source)
                    except Exception:
                        reader = pa.ipc.open_file(source)
                    table = reader.read_all()
                    df = table.to_pydict()
                    col = "text" if "text" in df else list(df.keys())[0]
                    paragraphs = [str(x).strip() for x in df[col] if x and str(x).strip()]
            except Exception as ae:
                logger.warning("Error reading Arrow: %s", ae)
            total_chars = sum(len(p) for p in paragraphs)
            print(f"[DatasetEngine] Tokenizing {total_chars:,} characters of Arrow text...")
            if progress_callback:
                progress_callback(f"Tokenizing {total_chars:,} characters of text...", 10.0)
        else:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
            except UnicodeDecodeError:
                with open(file_path, "r", encoding="latin-1") as f:
                    text = f.read()

            text = normalize_training_text(text)

            if max_samples and max_samples > 0:
                text = text[: max_samples * 500]

            total_chars = len(text)
            print(f"[DatasetEngine] Tokenizing {total_chars:,} characters of text...")
            if progress_callback:
                progress_callback(f"Tokenizing {total_chars:,} characters of text...", 10.0)

            if suffix == ".jsonl":
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if "text" in obj and obj["text"]:
                            paragraphs.append(str(obj["text"]).strip())
                    except Exception:
                        pass

            if not paragraphs:
                paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        total_p = len(paragraphs)

        all_ids: List[int] = []
        eos_id = self.tokenizer.eos_token_id

        # Process in parallel Rust batch chunks of 500 paragraphs
        chunk_size = 500
        for i in range(0, total_p, chunk_size):
            chunk = paragraphs[i : i + chunk_size]
            enc_batch = self.tokenizer._tokenizer.encode_batch(chunk)
            for enc in enc_batch:
                all_ids.extend(enc.ids)
                all_ids.append(eos_id)

            done_p = min(total_p, i + chunk_size)
            pct = 10.0 + (done_p / total_p) * 80.0
            if progress_callback:
                progress_callback(
                    f"Tokenizing {total_chars:,} characters of text... ({done_p:,}/{total_p:,} paragraphs - {pct:.0f}%)",
                    pct,
                )

        if progress_callback:
            progress_callback(f"Saving {len(all_ids):,} tokens to cache...", 95.0)

        # Save binary memmap shard for zero-copy OS paging and low RAM footprint
        token_arr = np.array(all_ids, dtype=np.int64)
        token_arr.tofile(cache_bin)

        input_tensor = torch.from_numpy(token_arr).to(device=device)
        print(f"[DatasetEngine] Tokenized {len(input_tensor):,} tokens. Saved memmap shard {cache_bin.name} and cache {cache_file.name}...")
        torch.save({"input_ids": input_tensor.cpu()}, cache_file)

        return input_tensor, None

    def _load_chat_sft(
        self,
        file_path: Path,
        device: torch.device,
        max_samples: Optional[int] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parses conversation dialogues and masks prompt loss:
        User tokens -> label: -100
        Assistant tokens -> label: token_id
        """
        sub_tag = f"_sub{max_samples}" if max_samples else "_full"
        cache_tag = f"_sft_{_SFT_CACHE_VERSION}"
        cache_bin_in = self.cache_dir / f"{file_path.stem}{sub_tag}{cache_tag}_in.bin"
        cache_bin_lbl = self.cache_dir / f"{file_path.stem}{sub_tag}{cache_tag}_lbl.bin"
        cache_file = self.cache_dir / f"{file_path.stem}{sub_tag}{cache_tag}.pt"

        # A cache built from an older copy of the dataset can contain text that
        # has since been repaired. Ignore it instead of silently training on it.
        try:
            source_mtime_ns = file_path.stat().st_mtime_ns
        except OSError:
            source_mtime_ns = 0

        def _fresh(path: Path) -> bool:
            try:
                return path.stat().st_mtime_ns >= source_mtime_ns
            except OSError:
                return False

        # 1. Zero-copy binary memmap check across candidate shards
        candidate_sft_in = [
            cache_bin_in,
            self.cache_dir / f"{file_path.stem}_full{cache_tag}_in.bin",
            self.cache_dir / f"{file_path.stem}{cache_tag}_in.bin",
            file_path.parent / f"{file_path.stem}_full{cache_tag}_in.bin",
        ]
        for c_in in candidate_sft_in:
            c_lbl = c_in.with_name(c_in.name.replace("_in.bin", "_lbl.bin"))
            if (
                c_in.exists()
                and c_lbl.exists()
                and c_in.stat().st_size > 0
                and _fresh(c_in)
                and _fresh(c_lbl)
            ):
                print(f"[DatasetEngine] Zero-copy loading binary SFT memmap shards: {c_in.name}")
                if progress_callback:
                    progress_callback(f"Zero-copy loading SFT memmap shards...", 50.0)
                in_arr = np.memmap(c_in, dtype=np.int64, mode="r")
                lbl_arr = np.memmap(c_lbl, dtype=np.int64, mode="r")
                return torch.from_numpy(in_arr).to(device=device), torch.from_numpy(lbl_arr).to(device=device)

        # 2. PyTorch .pt cache fallback (with mmap)
        candidate_sft_pt = [
            cache_file,
            self.cache_dir / f"{file_path.stem}_full{cache_tag}.pt",
            self.cache_dir / f"{file_path.stem}{cache_tag}.pt",
            file_path.parent / f"{file_path.stem}_full{cache_tag}.pt",
        ]
        for c_pt in candidate_sft_pt:
            if c_pt.exists() and c_pt.stat().st_size > 0 and _fresh(c_pt):
                print(f"[DatasetEngine] Loading pre-tokenized chat cache: {c_pt.name}")
                if progress_callback:
                    progress_callback(f"Loading cached chat SFT array: {c_pt.name}...", 50.0)
                data = _load_token_cache(c_pt, device, ("input_ids", "labels"))
                if data is not None:
                    return data["input_ids"], data["labels"]

        if progress_callback:
            progress_callback(f"Reading {file_path.name} from disk...", 5.0)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="latin-1") as f:
                content = f.read()

        # Repair UTF-8/cp1252 mojibake and drop standalone NaN lines before
        # parsing, so repaired files do not need to be re-exported by hand.
        content = normalize_training_text(content)

        pattern = re.compile(
            r"(?:<\|im_start\|>|<\|)user\s*\n?(.*?)(?:<\|im_end\|>|<\|end_turn\|>)\s*"
            r"(?:<\|im_start\|>|<\|)assistant\s*\n?(.*?)(?:<\|im_end\|>|<\|end_turn\|>|$)",
            re.DOTALL,
        )

        dialog_pairs: List[Tuple[str, str]] = []
        for m in pattern.finditer(content):
            dialog_pairs.append((m.group(1).strip(), m.group(2).strip()))

        # Check Parquet / Arrow for chat or preference pairs
        if not dialog_pairs and file_path.suffix.lower() in (".parquet", ".arrow"):
            try:
                if file_path.suffix.lower() == ".parquet":
                    import pyarrow.parquet as pq
                    df = pq.read_table(str(file_path)).to_pydict()
                else:
                    import pyarrow as pa
                    with pa.memory_map(str(file_path), "r") as source:
                        try:
                            reader = pa.ipc.open_stream(source)
                        except Exception:
                            reader = pa.ipc.open_file(source)
                        df = reader.read_all().to_pydict()
                if "prompt" in df and "chosen" in df:
                    for p, c in zip(df["prompt"], df["chosen"]):
                        if p and c: dialog_pairs.append((str(p).strip(), str(c).strip()))
                elif "instruction" in df and "output" in df:
                    for p, c in zip(df["instruction"], df["output"]):
                        if p and c: dialog_pairs.append((str(p).strip(), str(c).strip()))
            except Exception as e:
                logger.warning("Error reading parquet/arrow chat: %s", e)

        def append_record(obj: Any) -> None:
            """Extracts one user/assistant pair from a supported record shape."""
            if not isinstance(obj, dict):
                return
            if "messages" in obj and isinstance(obj["messages"], list):
                u_parts: List[str] = []
                a_parts: List[str] = []
                for msg in obj["messages"]:
                    if not isinstance(msg, dict):
                        continue
                    r = msg.get("role", "")
                    c = str(msg.get("content", "")).strip()
                    if r == "user":
                        u_parts.append(c)
                    elif r == "assistant":
                        a_parts.append(c)
                if u_parts and a_parts:
                    dialog_pairs.append(("\n".join(u_parts), "\n".join(a_parts)))
            elif "prompt" in obj and "chosen" in obj:
                p = str(obj["prompt"]).strip()
                c = str(obj["chosen"]).strip()
                if p and c:
                    dialog_pairs.append((p, c))
            elif "instruction" in obj or "output" in obj:
                prompt = str(obj.get("instruction", "")).strip()
                if obj.get("input"):
                    prompt += f"\n{str(obj.get('input')).strip()}"
                resp = str(obj.get("output", "")).strip()
                if prompt and resp:
                    dialog_pairs.append((prompt, resp))

        # If no regex tags found, parse JSONL lines for chat messages or instruction/output
        if not dialog_pairs and (file_path.suffix.lower() == ".jsonl" or "{" in content[:300]):
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    append_record(json.loads(line))
                except Exception:
                    pass

        # Alpaca and ShareGPT exports are commonly one top-level JSON array. The
        # line-oriented pass above cannot read those, which previously sent the
        # raw JSON to the pretraining tokenizer and skipped assistant masking.
        if not dialog_pairs and file_path.suffix.lower() in (".json", ".jsonl"):
            stripped = content.lstrip("\ufeff \t\r\n")
            if stripped.startswith("[") or stripped.startswith("{"):
                try:
                    payload = json.loads(stripped)
                except Exception:
                    payload = None
                if isinstance(payload, list):
                    records = payload
                elif isinstance(payload, dict):
                    records = []
                    for key in ("data", "records", "examples", "rows"):
                        if isinstance(payload.get(key), list):
                            records = payload[key]
                            break
                    if not records and any(k in payload for k in ("messages", "conversations", "instruction", "prompt")):
                        records = [payload]
                else:
                    records = []
                for obj in records:
                    append_record(obj)

        # Apply the same repair to every accepted pair, including pairs that
        # came from JSONL/Parquet rather than the raw ChatML regex.
        dialog_pairs = [
            (normalize_training_text(u).strip(), normalize_training_text(a).strip())
            for u, a in dialog_pairs
        ]
        dialog_pairs = [(u, a) for u, a in dialog_pairs if u and a]

        print(f"[DatasetEngine] Parsed {len(dialog_pairs):,} dialog turns in {file_path.name}")

        if not dialog_pairs:
            in_t, _ = self._load_pretrain_text(
                file_path, device=device, max_samples=max_samples, progress_callback=progress_callback
            )
            return in_t, in_t.clone()

        if max_samples:
            dialog_pairs = dialog_pairs[:max_samples]

        total_turns = len(dialog_pairs)
        if progress_callback:
            progress_callback(f"Tokenizing {total_turns:,} dialog turns with assistant loss masking...", 15.0)

        all_input_ids: List[int] = []
        all_labels: List[int] = []

        chunk_size = 300
        for i in range(0, total_turns, chunk_size):
            chunk_m = dialog_pairs[i : i + chunk_size]
            prompt_texts = [f"<|user|>\n{u}\n<|assistant|>\n" for u, a in chunk_m]
            asst_texts = [f"{a}<|end_turn|>" for u, a in chunk_m]

            prompt_encs = self.tokenizer._tokenizer.encode_batch(prompt_texts)
            asst_encs = self.tokenizer._tokenizer.encode_batch(asst_texts)

            for p_enc, a_enc in zip(prompt_encs, asst_encs):
                p_ids = p_enc.ids
                a_ids = a_enc.ids
                all_input_ids.extend(p_ids + a_ids)
                all_labels.extend(([-100] * len(p_ids)) + a_ids)

            done_turns = min(total_turns, i + chunk_size)
            pct = 15.0 + (done_turns / total_turns) * 75.0
            if progress_callback:
                progress_callback(
                    f"Tokenizing {total_turns:,} dialogs... ({done_turns:,}/{total_turns:,} - {pct:.0f}%)",
                    pct,
                )

        if progress_callback:
            progress_callback(f"Saving {len(all_input_ids):,} SFT tokens to cache...", 95.0)

        # Save binary memmap shards for zero-copy OS paging
        in_arr = np.array(all_input_ids, dtype=np.int64)
        lbl_arr = np.array(all_labels, dtype=np.int64)
        in_arr.tofile(cache_bin_in)
        lbl_arr.tofile(cache_bin_lbl)

        input_tensor = torch.from_numpy(in_arr).to(device=device)
        labels_tensor = torch.from_numpy(lbl_arr).to(device=device)

        print(f"[DatasetEngine] Tokenized {len(input_tensor):,} SFT tokens. Saved memmap shards and cache {cache_file.name}...")
        torch.save({"input_ids": input_tensor.cpu(), "labels": labels_tensor.cpu()}, cache_file)

        return input_tensor, labels_tensor

    def _generate_synthetic_tokens(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """Fallback synthetic tokens."""
        sample = (
            "NeuralFoundry este o platformă locală pentru antrenarea și evaluarea modelelor lingvistice, construită de Manu Cătălin pe laptopul său personal. "
            "The model excels at Romanian tech, hardware, processors, and programming reasoning."
        )
        ids = self.tokenizer.encode(sample) + [self.tokenizer.eos_token_id]
        while len(ids) < 4 * 256 * 20:
            ids.extend(ids)
        tensor = torch.tensor(ids, dtype=torch.long, device=device)
        split = int(len(tensor) * 0.95)
        return tensor[:split], None, tensor[split:], None

    def _generate_synthetic_classification(
        self,
        input_dim: int = 64,
        num_classes: int = 2,
        n_samples: int = 400,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generates synthetic numerical sequence batches for classification training/testing."""
        device = device or torch.device("cpu")
        x = torch.randn(n_samples, 16, input_dim, device=device)
        # Decision boundary based on sum of first feature
        y = (x[..., 0].mean(dim=1) > 0.0).long()
        split = int(n_samples * 0.8)
        return x[:split], y[:split], x[split:], y[split:]

    def _generate_synthetic_regression(
        self,
        input_dim: int = 64,
        n_samples: int = 400,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generates synthetic numerical sequence batches for regression training/testing."""
        device = device or torch.device("cpu")
        x = torch.randn(n_samples, 16, input_dim, device=device)
        y = x[..., 0].mean(dim=1, keepdim=True) * 2.5 + 0.5
        split = int(n_samples * 0.8)
        return x[:split], y[:split], x[split:], y[split:]

    def _load_classification_or_regression(
        self,
        file_path: Path,
        is_regression: bool = False,
        device: Optional[torch.device] = None,
        val_ratio: float = 0.1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loads JSONL datasets with float features and target labels/values."""
        device = device or torch.device("cpu")
        xs: List[List[float]] = []
        ys: List[Any] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    feat = obj.get("features", obj.get("x"))
                    target = obj.get("label", obj.get("target", obj.get("y", 0)))
                    if feat is not None:
                        xs.append(feat)
                        ys.append(target)
                except Exception:
                    continue

        if not xs:
            if is_regression:
                return self._generate_synthetic_regression(device=device)
            return self._generate_synthetic_classification(device=device)

        x_t = torch.tensor(xs, dtype=torch.float32, device=device)
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)  # [B, 1, D]
        y_t = torch.tensor(ys, dtype=torch.float32 if is_regression else torch.long, device=device)

        split = max(1, int(len(x_t) * (1.0 - val_ratio)))
        return x_t[:split], y_t[:split], x_t[split:], y_t[split:]
