"""
src/networks/registry.py
Network Registry managing versioned JSON architecture specifications in `networks/registry/`.
Supports Create, Clone, Edit, Version, Export, Import, and Delete operations.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils.paths import data_dir
from .estimator import ParameterCalculator
from .templates import ALL_TEMPLATES

logger = logging.getLogger(__name__)

DEFAULT_REGISTRY_DIR = data_dir() / "networks" / "registry"


def _canvas_order(layers: List[Dict[str, Any]], edges: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Orders canvas nodes along the wired chain when the graph is a simple path.

    Network Studio stores nodes in insertion order, which is not necessarily
    the visual pipeline order. When `edges` form a single chain (each node has
    at most one incoming and one outgoing link) we follow them; otherwise the
    stored order is kept.
    """
    if not isinstance(edges, list) or not edges:
        return layers
    by_id = {str(layer.get("id")): layer for layer in layers if layer.get("id") is not None}
    if len(by_id) != len(layers):
        return layers
    incoming: Dict[str, int] = {node_id: 0 for node_id in by_id}
    outgoing: Dict[str, str] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            return layers
        source = str(edge.get("source"))
        target = str(edge.get("target"))
        # Edges that point at attached stage nodes (children) are part of the
        # internal wiring of a block, not of the top-level block sequence.
        if source not in by_id or target not in by_id:
            continue
        if source in outgoing:
            return layers
        outgoing[source] = target
        incoming[target] += 1
    starts = [node_id for node_id, count in incoming.items() if count == 0]
    if len(starts) != 1:
        return layers
    ordered: List[Dict[str, Any]] = []
    cursor: Optional[str] = starts[0]
    seen: set[str] = set()
    while cursor is not None and cursor not in seen:
        seen.add(cursor)
        ordered.append(by_id[cursor])
        cursor = outgoing.get(cursor)
    if len(ordered) != len(layers):
        return layers
    return ordered


def _node_data(layer: Dict[str, Any]) -> Dict[str, Any]:
    data = layer.get("data")
    return data if isinstance(data, dict) else layer


def _split_canvas(
    layers: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Splits canvas nodes into the top-level block chain and block children.

    A node with a `parentId` is a stage *inside* that block (Network Studio sets
    it when a primitive is dropped onto a block). Children are ordered by
    `parentOrder` and never appear as top-level blocks themselves.
    """
    grouped: Dict[str, List[Tuple[int, int, Dict[str, Any]]]] = {}
    top_level: List[Dict[str, Any]] = []
    for position, layer in enumerate(layers):
        data = _node_data(layer)
        parent = data.get("parentId")
        if not parent:
            top_level.append(layer)
            continue
        try:
            order = int(data.get("parentOrder", position))
        except (TypeError, ValueError):
            order = position
        grouped.setdefault(str(parent), []).append((order, position, layer))
    children = {parent: [item[2] for item in sorted(items)] for parent, items in grouped.items()}
    return top_level, children


def _stage_specs(children: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Turns attached child nodes into {id, config} stage entries."""
    stages: List[Dict[str, Any]] = []
    for child in children or []:
        data = _node_data(child)
        component_id = data.get("componentId")
        if not component_id:
            continue
        config = data.get("config") if isinstance(data.get("config"), dict) else {}
        stages.append({"id": str(component_id), "config": dict(config)})
    return stages


def _canvas_node_plan(component_id: Optional[str], stages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Decides how a canvas node becomes part of the executable backbone.

    * ``block``: the node itself is a [B, S, D] Architecture Block/Module (it may
      also carry attached stages, which then run before it).
    * ``host``: the node is not a block by itself but carries attached stages, so
      the composition is the block. Its own component runs last when it is
      stage-compatible.
    * ``reject``: nothing about this node can be executed.
    """
    from .component_catalog import COMPONENT_INDEX, stage_contract_error

    def contract(raw: str) -> str:
        return "".join(str(raw).split()).lower()

    if not component_id:
        return {
            "kind": "reject",
            "reason": "missing_component_id",
            "message": "Node has no componentId; it cannot be mapped to a registry component.",
        }
    entry = COMPONENT_INDEX.get(str(component_id))
    if entry is None:
        return {
            "kind": "reject",
            "reason": "unknown_component",
            "message": f"Component {component_id!r} is not in the catalog.",
        }
    is_block = (
        entry.get("level") in ("architecture", "module")
        and contract(entry.get("input_contract", "")) == "[b,s,d]"
        and contract(entry.get("output_contract", "")) == "[b,s,d]"
    )
    composable = stage_contract_error(str(component_id)) is None
    if is_block:
        return {"kind": "block", "own_component": composable or not stages}
    if stages:
        return {
            "kind": "host",
            "own_component": composable,
            "reason": "host_component_not_composable" if not composable else None,
            "message": (
                None
                if composable
                else (
                    f"{component_id!r} cannot run inside a composed block; the attached "
                    "stages are trained without it."
                )
            ),
        }
    if entry.get("level") not in ("architecture", "module"):
        return {
            "kind": "reject",
            "reason": "primitive_layer",
            "message": (
                f"{component_id!r} is a layer primitive; only Architecture Blocks and "
                "Modules can be top-level blocks. Drop it onto a block to run it as a "
                "stage of that block, or it will not be executed."
            ),
        }
    return {
        "kind": "reject",
        "reason": "incompatible_contract",
        "message": (
            f"{component_id!r} maps {entry.get('input_contract')} -> "
            f"{entry.get('output_contract')}; only [B, S, D] -> [B, S, D] can be a "
            "backbone block. The model wrapper supplies its own embedding/head."
        ),
    }


def layers_config_from_canvas(
    layers: List[Dict[str, Any]],
    edges: Optional[List[Dict[str, Any]]] = None,
    n_layers: int = 1,
) -> List[Dict[str, Any]]:
    """Derives an executable `layers_config` from a wired-component canvas.

    Top-level nodes are the backbone sequence; a node becomes a block when it is
    a [B, S, D] Architecture Block/Module *or* when primitive stages were dropped
    onto it (then the stages are the block). The wired order defines one block
    sequence that is repeated across `n_layers`.
    """
    top_level, children_by_parent = _split_canvas(layers)
    ordered = _canvas_order(top_level, edges)
    blocks: List[Dict[str, Any]] = []
    for layer in ordered:
        data = _node_data(layer)
        component_id = data.get("componentId")
        config = data.get("config") if isinstance(data.get("config"), dict) else {}
        stages = _stage_specs(children_by_parent.get(str(layer.get("id"))))
        plan = _canvas_node_plan(component_id, stages)
        if plan["kind"] == "reject":
            continue
        spec: Dict[str, Any] = {}
        # Only carry width/head overrides that were actually chosen. Emitting
        # ``None`` here made the validator's int() conversion raise instead of
        # falling back to the backbone defaults.
        for key, value in (
            ("d_model", config.get("d_model")),
            ("n_q", config.get("n_heads", config.get("n_q"))),
            ("n_kv", config.get("n_kv_heads", config.get("n_kv"))),
            ("d_ff", config.get("d_ff")),
        ):
            if value is not None:
                spec[key] = value
        if plan.get("own_component"):
            spec["component_id"] = str(component_id)
            spec["component_config"] = dict(config)
        # Stage nodes dropped onto this block become its ordered composition and
        # run before the block's own component, so nothing is discarded.
        if stages:
            spec["components"] = stages
        # Residual over a composed chain. The canvas keeps it on the node (next
        # to `stages`) rather than inside the component config, so read both.
        residual = bool(data.get("residual") or config.get("residual"))
        if residual:
            spec["residual"] = True
            scale = data.get("residualScale")
            if scale is None:
                scale = data.get("residual_scale")
            if scale is None:
                scale = config.get("residual_scale")
            try:
                scale_value = float(scale) if scale is not None else None
            except (TypeError, ValueError):
                scale_value = None
            if scale_value is not None and scale_value > 0 and scale_value != 1.0:
                spec["residual_scale"] = scale_value
        if not spec.get("components") and not spec.get("component_id"):
            continue
        blocks.append(spec)
    if not blocks:
        return []
    # Layer count owns the depth: repeat the wired block sequence so the saved
    # model matches what the canvas shows, and truncate when it is deeper.
    count = max(1, int(n_layers or len(blocks)))
    if len(blocks) < count:
        blocks = [blocks[i % len(blocks)] for i in range(count)]
    elif len(blocks) > count:
        blocks = blocks[:count]
    return blocks


def canvas_unused_nodes(
    layers: List[Dict[str, Any]],
    edges: Optional[List[Dict[str, Any]]] = None,
    n_layers: int = 1,
) -> List[Dict[str, Any]]:
    """Lists canvas nodes that will NOT be part of the executable backbone.

    A node is executable when it is a [B, S, D] -> [B, S, D] Architecture
    Block/Module, or when stage-compatible primitives were dropped onto it (the
    node is then a block host). Anything else is handled by the model wrapper
    (embedding, head) or cannot be executed at all. That filter used to be
    silent, so a canvas could be saved (HTTP 200) while training a completely
    different network; this helper makes the loss explicit and is persisted as
    unsupported_nodes.
    """
    from .component_catalog import COMPONENT_INDEX, stage_contract_error

    top_level, children_by_parent = _split_canvas(layers)
    ordered = _canvas_order(top_level, edges)
    deployable: List[Tuple[int, Dict[str, Any]]] = []
    rejected: List[Dict[str, Any]] = []

    for index, layer in enumerate(ordered):
        data = _node_data(layer)
        component_id = data.get("componentId")
        node_id = str(layer.get("id") if layer.get("id") is not None else index)
        stages = _stage_specs(children_by_parent.get(str(layer.get("id"))))
        plan = _canvas_node_plan(component_id, stages)
        if plan["kind"] == "reject" or plan.get("reason"):
            rejected.append(
                {
                    "node_id": node_id,
                    "component_id": str(component_id) if component_id else None,
                    "reason": plan.get("reason"),
                    "message": plan.get("message"),
                }
            )
        if plan["kind"] == "reject":
            continue
        deployable.append((index, layer))

    # Attached stages: reported only when they cannot be executed at all.
    deployable_ids = {
        str(layer.get("id")) for _, layer in deployable if layer.get("id") is not None
    }
    for parent_id, children in children_by_parent.items():
        for child in children:
            data = _node_data(child)
            component_id = data.get("componentId")
            node_id = str(child.get("id") if child.get("id") is not None else "?")
            if not component_id:
                rejected.append(
                    {
                        "node_id": node_id,
                        "component_id": None,
                        "reason": "missing_component_id",
                        "message": "Stage node has no componentId.",
                    }
                )
                continue
            if COMPONENT_INDEX.get(str(component_id)) is None:
                rejected.append(
                    {
                        "node_id": node_id,
                        "component_id": str(component_id),
                        "reason": "unknown_component",
                        "message": f"Component {component_id!r} is not in the catalog.",
                    }
                )
                continue
            if parent_id not in deployable_ids:
                rejected.append(
                    {
                        "node_id": node_id,
                        "component_id": str(component_id),
                        "reason": "orphan_stage",
                        "message": (
                            f"Stage {component_id!r} is attached to block {parent_id!r}, which is "
                            "not an executable [B, S, D] block. Attach it to an Architecture "
                            "Block or Module."
                        ),
                    }
                )
                continue
            problem = stage_contract_error(str(component_id))
            if problem:
                rejected.append(
                    {
                        "node_id": node_id,
                        "component_id": str(component_id),
                        "reason": "incompatible_stage_contract",
                        "message": problem,
                    }
                )

    if not deployable:
        return rejected

    count = max(1, int(n_layers or len(deployable)))
    for index, layer in deployable[count:]:
        data = layer.get("data") if isinstance(layer.get("data"), dict) else layer
        node_id = str(layer.get("id") if layer.get("id") is not None else index)
        rejected.append(
            {
                "node_id": node_id,
                "component_id": str(data.get("componentId")),
                "reason": "truncated_by_layer_count",
                "message": (
                    f"n_layers is {count}, so blocks beyond position {count} are dropped; "
                    "increase n_layers to keep them."
                ),
            }
        )
    return rejected


def _backbone_contract_errors(layers_config: List[Dict[str, Any]]) -> List[str]:
    """Returns errors for layers that cannot act as backbone blocks.

    The criterion is the tensor contract, not the catalog level: a catalog
    module such as `mixture_of_experts` (level ``module``) is still a valid
    [B, S, D] -> [B, S, D] block, while `lm_head` and `conv2d` are not.
    """
    from .component_catalog import COMPONENT_INDEX

    def contract(raw: str) -> str:
        return "".join(str(raw).split()).lower()

    errors: List[str] = []
    for index, spec in enumerate(layers_config):
        stages = spec.get("components")
        if stages:
            from .component_catalog import compose_config_errors

            try:
                d_model = int(spec.get("d_model") or 0) or 64
                stage_errors = compose_config_errors(
                    stages,
                    d_model=d_model,
                    d_ff=int(spec.get("d_ff") or 0) or None,
                    n_heads=int(spec.get("n_q") or 0) or None,
                )
            except Exception as exc:  # pragma: no cover - defensive
                stage_errors = [str(exc)]
            errors.extend(f"Layer {index}: {message}" for message in stage_errors)
        entry = COMPONENT_INDEX.get(str(spec.get("component_id")))
        if spec.get("component_id") is None and stages:
            continue
        if entry is None:
            errors.append(f"Layer {index}: unknown component '{spec.get('component_id')}'.")
            continue
        if (
            contract(entry.get("input_contract", "")) != "[b,s,d]"
            or contract(entry.get("output_contract", "")) != "[b,s,d]"
        ):
            errors.append(
                f"Layer {index}: '{entry.get('id')}' maps {entry.get('input_contract')} -> "
                f"{entry.get('output_contract')}; a backbone block must map [B, S, D] -> [B, S, D]."
            )
    return errors


class NetworkRegistry:
    """Manages versioned neural network definitions stored on disk."""

    def __init__(self, registry_dir: Path | str = DEFAULT_REGISTRY_DIR) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._seed_default_templates_if_empty()

    def _seed_default_templates_if_empty(self) -> None:
        """Seeds standard architecture templates if the registry has no files."""
        for tmpl in ALL_TEMPLATES:
            target = self.registry_dir / f"{tmpl['id']}.json"
            if not target.exists():
                try:
                    stats = ParameterCalculator.calculate(tmpl)
                    full_spec = tmpl.copy()
                    full_spec["total_parameters"] = stats["total_parameters"]
                    full_spec["created_at"] = time.time()
                    full_spec["updated_at"] = time.time()
                    with open(target, "w", encoding="utf-8") as f:
                        json.dump(full_spec, f, indent=2)
                except Exception as e:
                    logger.warning("Could not seed template %s: %s", tmpl['id'], e)

    def list_networks(self, workspace_id: str = "default") -> List[Dict[str, Any]]:
        """Lists all registered networks on disk with calculated parameter counts, filtered by workspace."""
        results: List[Dict[str, Any]] = []
        template_ids = {t["id"] for t in ALL_TEMPLATES}

        for p in self.registry_dir.glob("*.json"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)

                net_id = data.get("id", p.stem)
                net_ws = data.get("workspace_id", "default")

                # Workspace Isolation:
                # Built-in templates are base references.
                # Custom models from other workspaces are strictly hidden.
                if net_id not in template_ids and net_ws != workspace_id:
                    continue
                stat = p.stat()
                params = data.get("total_parameters")
                if params is None:
                    try:
                        p_calc = ParameterCalculator.calculate(data)
                        params = p_calc["total_parameters"]
                    except Exception:
                        params = 0

                results.append({
                    "id": data.get("id", p.stem),
                    "name": data.get("name", p.stem),
                    "description": data.get("description", ""),
                    "architecture_family": data.get("architecture_family", "decoder_only"),
                    "architecture_type": data.get("architecture_type", data.get("architecture_family", "decoder_only")),
                    "version": data.get("version", "1.0"),
                    "d_model": data.get("d_model", 512),
                    "n_layers": data.get("n_layers", 8),
                    "total_parameters": params,
                    "total_params": params,
                    "trainable_parameters": params,
                    "trainable_params": params,
                    "parameters": {"total_params": params, "total_parameters": params, "trainable_params": params},
                    "supported_tasks": data.get("supported_tasks", ["causal_lm"]),
                    "file_size_bytes": stat.st_size,
                    "updated_at": data.get("updated_at", stat.st_mtime),
                })
            except Exception as e:
                logger.error("Failed to read network spec %s: %s", p.name, e)

        results.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
        return results

    def _validate_and_resolve_path(self, network_id: str) -> Path:
        """
        Validates network ID and ensures the target file strictly resides
        within the registry directory, preventing path traversal attacks.
        """
        if not network_id or not isinstance(network_id, str):
            raise ValueError("Network ID must be a non-empty string.")

        cleaned = network_id.strip()
        if not re.match(r"^[A-Za-z0-9_-]{1,64}$", cleaned):
            raise ValueError(
                f"Invalid network ID '{network_id}'. IDs must contain only letters, digits, underscores, and hyphens (max 64 chars)."
            )

        target_path = (self.registry_dir / f"{cleaned}.json").resolve()
        registry_root = self.registry_dir.resolve()
        if not target_path.is_relative_to(registry_root):
            raise ValueError(f"Security error: path traversal detected for network ID '{network_id}'")

        return target_path

    def get_network(self, network_id: str) -> Optional[Dict[str, Any]]:
        """Reads full network JSON definition with path traversal protection."""
        try:
            path = self._validate_and_resolve_path(network_id)
        except ValueError as e:
            logger.warning("Rejected invalid network ID in get_network: %s", e)
            return None

        if not path.exists():
            # Fallback case-insensitive and partial match for convenient aliases (e.g. 5M -> CataAI_5M)
            norm = network_id.lower().strip()
            for cand in self.list_networks():
                cid = cand.get("id", "")
                cname = cand.get("name", "")
                if cid.lower() == norm or cname.lower() == norm:
                    return cand
                if norm in cid.lower() or cid.lower().endswith(norm):
                    return cand
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_network(self, network_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically saves network definition to disk after validation and security checks."""
        target_path = self._validate_and_resolve_path(network_id)
        temp_path = self.registry_dir / f".tmp_{target_path.name}"
        config = dict(config)
        # Older canvases only persisted `tied_embeddings`; keep the canonical
        # factory key in sync before counting or validating.
        tied = bool(
            config.get("tie_word_embeddings", config.get("tied_embeddings", True))
        )
        config["tie_word_embeddings"] = tied
        config["tied_embeddings"] = tied
        # Legacy CausalLM defaults d_h to 64 when the key is absent, while the
        # UI derives it from d_model / n_q. Persist the derived width so the
        # saved count and the instantiated model cannot diverge.
        if not config.get("d_h"):
            d_model = int(config.get("d_model", 0) or 0)
            n_q = int(config.get("n_q", 0) or 0)
            if d_model > 0 and n_q > 0 and d_model % n_q == 0:
                config["d_h"] = d_model // n_q

        # A canvas that wires Architecture Block nodes defines the executable
        # backbone. Without this step the saved file kept only `layers`/`nodes`
        # drawing data, so deploying the architecture trained the default
        # homogeneous transformer regardless of the blocks on the canvas.
        if not config.get("layers_config") and isinstance(config.get("layers"), list):
            synthesized = layers_config_from_canvas(
                config["layers"],
                config.get("edges"),
                int(config.get("n_layers", 0) or 0),
            )
            if synthesized:
                config["layers_config"] = synthesized

        # Make the drawing/model divergence explicit instead of silent: every
        # canvas node that does not become a backbone block is recorded so the UI
        # and the API can tell the user what will not be trained.
        if isinstance(config.get("layers"), list) and config["layers"]:
            unused = canvas_unused_nodes(
                config["layers"],
                config.get("edges"),
                int(config.get("n_layers", 0) or 0),
            )
            if unused:
                config["unsupported_nodes"] = unused
                logger.warning(
                    "Network %s: %d canvas node(s) are not represented in the executable backbone (%s)",
                    network_id,
                    len(unused),
                    ", ".join(f"{u.get('component_id')}:{u.get('reason')}" for u in unused[:8]),
                )
            else:
                config.pop("unsupported_nodes", None)
        config["deployable_block_count"] = len(config.get("layers_config") or [])

        contract_errors = _backbone_contract_errors(config.get("layers_config") or [])
        if contract_errors:
            raise ValueError(
                "Architecture block validation failed: " + "; ".join(contract_errors)
            )

        # Validate configuration schema before saving
        from .validator import ArchitectureValidator
        errs = ArchitectureValidator.validate_config_schema(config)
        if errs:
            raise ValueError(f"Architecture validation failed: {'; '.join(errs)}")

        # Calculate exact parameter counts
        stats = ParameterCalculator.calculate(config)
        config["id"] = target_path.stem
        config["workspace_id"] = config.get("workspace_id", "default")
        config["total_parameters"] = stats["total_parameters"]
        config["updated_at"] = time.time()
        if "created_at" not in config:
            config["created_at"] = time.time()

        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        os.replace(temp_path, target_path)
        logger.info("Saved network %s to registry (%d parameters)", config["id"], stats["total_parameters"])
        return config

    def clone_network(self, network_id: str, new_id: str, new_name: str, workspace_id: str = "default") -> Optional[Dict[str, Any]]:
        """Clones an existing network under a new ID and name with path traversal validation and workspace isolation."""
        self._validate_and_resolve_path(new_id)
        orig = self.get_network(network_id)
        if not orig:
            return None

        cloned = orig.copy()
        cloned["id"] = new_id
        cloned["name"] = new_name
        cloned["workspace_id"] = workspace_id
        cloned["description"] = f"Cloned from {orig.get('name', network_id)}"
        cloned["version"] = "1.0"
        cloned["created_at"] = time.time()
        cloned["updated_at"] = time.time()

        return self.save_network(new_id, cloned)

    def delete_network(self, network_id: str) -> bool:
        """Deletes a network definition from the registry (General Causal LM baseline is protected)."""
        try:
            path = self._validate_and_resolve_path(network_id)
        except ValueError as e:
            logger.warning("Rejected invalid network ID in delete_network: %s", e)
            return False

        if path.stem == "general_causal_48m":
            logger.warning("Cannot delete General Causal LM 48.5M baseline architecture.")
            return False

        if path.exists():
            path.unlink()
            return True
        return False

