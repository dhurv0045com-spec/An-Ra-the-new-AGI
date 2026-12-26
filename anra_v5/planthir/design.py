"""Typed experimental factors/contrasts, transitive cohort leakage audit, and paired-seed Holm-Bonferroni analysis."""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

ALLOWED_FACTOR_TYPES = (
    "architecture",
    "objective",
    "lr",
    "schedule",
    "sampling",
    "precision",
    "seed_group",
    "dataset",
    "custom",
)


@dataclass(frozen=True, slots=True)
class TypedFactorSpec:
    """Explicit factor declaration naming what is permitted to vary and over what levels."""

    factor_name: str
    factor_type: str
    control_value: Any
    levels: tuple[Any, ...]
    schema: str = "anra-planthir-typed-factor-v1"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.schema != "anra-planthir-typed-factor-v1":
            raise ValueError("unsupported TypedFactorSpec schema")
        if not self.factor_name or not isinstance(self.factor_name, str):
            raise ValueError("factor_name must be a non-empty string")
        if self.factor_type not in ALLOWED_FACTOR_TYPES:
            raise ValueError(f"unsupported factor_type {self.factor_type!r}")
        if not self.levels:
            raise ValueError(f"factor {self.factor_name!r} must declare at least one level")


@dataclass(frozen=True, slots=True)
class TypedContrastSpec:
    """Preregistered typed contrast specifying control/treatment arms, varied factor, and endpoint."""

    contrast_id: str
    factor_name: str
    control_arm_id: str
    treatment_arm_id: str
    target_mechanism: str
    held_constant: tuple[str, ...] = ()
    expected_treatment_value: Any = None
    primary_endpoint: str = "accuracy"
    expected_direction: str = "greater"
    schema: str = "anra-planthir-typed-contrast-v1"

    def __post_init__(self) -> None:
        if self.schema != "anra-planthir-typed-contrast-v1":
            raise ValueError("unsupported TypedContrastSpec schema")
        if not self.contrast_id or not self.factor_name or not self.control_arm_id or not self.treatment_arm_id:
            raise ValueError("TypedContrastSpec requires contrast_id, factor_name, control_arm_id, and treatment_arm_id")
        if self.control_arm_id == self.treatment_arm_id:
            raise ValueError("TypedContrastSpec control_arm_id and treatment_arm_id must differ")
        if self.expected_direction not in ("greater", "less", "two_sided"):
            raise ValueError("expected_direction must be 'greater', 'less', or 'two_sided'")


@dataclass(frozen=True, slots=True)
class CohortClusterSpec:
    """Explicit cluster/cohort declaration linking related worlds, base graphs, and D2 groups."""

    cluster_id: str
    world_ids: tuple[str, ...] = ()
    base_world_ids: tuple[str, ...] = ()
    group_ids: tuple[str, ...] = ()
    weight: float = 1.0
    split: str = ""


@dataclass(frozen=True, slots=True)
class SeedPairSpec:
    """Paired (init_seed, order_seed) unit for paired causal/performance comparisons."""

    pair_id: str
    init_seed: int
    order_seed: int
    cluster_id: str | None = None


def _extract_arm_factors(arm: Any, *, canonical_fn: Callable[[Any], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    if canonical_fn is not None:
        arch_cfg = dict(canonical_fn(arm))
    elif getattr(arm, "model_spec", None) is not None and hasattr(arm.model_spec, "canonical"):
        arch_cfg = dict(arm.model_spec.canonical())
    elif getattr(arm, "v8_spec", None) is not None and hasattr(arm.v8_spec, "canonical"):
        arch_cfg = dict(arm.v8_spec.canonical())
    else:
        arch_cfg = {"architecture": getattr(arm, "architecture_family", "")}
    recipe = arm.recipe
    factors: dict[str, Any] = {
        "architecture": getattr(arm, "architecture_family", None),
        "model_config": arch_cfg,
        "lr": float(recipe.lr),
        "clip": float(recipe.clip),
        "total_updates": int(recipe.total_updates),
        "batch_size": int(recipe.batch_size),
        "micro_batch_size": int(recipe.micro_batch_size),
        "objective": str(recipe.objective),
        "sampling": str(recipe.sampling),
        "schedule": str(recipe.schedule),
        "precision": str(recipe.precision),
        "dataset_identity": str(arm.dataset_identity),
        "device": str(getattr(arm, "device", "cpu")),
        "init_seed": int(recipe.seed),
        "order_seed": int(getattr(arm, "order_seed", 0)),
        "seed_group": (int(recipe.seed), int(getattr(arm, "order_seed", 0))),
        "backend_id": str(getattr(arm, "backend_id", "v8")),
        "policy_mode": str(getattr(arm, "policy_mode", "raw")),
    }
    for rk in ("eq_weight", "cf_weight", "cf_margin", "action_weight"):
        if hasattr(recipe, rk):
            factors[rk] = float(getattr(recipe, rk))
    for mk, mv in arch_cfg.items():
        if mk not in ("architecture", "schema", "total_parameters", "added_parameters", "base_spec", "base_spec_sha256", "output_mapping", "policy_interface"):
            factors.setdefault(str(mk), mv)
    extra_factors = getattr(arm, "custom_factors", None)
    if isinstance(extra_factors, Mapping):
        for k, v in extra_factors.items():
            factors[str(k)] = v
    return factors


_ARCH_HEAD_KEYS = {
    "pointer_dim",
    "copy_enabled",
    "recurrent_dim",
    "recurrent_steps",
    "bottleneck_width",
    "num_slots",
    "slot_dim",
    "slot_edge_hidden",
    "agg_iterations",
    "msg_iterations",
    "cap_hidden_dim",
    "cap_r_hidden",
    "noedge_mlp_dim",
    "output_mapping",
    "policy_interface",
}
_OBJ_COMPANION_KEYS = {"eq_weight", "cf_weight", "cf_margin", "action_weight"}


def _factor_diffs(
    ctrl: Mapping[str, Any],
    trt: Mapping[str, Any],
    *,
    declared_factor: str | None = None,
    extra_arch_head_keys: Sequence[str] = (),
) -> list[str]:
    changed: list[str] = []
    arch_changed = ctrl.get("architecture") != trt.get("architecture")
    obj_changed = ctrl.get("objective") != trt.get("objective")
    head_keys = _ARCH_HEAD_KEYS | {str(x) for x in extra_arch_head_keys}
    keys = sorted(set(ctrl) | set(trt))
    for k in keys:
        if k == "model_config":
            c_cfg = ctrl.get("model_config") or {}
            t_cfg = trt.get("model_config") or {}
            if c_cfg != t_cfg:
                for mk in sorted(set(c_cfg) | set(t_cfg)):
                    if mk in ("total_parameters", "added_parameters", "base_spec_sha256", "schema"):
                        continue
                    if c_cfg.get(mk) == t_cfg.get(mk):
                        continue
                    if mk == "architecture" or (arch_changed and mk in head_keys):
                        if "architecture" not in changed:
                            changed.append("architecture")
                    elif mk == "base_spec":
                        changed.append("model_size")
                    else:
                        changed.append(str(mk))
            continue
        if k in head_keys and arch_changed and declared_factor == "architecture":
            continue
        if k in _OBJ_COMPANION_KEYS and obj_changed and declared_factor == "objective":
            continue
        if k in ("init_seed", "order_seed", "seed_group"):
            continue
        if ctrl.get(k) != trt.get(k):
            changed.append(k)
    if ctrl.get("seed_group") != trt.get("seed_group"):
        changed.append("seed_group")
    return sorted(set(changed))


def audit_typed_experimental_design(
    control_arm: Any,
    treatment_arms: Sequence[Any],
    *,
    factors: Sequence[TypedFactorSpec] = (),
    typed_contrasts: Sequence[TypedContrastSpec] = (),
    canonical_fn: Callable[[Any], Mapping[str, Any]] | None = None,
    extra_arch_head_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Fail closed when declared factors do not vary, treatments are missing, or undeclared confounds differ."""

    arms_by_id: dict[str, Any] = {control_arm.arm_id: control_arm}
    for arm in treatment_arms:
        if arm.arm_id in arms_by_id:
            return {
                "schema": "anra-planthir-typed-design-audit-v1",
                "passed": False,
                "status": "INVALID_DESIGN",
                "violations": [{"code": "DUPLICATE_ARM_ID", "arm_id": arm.arm_id}],
                "contrast_checks": [],
                "factor_coverage": [],
            }
        arms_by_id[arm.arm_id] = arm

    arm_factors = {aid: _extract_arm_factors(arm, canonical_fn=canonical_fn) for aid, arm in arms_by_id.items()}
    violations: list[dict[str, Any]] = []
    contrast_checks: list[dict[str, Any]] = []
    factor_coverage: list[dict[str, Any]] = []

    if not treatment_arms:
        violations.append({"code": "MISSING_TREATMENT_ARMS", "detail": "at least one treatment arm is required"})

    declared_factor_names = {f.factor_name for f in factors}
    for fspec in factors:
        fspec.validate()
        observed_vals = [arm_factors[aid].get(fspec.factor_name) for aid in arms_by_id]
        distinct_vals = []
        for v in observed_vals:
            if v not in distinct_vals:
                distinct_vals.append(v)
        varies = len(distinct_vals) > 1
        if not varies:
            violations.append(
                {
                    "code": "NON_VARYING_DECLARED_FACTOR",
                    "factor_name": fspec.factor_name,
                    "observed_value": distinct_vals[0] if distinct_vals else None,
                }
            )
        if arm_factors[control_arm.arm_id].get(fspec.factor_name) != fspec.control_value:
            violations.append(
                {
                    "code": "CONTROL_VALUE_MISMATCH",
                    "factor_name": fspec.factor_name,
                    "expected": fspec.control_value,
                    "observed": arm_factors[control_arm.arm_id].get(fspec.factor_name),
                }
            )
        factor_coverage.append(
            {
                "factor_name": fspec.factor_name,
                "varies_across_arms": varies,
                "distinct_level_count": len(distinct_vals),
            }
        )

    for con in typed_contrasts:
        codes: list[str] = []
        if con.control_arm_id not in arms_by_id or con.treatment_arm_id not in arms_by_id:
            codes.append("MISSING_CONTRAST_ARM")
            violations.append({"code": "MISSING_CONTRAST_ARM", "contrast_id": con.contrast_id})
            contrast_checks.append({"contrast_id": con.contrast_id, "passed": False, "codes": codes})
            continue
        if factors and con.factor_name not in declared_factor_names:
            codes.append("UNDECLARED_CONTRAST_FACTOR")

        cf = arm_factors[con.control_arm_id]
        tf = arm_factors[con.treatment_arm_id]
        if cf.get(con.factor_name) == tf.get(con.factor_name):
            if not (
                con.factor_name == "architecture" and cf.get("model_config") != tf.get("model_config")
            ):
                codes.append("CONTRAST_FACTOR_CONSTANT")
        if con.expected_treatment_value is not None and tf.get(con.factor_name) != con.expected_treatment_value:
            codes.append("TREATMENT_VALUE_MISMATCH")

        diffs = _factor_diffs(
            cf,
            tf,
            declared_factor=con.factor_name,
            extra_arch_head_keys=extra_arch_head_keys,
        )
        undeclared = [d for d in diffs if d != con.factor_name]
        if undeclared:
            codes.append("UNDECLARED_CONFOUNDED_FACTOR")
        for hc in con.held_constant:
            if cf.get(hc) != tf.get(hc):
                codes.append(f"HELD_CONSTANT_VIOLATION:{hc}")

        if codes:
            violations.append(
                {
                    "code": codes[0],
                    "codes": codes,
                    "contrast_id": con.contrast_id,
                    "factor_name": con.factor_name,
                    "undeclared_diffs": undeclared,
                }
            )
        contrast_checks.append(
            {
                "contrast_id": con.contrast_id,
                "factor_name": con.factor_name,
                "passed": not codes,
                "codes": codes,
                "observed_diffs": diffs,
            }
        )

    # Ensure every treatment arm is paired by at least one typed_contrast if typed_contrasts provided
    if typed_contrasts:
        covered_trts = {c.treatment_arm_id for c in typed_contrasts}
        for arm in treatment_arms:
            if arm.arm_id not in covered_trts:
                violations.append({"code": "UNCOVERED_TREATMENT_ARM", "arm_id": arm.arm_id})

    passed = len(violations) == 0
    return {
        "schema": "anra-planthir-typed-design-audit-v1",
        "passed": passed,
        "status": "VALID_DESIGN" if passed else "INVALID_DESIGN",
        "violations": violations,
        "factor_coverage": factor_coverage,
        "contrast_checks": contrast_checks,
    }


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


_LINK_KEYS = (
    ("world", ("world_id", "task_id", "id")),
    ("base", ("base_world_id", "base_id")),
    ("parent", ("parent_world_id", "parent_id")),
    ("mate", ("counterfactual_mate_id", "mate_world_id", "eq_mate_id")),
    ("group", ("group_id",)),
    ("cohort", ("cohort_id", "cluster_id", "lineage_group", "base_signature", "signature")),
)


def _record_identifiers(rec: Mapping[str, Any]) -> list[str]:
    nodes: list[str] = []
    # Note: world, base, parent, and mate share the same world namespace so transitive chains
    # (world -> base -> parent -> world) collapse cleanly into one equivalence component!
    for key in ("world_id", "task_id", "id", "base_world_id", "base_id", "parent_world_id", "parent_id", "counterfactual_mate_id", "mate_world_id", "eq_mate_id"):
        val = rec.get(key)
        if val not in (None, ""):
            nodes.append(f"world:{val}")
    for key in ("group_id",):
        val = rec.get(key)
        if val not in (None, ""):
            nodes.append(f"group:{val}")
    for key in ("cohort_id", "cluster_id", "lineage_group", "base_signature", "signature"):
        val = rec.get(key)
        if val not in (None, ""):
            nodes.append(f"cohort:{val}")
    links = rec.get("related_world_ids")
    if isinstance(links, Sequence) and not isinstance(links, (str, bytes)):
        for lv in links:
            if lv not in (None, ""):
                nodes.append(f"world:{lv}")
    return nodes


def _canon_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def canonical_graph_isomorphism_hash(
    edges: Sequence[tuple[Any, Any] | Mapping[str, Any]],
    *,
    directed: bool = True,
    node_labels: Mapping[Any, Any] | None = None,
) -> str:
    """Compute a 1-WL color-refinement graph hash invariant under arbitrary vertex renaming and edge order."""

    nodes_set: set[str] = set()
    edge_tuples: list[tuple[str, str, str]] = []
    for e in edges:
        if isinstance(e, Mapping):
            u = str(e.get("src", e.get("u", e.get("from", ""))))
            v = str(e.get("dst", e.get("v", e.get("to", ""))))
            lbl = str(e.get("label", e.get("rel", e.get("edge_type", ""))))
        elif isinstance(e, (tuple, list)) and len(e) >= 2:
            u = str(e[0])
            v = str(e[1])
            lbl = str(e[2]) if len(e) >= 3 and e[2] is not None else ""
        else:
            continue
        nodes_set.add(u)
        nodes_set.add(v)
        edge_tuples.append((u, v, lbl))

    lbl_map: dict[str, Any] = {}
    if node_labels is not None:
        for k, val in node_labels.items():
            ks = str(k)
            nodes_set.add(ks)
            lbl_map[ks] = val

    if not nodes_set:
        return sha256(b"empty-graph").hexdigest()

    out_adj: dict[str, list[tuple[str, str]]] = {n: [] for n in nodes_set}
    in_adj: dict[str, list[tuple[str, str]]] = {n: [] for n in nodes_set}
    for u, v, lbl in edge_tuples:
        out_adj[u].append((v, lbl))
        in_adj[v].append((u, lbl))
        if not directed and u != v:
            out_adj[v].append((u, lbl))
            in_adj[u].append((v, lbl))

    colors: dict[str, str] = {
        n: sha256(_canon_bytes([lbl_map.get(n, None), len(out_adj[n]), len(in_adj[n]) if directed else 0])).hexdigest()[:16]
        for n in nodes_set
    }
    for _ in range(4):
        next_colors: dict[str, str] = {}
        for n in nodes_set:
            out_sigs = sorted((lbl, colors[nbr]) for nbr, lbl in out_adj[n])
            if directed:
                in_sigs = sorted((lbl, colors[nbr]) for nbr, lbl in in_adj[n])
                sig_obj = [colors[n], out_sigs, in_sigs]
            else:
                sig_obj = [colors[n], out_sigs]
            next_colors[n] = sha256(_canon_bytes(sig_obj)).hexdigest()[:16]
        colors = next_colors

    edge_color_sigs = sorted(
        (lbl, colors[u], colors[v]) if directed else (lbl, *sorted((colors[u], colors[v])))
        for u, v, lbl in edge_tuples
    )
    return sha256(
        _canon_bytes(
            {
                "directed": bool(directed),
                "n_nodes": len(nodes_set),
                "n_edges": len(edge_tuples),
                "node_colors": sorted(colors.values()),
                "edge_colors": edge_color_sigs,
            }
        )
    ).hexdigest()


_ATOM_STR_RE = re.compile(r"^\s*([^\s(]+)\s*\((.*)\)\s*$")


def _parse_horn_atom(atom: Any) -> tuple[str, tuple[str, ...]]:
    if isinstance(atom, Mapping):
        pred = str(atom.get("pred", atom.get("predicate", atom.get("rel", "rel")))).strip()
        raw_args = atom.get("args", atom.get("terms", ()))
        args = tuple(str(a).strip() for a in raw_args) if isinstance(raw_args, (list, tuple)) else (str(raw_args),)
        return pred, args
    if isinstance(atom, (tuple, list)) and atom:
        pred = str(atom[0]).strip()
        if len(atom) == 2 and isinstance(atom[1], (tuple, list)):
            args = tuple(str(a).strip() for a in atom[1])
        else:
            args = tuple(str(a).strip() for a in atom[1:])
        return pred, args
    if isinstance(atom, str):
        m = _ATOM_STR_RE.match(atom.strip())
        if m:
            pred = m.group(1).strip()
            args_raw = m.group(2).strip()
            args = tuple(a.strip() for a in args_raw.split(",") if a.strip()) if args_raw else ()
            return pred, args
        return atom.strip(), ()
    return str(atom), ()


def canonical_horn_clause_hash(
    clauses: Sequence[Any],
    *,
    query: Any = None,
    normalize_predicates: bool = True,
) -> str:
    """Compute canonical structural hash over Horn clauses & optional query via typed 1-WL bipartite refinement."""

    wl_edges: list[tuple[str, str, str]] = []
    wl_labels: dict[str, Any] = {}

    def _add_atom(atom_id: str, atom_obj: Any, *, kind: str) -> None:
        pred, args = _parse_horn_atom(atom_obj)
        wl_labels[atom_id] = f"{kind}:{len(args)}" if normalize_predicates else f"{kind}:{pred}:{len(args)}"
        for idx, arg in enumerate(args):
            ent_id = f"E:{arg}"
            wl_labels.setdefault(ent_id, "ENT")
            wl_edges.append((atom_id, ent_id, f"ARG:{idx}"))

    for c_idx, clause in enumerate(clauses):
        rule_id = f"R:{c_idx}"
        wl_labels[rule_id] = "RULE"
        premises: Sequence[Any] = ()
        head: Any = None
        if isinstance(clause, Mapping):
            premises = clause.get("body", clause.get("premises", clause.get("if", ())))
            head = clause.get("head", clause.get("conclusion", clause.get("then")))
        elif isinstance(clause, str) and "->" in clause:
            lhs, rhs = clause.split("->", 1)
            premises = [p.strip() for p in lhs.split("&") if p.strip()]
            head = rhs.strip()
        elif isinstance(clause, (tuple, list)) and len(clause) == 2:
            raw_p, head = clause
            premises = raw_p if isinstance(raw_p, (list, tuple)) else (raw_p,)
        elif isinstance(clause, (tuple, list)) and clause:
            premises = clause[:-1]
            head = clause[-1]
        for p_idx, prem in enumerate(premises):
            a_id = f"A:{c_idx}:p{p_idx}"
            _add_atom(a_id, prem, kind="ATOM")
            wl_edges.append((rule_id, a_id, "BODY"))
        if head is not None:
            h_id = f"A:{c_idx}:h"
            _add_atom(h_id, head, kind="ATOM")
            wl_edges.append((h_id, rule_id, "HEAD"))

    if query is not None:
        q_items = query if isinstance(query, (list, tuple)) and query and not isinstance(query[0], str) else (query,)
        for q_idx, q_atom in enumerate(q_items):
            _add_atom(f"Q:{q_idx}", q_atom, kind="QUERY")

    return canonical_graph_isomorphism_hash(wl_edges, directed=True, node_labels=wl_labels)


_DEFAULT_ALPHA_KEYS: tuple[str, ...] = ("var", "entity", "symbol", "name", "node", "person")


def canonical_ast_hash(
    node: Any,
    *,
    alpha_rename_keys: Sequence[str] = _DEFAULT_ALPHA_KEYS,
) -> str:
    """Compute a structural SHA-256 hash over nested AST/dict structures modulo identifier alpha-renaming."""

    rename_set = {str(k).strip().lower() for k in alpha_rename_keys}
    rename_map: dict[str, str] = {}

    def _rename_scalar(val: Any) -> str:
        key = str(val)
        if key not in rename_map:
            rename_map[key] = f"V{len(rename_map)}"
        return rename_map[key]

    def _walk(obj: Any, *, under_rename_key: bool = False) -> Any:
        if isinstance(obj, Mapping):
            out: dict[str, Any] = {}
            for k in sorted(obj.keys(), key=lambda x: str(x)):
                ks = str(k)
                out[ks] = _walk(obj[k], under_rename_key=(ks.lower() in rename_set))
            return out
        if isinstance(obj, (list, tuple)):
            return [_walk(item, under_rename_key=under_rename_key) for item in obj]
        if isinstance(obj, (set, frozenset)):
            walked = [_walk(item, under_rename_key=under_rename_key) for item in obj]
            return sorted(walked, key=lambda x: _canon_bytes(x))
        if under_rename_key and isinstance(obj, (str, int)):
            return _rename_scalar(obj)
        return obj

    return sha256(_canon_bytes(_walk(node))).hexdigest()


def canonical_structural_hash(
    record: Mapping[str, Any],
    *,
    custom_hash_fn: Callable[[Mapping[str, Any]], str | None] | None = None,
) -> str | None:
    """Resolve canonical AST / graph / Horn-clause hash for structural split-disjointness custody."""

    if custom_hash_fn is not None:
        res = custom_hash_fn(record)
        if res not in (None, ""):
            return str(res)
    for k in ("canonical_structural_hash", "structural_hash"):
        v = record.get(k)
        if v not in (None, ""):
            return str(v)

    if isinstance(record.get("edges"), Sequence) and not isinstance(record.get("edges"), (str, bytes)):
        return canonical_graph_isomorphism_hash(
            record["edges"],
            directed=bool(record.get("directed", True)),
            node_labels=record.get("node_labels") if isinstance(record.get("node_labels"), Mapping) else None,
        )
    if isinstance(record.get("graph"), Mapping) and isinstance(record["graph"].get("edges"), Sequence):
        g = record["graph"]
        return canonical_graph_isomorphism_hash(
            g["edges"],
            directed=bool(g.get("directed", record.get("directed", True))),
            node_labels=g.get("node_labels") if isinstance(g.get("node_labels"), Mapping) else None,
        )

    clauses = record.get("horn_clauses", record.get("clauses"))
    if isinstance(clauses, Sequence) and not isinstance(clauses, (str, bytes)):
        return canonical_horn_clause_hash(
            clauses,
            query=record.get("query"),
            normalize_predicates=bool(record.get("normalize_predicates", True)),
        )

    for ast_key in ("ast", "problem_spec"):
        if ast_key in record and record[ast_key] is not None:
            return canonical_ast_hash(record[ast_key])
    return None


def validate_cohort_and_split_transitivity(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    cohorts: Sequence[CohortClusterSpec] = (),
    structural_hash_fn: Callable[[Mapping[str, Any]], str | None] | None = None,
    check_structural_isomorphism: bool = False,
    check_prompt_exact: bool = False,
    fail_closed: bool = False,
) -> dict[str, Any]:
    """Build transitive union-find equivalence classes across world/cohort/structural links and detect split leaks."""

    uf = _UnionFind()
    split_nodes: dict[str, list[tuple[str, str]]] = {}
    struct_by_split: dict[str, set[str]] = {}
    prompt_by_split: dict[str, set[str]] = {}
    use_struct = bool(check_structural_isomorphism or structural_hash_fn is not None)

    for c in cohorts:
        c_node = f"cohort:{c.cluster_id}"
        for wid in c.world_ids:
            uf.union(c_node, f"world:{wid}")
        for bwid in c.base_world_ids:
            uf.union(c_node, f"world:{bwid}")
        for gid in c.group_ids:
            uf.union(c_node, f"group:{gid}")
        if c.split:
            split_nodes.setdefault(c.split, []).append((c_node, c.cluster_id))

    for split_name, records in splits.items():
        sname = str(split_name)
        lst = split_nodes.setdefault(sname, [])
        for idx, rec in enumerate(records):
            nodes = _record_identifiers(rec)
            if use_struct:
                sh = canonical_structural_hash(rec, custom_hash_fn=structural_hash_fn)
                if sh is not None:
                    snode = f"struct:{sh}"
                    nodes.append(snode)
                    struct_by_split.setdefault(sh, set()).add(sname)
            if check_prompt_exact:
                for pkey in ("public_prompt", "prompt", "rendered_text"):
                    pval = rec.get(pkey)
                    if isinstance(pval, str) and pval.strip():
                        ph = sha256(pval.strip().encode("utf-8")).hexdigest()
                        nodes.append(f"prompt:{ph}")
                        prompt_by_split.setdefault(ph, set()).add(sname)
                        break
            if not nodes:
                nodes = [f"rec:{split_name}:{idx}"]
            head = nodes[0]
            for other in nodes[1:]:
                uf.union(head, other)
            lst.append((head, str(rec.get("world_id") or rec.get("task_id") or rec.get("id") or f"idx-{idx}")))

    comp_to_splits: dict[str, dict[str, list[str]]] = {}
    for split_name, items in split_nodes.items():
        for node, label in items:
            root = uf.find(node)
            comp_to_splits.setdefault(root, {}).setdefault(split_name, []).append(label)

    leaks: list[dict[str, Any]] = []
    for root, by_split in sorted(comp_to_splits.items()):
        if len(by_split) > 1:
            leaks.append(
                {
                    "component_root": root,
                    "splits": sorted(by_split),
                    "members_by_split": by_split,
                }
            )

    structural_leaks = [
        {"structural_hash": sh, "splits": sorted(sp_set)}
        for sh, sp_set in sorted(struct_by_split.items())
        if len(sp_set) > 1
    ]
    prompt_leak_count = sum(1 for sp_set in prompt_by_split.values() if len(sp_set) > 1)

    passed = len(leaks) == 0
    if fail_closed and not passed:
        raise ValueError(
            f"SPLIT_DISJOINTNESS_VIOLATION: {len(leaks)} cross-split leak(s) detected "
            f"(structural={len(structural_leaks)}, prompt={prompt_leak_count})"
        )

    return {
        "schema": "anra-planthir-cohort-transitivity-v1",
        "passed": passed,
        "status": "NO_TRANSITIVE_LEAKAGE" if passed else "TRANSITIVE_COHORT_LEAKAGE",
        "split_counts": {k: len(v) for k, v in split_nodes.items()},
        "component_count": len(comp_to_splits),
        "leak_count": len(leaks),
        "leaks": leaks,
        "structural_leak_count": len(structural_leaks),
        "structural_leaks": structural_leaks,
        "prompt_leak_count": prompt_leak_count,
    }


def _resolve_split_family_label(
    rec: Mapping[str, Any],
    *,
    family_key: str = "family",
    fallback_family_keys: Sequence[str] = ("family_id", "task_family", "category"),
) -> str:
    for cand_key in (family_key, *fallback_family_keys):
        val = rec.get(str(cand_key))
        if val is not None and str(val).strip() != "":
            return str(val)
    return "_default"


def verify_split_disjointness(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    structural_hash_fn: Callable[[Mapping[str, Any]], str | None] | None = None,
    check_structural_isomorphism: bool = True,
    check_prompt_exact: bool = True,
    cohorts: Sequence[CohortClusterSpec] = (),
    min_per_split: Mapping[str, int] | None = None,
    min_per_family: int | None = None,
    family_key: str = "family",
    fallback_family_keys: Sequence[str] = ("family_id", "task_family", "category"),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Fail-closed split-disjointness verifier catching ID, exact-prompt, isomorphic, and under-quota split checks."""

    if min_per_family is not None and int(min_per_family) < 1:
        raise ValueError(f"min_per_family must be >= 1, got {min_per_family!r}")

    res = validate_cohort_and_split_transitivity(
        splits,
        cohorts=cohorts,
        structural_hash_fn=structural_hash_fn,
        check_structural_isomorphism=check_structural_isomorphism,
        check_prompt_exact=check_prompt_exact,
        fail_closed=False,
    )

    per_family_counts: dict[str, dict[str, int]] = {}
    for split_name, records in splits.items():
        sname = str(split_name)
        fam_map: dict[str, int] = {}
        for rec in records:
            fam = _resolve_split_family_label(
                rec,
                family_key=family_key,
                fallback_family_keys=fallback_family_keys,
            )
            fam_map[fam] = fam_map.get(fam, 0) + 1
        per_family_counts[sname] = {k: fam_map[k] for k in sorted(fam_map)}

    underquota_splits: list[dict[str, Any]] = []
    if min_per_split is not None:
        for raw_sname, req_cnt in sorted(min_per_split.items()):
            sname = str(raw_sname)
            obs_cnt = int(res["split_counts"].get(sname, 0))
            if obs_cnt < int(req_cnt):
                underquota_splits.append({"split": sname, "observed": obs_cnt, "required": int(req_cnt)})

    underquota_families: list[dict[str, Any]] = []
    if min_per_family is not None:
        req_fam = int(min_per_family)
        for split_name in sorted(str(k) for k in splits):
            obs_split = int(res["split_counts"].get(split_name, 0))
            if obs_split == 0:
                underquota_families.append({"split": split_name, "family": "*", "observed": 0, "required": req_fam})
                continue
            for fam, cnt in per_family_counts.get(split_name, {}).items():
                if int(cnt) < req_fam:
                    underquota_families.append(
                        {"split": split_name, "family": fam, "observed": int(cnt), "required": req_fam}
                    )

    quota_checked = bool(min_per_split is not None or min_per_family is not None)
    quota_passed = not underquota_splits and not underquota_families
    quota_check = {
        "checked": quota_checked,
        "passed": quota_passed,
        "min_per_split": ({str(k): int(v) for k, v in min_per_split.items()} if min_per_split is not None else None),
        "min_per_family": (int(min_per_family) if min_per_family is not None else None),
        "per_family_counts": per_family_counts,
        "underquota_splits": underquota_splits,
        "underquota_families": underquota_families,
    }

    leaks_passed = bool(res["passed"])
    passed = bool(leaks_passed and quota_passed)
    res["quota_check"] = quota_check
    res["passed"] = passed
    if not leaks_passed:
        res["status"] = "TRANSITIVE_COHORT_LEAKAGE"
    elif not quota_passed:
        res["status"] = "UNDERQUOTA_SPLIT_DISJOINTNESS_CHECK"

    if fail_closed and not leaks_passed:
        raise ValueError(
            f"SPLIT_DISJOINTNESS_VIOLATION: {int(res['leak_count'])} cross-split leak(s) detected "
            f"(structural={int(res['structural_leak_count'])}, prompt={int(res['prompt_leak_count'])})"
        )
    if fail_closed and not quota_passed:
        raise ValueError(
            f"UNDERQUOTA_SPLIT_DISJOINTNESS_CHECK: split disjointness checked below required production quota "
            f"(underquota_splits={underquota_splits}, underquota_families={underquota_families}); "
            f"re-run at >= production quota to prevent cloud split-overlap crashes"
        )
    return res


def verify_production_split_disjointness(
    split_builder: Callable[..., Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    production_quota: int,
    quota_kwarg: str = "per_family",
    builder_kwargs: Mapping[str, Any] | None = None,
    min_per_split: Mapping[str, int] | None = None,
    min_per_family: int | None = None,
    family_key: str = "family",
    fallback_family_keys: Sequence[str] = ("family_id", "task_family", "category"),
    structural_hash_fn: Callable[[Mapping[str, Any]], str | None] | None = None,
    check_structural_isomorphism: bool = True,
    check_prompt_exact: bool = True,
    cohorts: Sequence[CohortClusterSpec] = (),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Build splits at full production quota and enforce both zero cross-split leakage and quota floors locally."""

    prod_q = int(production_quota)
    if prod_q < 1:
        raise ValueError(f"production_quota must be >= 1, got {production_quota!r}")
    call_kwargs = dict(builder_kwargs or {})
    call_kwargs[str(quota_kwarg)] = prod_q
    splits = split_builder(**call_kwargs)
    eff_min_family = int(min_per_family) if min_per_family is not None else prod_q
    report = verify_split_disjointness(
        splits,
        structural_hash_fn=structural_hash_fn,
        check_structural_isomorphism=check_structural_isomorphism,
        check_prompt_exact=check_prompt_exact,
        cohorts=cohorts,
        min_per_split=min_per_split,
        min_per_family=eff_min_family,
        family_key=family_key,
        fallback_family_keys=fallback_family_keys,
        fail_closed=fail_closed,
    )
    report["production_quota"] = prod_q
    report["quota_kwarg"] = str(quota_kwarg)
    return report


def _student_t_pdf(t: float, df: int) -> float:
    return math.exp(
        math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)
    ) * ((1.0 + (t * t) / df) ** (-0.5 * (df + 1)))


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    if not math.isfinite(t_abs):
        return 0.0
    if t_abs <= 0.0:
        return 1.0
    if df >= 200:
        # Normal tail via erfc is accurate to >6 decimal places at large df
        return float(math.erfc(t_abs / math.sqrt(2.0)))
    # Composite Simpson integration from 0 to t_abs over t PDF
    steps = 400
    h = t_abs / steps
    s = _student_t_pdf(0.0, df) + _student_t_pdf(t_abs, df)
    for k in range(1, steps):
        coeff = 4.0 if k % 2 == 1 else 2.0
        s += coeff * _student_t_pdf(k * h, df)
    cdf_half = (h / 3.0) * s
    return float(max(0.0, min(1.0, 1.0 - 2.0 * cdf_half)))


def _student_t_crit(alpha: float, df: int) -> float:
    target = alpha
    lo, hi = 0.0, 200.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analyze_paired_seed_runs(
    observations: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 17,
) -> dict[str, Any]:
    """Compute paired-seed intervals and Holm-Bonferroni corrected p-values across contrasts."""

    if not observations:
        return {
            "schema": "anra-planthir-paired-seed-analysis-v1",
            "passed": False,
            "status": "INVALID_INFERENCE",
            "alpha": float(alpha),
            "defects": ["NO_OBSERVATIONS"],
            "contrasts": {},
        }

    by_contrast: dict[str, list[Mapping[str, Any]]] = {}
    for row in observations:
        cid = str(row.get("contrast_id", "default"))
        by_contrast.setdefault(cid, []).append(row)

    results: dict[str, dict[str, Any]] = {}
    valid_pvals: list[tuple[str, float]] = []
    global_defects: list[str] = []

    for cid, rows in sorted(by_contrast.items()):
        defects: list[str] = []
        seen_pairs: set[str] = set()
        seen_seeds: set[tuple[int, int]] = set()
        deltas: list[float] = []
        per_seed_effects: list[dict[str, Any]] = []
        family_ses: list[float] = []
        cluster_counts: dict[str, int] = {}
        cluster_weights: dict[str, set[float]] = {}
        cluster_deltas: dict[str, list[float]] = {}

        for idx, r in enumerate(rows):
            pid = str(r.get("pair_id", f"pair-{idx}"))
            if pid in seen_pairs:
                defects.append(f"DUPLICATE_PAIR_ID:{pid}")
            seen_pairs.add(pid)
            init_s = r.get("init_seed")
            order_s = r.get("order_seed")
            if type(init_s) is not int or type(order_s) is not int:
                defects.append(f"INVALID_SEED_PAIR:{pid}")
            else:
                seed_key = (init_s, order_s)
                if seed_key in seen_seeds:
                    defects.append(f"DUPLICATE_SEED_PAIR:{seed_key}")
                seen_seeds.add(seed_key)

            cv = r.get("control_value")
            tv = r.get("treatment_value")
            if cv is None or tv is None:
                defects.append(f"MISSING_PAIR_MEMBER:{pid}")
                continue
            cf, tf = float(cv), float(tv)
            if not (math.isfinite(cf) and math.isfinite(tf)):
                defects.append(f"NONFINITE_OBSERVATION:{pid}")
                continue
            delta = tf - cf
            deltas.append(delta)

            cl = str(r.get("cluster_id") if r.get("cluster_id") not in (None, "") else pid)
            fam_se = r.get("family_se")
            fam_se_val = float(fam_se) if fam_se is not None and math.isfinite(float(fam_se)) else None
            if fam_se_val is not None:
                family_ses.append(fam_se_val)
            per_seed_effects.append(
                {
                    "pair_id": pid,
                    "init_seed": init_s,
                    "order_seed": order_s,
                    "cluster_id": cl,
                    "control_value": cf,
                    "treatment_value": tf,
                    "delta": float(delta),
                    "family_se": fam_se_val,
                }
            )
            cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
            cluster_deltas.setdefault(cl, []).append(delta)
            cw = r.get("cluster_weight", 1.0)
            try:
                cwf = float(cw)
            except (TypeError, ValueError):
                defects.append(f"INVALID_CLUSTER_WEIGHT:{cl}")
                cwf = 0.0
            if not math.isfinite(cwf) or cwf <= 0.0:
                defects.append(f"NONPOSITIVE_CLUSTER_WEIGHT:{cl}")
            cluster_weights.setdefault(cl, set()).add(cwf)

        if len(cluster_counts) < 2:
            defects.append("SINGLE_CLUSTER_OR_INSUFFICIENT_PAIRS")
        elif len(set(cluster_counts.values())) > 1 and not all(len(ws) == 1 and next(iter(ws)) != 1.0 for ws in cluster_weights.values()):
            defects.append("UNEQUAL_CLUSTER_SIZES")

        if any(len(ws) > 1 for ws in cluster_weights.values()):
            defects.append("INCONSISTENT_WITHIN_CLUSTER_WEIGHTS")

        if defects or len(deltas) < 2:
            if len(deltas) < 2 and "SINGLE_CLUSTER_OR_INSUFFICIENT_PAIRS" not in defects:
                defects.append("INSUFFICIENT_PAIRS")
            results[cid] = {
                "status": "INVALID_INFERENCE",
                "passed": False,
                "n_pairs": len(rows),
                "n_clusters": len(cluster_counts),
                "defects": sorted(set(defects)),
            }
            global_defects.extend(f"{cid}:{d}" for d in sorted(set(defects)))
            continue

        # Aggregate cluster-level paired effects (exact equal-cluster or cluster-mean summary)
        unit_deltas = [sum(ds) / len(ds) for ds in cluster_deltas.values()]
        m_units = len(unit_deltas)
        mean_d = sum(unit_deltas) / m_units
        var_d = sum((x - mean_d) ** 2 for x in unit_deltas) / (m_units - 1)
        se_d = math.sqrt(var_d / m_units)
        non_zero = [d for d in unit_deltas if d != 0.0]
        if not non_zero:
            sign_flip_p = 1.0
        elif all(d > 0.0 for d in non_zero) or all(d < 0.0 for d in non_zero):
            sign_flip_p = float(min(1.0, math.ldexp(2.0, -min(len(non_zero), 1000))))
        elif len(non_zero) <= 16:
            abs_obs = abs(sum(non_zero))
            extreme = 0
            n_nz = len(non_zero)
            for mask in range(1 << n_nz):
                signed_sum = sum(non_zero[k] if (mask >> k) & 1 else -non_zero[k] for k in range(n_nz))
                if abs(signed_sum) >= abs_obs - 1e-12:
                    extreme += 1
            sign_flip_p = float(extreme / (1 << n_nz))
        else:
            z_eq = sum(1.0 if d > 0.0 else -1.0 for d in non_zero) / math.sqrt(len(non_zero))
            sign_flip_p = float(math.erfc(abs(z_eq) / math.sqrt(2.0)))

        if se_d == 0.0:
            t_stat: float | None = None
            p_raw = float(sign_flip_p)
            ci_t = (mean_d, mean_d)
            variance_status = "DEGENERATE_ZERO_VARIANCE"
        else:
            t_stat = float(mean_d / se_d)
            df = m_units - 1
            p_raw = _student_t_two_sided_p(abs(t_stat), df)
            t_crit = _student_t_crit(alpha, df)
            ci_t = (mean_d - t_crit * se_d, mean_d + t_crit * se_d)
            variance_status = "NONZERO_VARIANCE"

        rng = random.Random(bootstrap_seed)
        boots: list[float] = []
        for _ in range(max(100, int(n_bootstrap))):
            sample = [unit_deltas[rng.randrange(m_units)] for _ in range(m_units)]
            boots.append(sum(sample) / m_units)
        boots.sort()
        lo_idx = max(0, min(len(boots) - 1, int(math.floor((alpha / 2.0) * len(boots)))))
        hi_idx = max(0, min(len(boots) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(boots))) - 1))

        results[cid] = {
            "status": "VALID_INFERENCE",
            "passed": True,
            "independent_unit": "seed_pair_cluster",
            "n_pairs": len(deltas),
            "n_clusters": m_units,
            "mean_paired_diff": float(mean_d),
            "se": float(se_d),
            "variance_status": variance_status,
            "t_stat": t_stat,
            "df": int(m_units - 1),
            "p_raw": float(p_raw),
            "sign_flip_p_value": sign_flip_p,
            "positive_count": sum(1 for d in unit_deltas if d > 0.0),
            "negative_count": sum(1 for d in unit_deltas if d < 0.0),
            "tie_count": sum(1 for d in unit_deltas if d == 0.0),
            "per_seed_effects": per_seed_effects,
            "family_uncertainty_conditional_on_seeds": (
                {"mean_family_se": float(sum(family_ses) / len(family_ses)), "reported_pairs": len(family_ses)}
                if family_ses
                else None
            ),
            "t_ci": [float(ci_t[0]), float(ci_t[1])],
            "bootstrap_ci": [float(boots[lo_idx]), float(boots[hi_idx])],
            "defects": [],
        }
        valid_pvals.append((cid, float(p_raw)))

    # Holm-Bonferroni correction across all valid contrasts simultaneously
    if valid_pvals:
        ranked = sorted(valid_pvals, key=lambda pair: pair[1])
        m = len(ranked)
        running_max = 0.0
        for idx, (cid, p_val) in enumerate(ranked):
            adj = min(1.0, (m - idx) * p_val)
            running_max = max(running_max, adj)
            results[cid]["p_holm"] = float(running_max)
            results[cid]["significant_holm"] = bool(running_max < alpha)

    passed = len(global_defects) == 0 and bool(valid_pvals)
    return {
        "schema": "anra-planthir-paired-seed-analysis-v1",
        "passed": passed,
        "status": "VALID_INFERENCE" if passed else "INVALID_INFERENCE",
        "alpha": float(alpha),
        "contrast_count": len(results),
        "valid_contrast_count": len(valid_pvals),
        "defects": sorted(set(global_defects)),
        "contrasts": results,
    }


def bootstrap_paired_families(
    control_scores: Mapping[str, float] | Sequence[float],
    treatment_scores: Mapping[str, float] | Sequence[float],
    *,
    resamples: int = 2000,
    seed: int = 1801,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Stratified paired-family bootstrap with exact sign-flip checks and zero-variance flagging."""
    if isinstance(control_scores, Mapping) and isinstance(treatment_scores, Mapping):
        if set(control_scores) != set(treatment_scores):
            raise ValueError("control_scores and treatment_scores mappings must contain identical family keys")
        keys = sorted(str(k) for k in control_scores)
        if not keys:
            raise ValueError("bootstrap_paired_families requires at least one paired family")
        ctrl_vals = [float(control_scores[k]) for k in keys]
        trt_vals = [float(treatment_scores[k]) for k in keys]
    elif not isinstance(control_scores, Mapping) and not isinstance(treatment_scores, Mapping):
        ctrl_vals = [float(v) for v in control_scores]
        trt_vals = [float(v) for v in treatment_scores]
        if not ctrl_vals or len(ctrl_vals) != len(trt_vals):
            raise ValueError("control_scores and treatment_scores sequences must have equal non-zero length")
    else:
        raise TypeError("control_scores and treatment_scores must both be mappings or both be sequences")

    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError("alpha must satisfy 0 < alpha < 1")

    deltas = [t - c for c, t in zip(ctrl_vals, trt_vals)]
    n = len(deltas)
    mean_d = float(sum(deltas) / n)
    ctrl_mean = float(sum(ctrl_vals) / n)
    trt_mean = float(sum(trt_vals) / n)
    pos_cnt = sum(1 for d in deltas if d > 0.0)
    neg_cnt = sum(1 for d in deltas if d < 0.0)
    tie_cnt = sum(1 for d in deltas if d == 0.0)
    zero_var = all(d == deltas[0] for d in deltas)
    variance_status = "DEGENERATE_ZERO_VARIANCE" if zero_var else "NONZERO_VARIANCE"

    non_zero = [d for d in deltas if d != 0.0]
    n_nz = len(non_zero)
    if n_nz == 0:
        sign_flip_p = 1.0
    elif n_nz <= 16:
        obs_abs = abs(sum(non_zero))
        extreme = 0
        total_signs = 1 << n_nz
        for mask in range(total_signs):
            s_val = sum(non_zero[j] if ((mask >> j) & 1) else -non_zero[j] for j in range(n_nz))
            if abs(s_val) >= obs_abs - 1e-12:
                extreme += 1
        sign_flip_p = float(extreme / total_signs)
    else:
        denom = math.hypot(*non_zero)
        z_eq = abs(sum(non_zero)) / denom if denom > 0.0 else 0.0
        sign_flip_p = float(math.erfc(z_eq / math.sqrt(2.0)))

    rng = random.Random(int(seed))
    n_boot = max(100, int(resamples))
    boots: list[float] = []
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
    le_zero = sum(1 for b in boots if b <= 0.0) / n_boot
    ge_zero = sum(1 for b in boots if b >= 0.0) / n_boot
    boot_p = float(min(1.0, 2.0 * min(le_zero, ge_zero)))

    return {
        "schema": "anra-planthir-family-bootstrap-v1",
        "n_families": n,
        "resamples": n_boot,
        "alpha": float(alpha),
        "control_mean": ctrl_mean,
        "treatment_mean": trt_mean,
        "mean_delta": mean_d,
        "positive_count": pos_cnt,
        "negative_count": neg_cnt,
        "tie_count": tie_cnt,
        "variance_status": variance_status,
        "sign_flip_p_value": sign_flip_p,
        "ci_low": float(boots[lo_idx]),
        "ci_high": float(boots[hi_idx]),
        "bootstrap_p_two_sided": boot_p,
    }


@dataclass(frozen=True, slots=True)
class PairedSeedObservation:
    """Typed matched-seed control vs treatment comparison row accepted by `analyze_paired_seed_runs`."""

    contrast_id: str
    pair_id: str
    init_seed: int
    order_seed: int
    control_arm_id: str
    treatment_arm_id: str
    control_value: float
    treatment_value: float
    family_se: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "contrast_id": str(self.contrast_id),
            "pair_id": str(self.pair_id),
            "init_seed": int(self.init_seed),
            "order_seed": int(self.order_seed),
            "control_arm_id": str(self.control_arm_id),
            "treatment_arm_id": str(self.treatment_arm_id),
            "control_value": float(self.control_value),
            "treatment_value": float(self.treatment_value),
        }
        if self.family_se is not None:
            out["family_se"] = float(self.family_se)
        return out


def _ep_first_and_final_action(rec: Mapping[str, Any]) -> tuple[tuple[str, Any] | None, tuple[str, Any] | None]:
    steps = rec.get("steps")
    if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)) and len(steps) > 0:
        s0, s_end = steps[0], steps[-1]
        if isinstance(s0, Mapping) and isinstance(s_end, Mapping):
            f = (str(s0.get("executed_op", s0.get("operation", ""))), s0.get("executed_arg", s0.get("argument")))
            l = (str(s_end.get("executed_op", s_end.get("operation", ""))), s_end.get("executed_arg", s_end.get("argument")))
            return f, l
    acts = rec.get("actions")
    if isinstance(acts, Sequence) and not isinstance(acts, (str, bytes)) and len(acts) > 0:
        return (acts[0][0], acts[0][1]), (acts[-1][0], acts[-1][1])
    if "executed_op" in rec or "operation" in rec:
        act = (str(rec.get("executed_op", rec.get("operation", ""))), rec.get("executed_arg", rec.get("argument")))
        return act, act
    return None, None


def compare_paired_episode_records(
    control_records: Sequence[Mapping[str, Any]],
    treatment_records: Sequence[Mapping[str, Any]],
    *,
    id_key: str = "world_id",
    base_key: str = "base_world_id",
    family_key: str = "family",
    view_key: str = "form",
) -> dict[str, Any]:
    """Compare paired control vs treatment episode traces on identical world IDs and surface opposing solves."""

    ctrl_by_id: dict[str, Mapping[str, Any]] = {}
    trt_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, r in enumerate(control_records):
        eid = str(r.get(id_key, "")).strip()
        if not eid:
            raise ValueError(f"control record at index {idx} missing {id_key!r}")
        if eid in ctrl_by_id:
            raise ValueError(f"duplicate {id_key!r} in control_records: {eid!r}")
        ctrl_by_id[eid] = r
    for idx, r in enumerate(treatment_records):
        eid = str(r.get(id_key, "")).strip()
        if not eid:
            raise ValueError(f"treatment record at index {idx} missing {id_key!r}")
        if eid in trt_by_id:
            raise ValueError(f"duplicate {id_key!r} in treatment_records: {eid!r}")
        trt_by_id[eid] = r

    if set(ctrl_by_id) != set(trt_by_id):
        miss_c = sorted(set(trt_by_id) - set(ctrl_by_id))
        miss_t = sorted(set(ctrl_by_id) - set(trt_by_id))
        raise ValueError(f"episode ID sets differ (missing_in_control={miss_c[:5]}, missing_in_treatment={miss_t[:5]})")
    if not ctrl_by_id:
        raise ValueError("compare_paired_episode_records requires non-empty paired records")

    both = 0
    trt_only = 0
    ctrl_only = 0
    neither = 0
    first_op_disagree = 0
    action_disagree = 0

    fam_stats: dict[str, dict[str, Any]] = {}
    view_stats: dict[str, dict[str, Any]] = {}
    trt_only_firstop_ids: list[str] = []
    trt_only_any_ids: list[str] = []
    ctrl_only_firstop_ids: list[str] = []
    ctrl_only_any_ids: list[str] = []
    distinct_bases: set[str] = set()

    for eid in sorted(ctrl_by_id):
        c = ctrl_by_id[eid]
        t = trt_by_id[eid]
        c_ok = bool(c.get("correct", c.get("raw_exact_correct", False)))
        t_ok = bool(t.get("correct", t.get("raw_exact_correct", False)))
        fam = str(c.get(family_key) or c.get("family_id") or c.get("category") or "default")
        view = str(c.get(view_key) or c.get("view") or c.get("cell_key") or "canonical")
        distinct_bases.add(str(c.get(base_key) or c.get("family_id") or eid))

        cf, cl = _ep_first_and_final_action(c)
        tf, tl = _ep_first_and_final_action(t)
        op_diff = (cf is not None and tf is not None and cf[0] != tf[0])
        act_diff = (cf != tf) or (cl != tl)
        if op_diff:
            first_op_disagree += 1
        if act_diff:
            action_disagree += 1

        if c_ok and t_ok:
            both += 1
            bucket = "both_solved"
        elif t_ok and not c_ok:
            trt_only += 1
            bucket = "treatment_only_solved"
            trt_only_any_ids.append(eid)
            if op_diff:
                trt_only_firstop_ids.append(eid)
        elif c_ok and not t_ok:
            ctrl_only += 1
            bucket = "control_only_solved"
            ctrl_only_any_ids.append(eid)
            if op_diff:
                ctrl_only_firstop_ids.append(eid)
        else:
            neither += 1
            bucket = "neither_solved"

        for grp_map, grp_key in ((fam_stats, fam), (view_stats, view)):
            entry = grp_map.setdefault(
                grp_key,
                {
                    "both_solved": 0,
                    "treatment_only_solved": 0,
                    "control_only_solved": 0,
                    "neither_solved": 0,
                    "episodes": 0,
                },
            )
            entry[bucket] += 1
            entry["episodes"] += 1

    def _finalize_groups(grp_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, v in sorted(grp_map.items()):
            n_g = max(1, v["episodes"])
            c_acc = (v["both_solved"] + v["control_only_solved"]) / n_g
            t_acc = (v["both_solved"] + v["treatment_only_solved"]) / n_g
            out[k] = {
                **v,
                "control_accuracy": float(c_acc),
                "treatment_accuracy": float(t_acc),
                "delta": float(t_acc - c_acc),
            }
        return out

    n_ep = len(ctrl_by_id)
    ctrl_acc = (both + ctrl_only) / n_ep
    trt_acc = (both + trt_only) / n_ep
    rule = "first_sorted_episode_id_with_opposing_correctness_and_first_op_divergence_fallback_any_opposing"
    return {
        "schema": "anra-planthir-paired-episode-comparison-v1",
        "episode_count": n_ep,
        "distinct_base_world_count": len(distinct_bases),
        "control_accuracy": float(ctrl_acc),
        "treatment_accuracy": float(trt_acc),
        "net_accuracy_delta": float(trt_acc - ctrl_acc),
        "both_solved": both,
        "treatment_only_solved": trt_only,
        "control_only_solved": ctrl_only,
        "neither_solved": neither,
        "first_operation_disagreement_count": first_op_disagree,
        "action_disagreement_count": action_disagree,
        "by_family": _finalize_groups(fam_stats),
        "by_view": _finalize_groups(view_stats),
        "contrasting_trace_ids": {
            "selection_rule": rule,
            "treatment_only_example_id": trt_only_firstop_ids[0] if trt_only_firstop_ids else (trt_only_any_ids[0] if trt_only_any_ids else None),
            "control_only_example_id": ctrl_only_firstop_ids[0] if ctrl_only_firstop_ids else (ctrl_only_any_ids[0] if ctrl_only_any_ids else None),
        },
    }


def _lookup_record_field(
    rec: Mapping[str, Any],
    key: str,
) -> Any:
    if key in rec and rec[key] is not None:
        return rec[key]
    extra = rec.get("extra")
    if isinstance(extra, Mapping) and key in extra and extra[key] is not None:
        return extra[key]
    return None


def _resolve_arm_value(
    rec: Mapping[str, Any],
    *,
    arm_key: str,
    fallback_arm_keys: Sequence[str] = (),
) -> str | None:
    for cand_key in (arm_key, *fallback_arm_keys):
        val = _lookup_record_field(rec, str(cand_key))
        if val is not None and str(val).strip() != "":
            return str(val)
    return None


def validate_paired_arm_records_preflight(
    records: Sequence[Mapping[str, Any]],
    *,
    arm_key: str = "arm_id",
    fallback_arm_keys: Sequence[str] = ("architecture",),
    init_seed_key: str = "init_seed",
    order_seed_key: str = "order_seed",
    scope_keys: Sequence[str] = ("stage", "study", "session"),
    require_unique_without_scope: bool | None = None,
    fail_on_collision: bool = False,
) -> dict[str, Any]:
    """Verify before training that paired-contrast arm rows either key on stage/study or have unique (arm, init_seed, order_seed)."""

    raw_groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    scoped_groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        arm_val = _resolve_arm_value(rec, arm_key=arm_key, fallback_arm_keys=fallback_arm_keys)
        if arm_val is None:
            raise ValueError(
                f"arm record at index {idx} missing arm identifier ({arm_key!r} or fallback {tuple(fallback_arm_keys)!r})"
            )
        raw_init = _lookup_record_field(rec, init_seed_key)
        if raw_init is None:
            raise ValueError(f"arm record at index {idx} missing required key {init_seed_key!r}")
        init_s = int(raw_init)
        raw_ord = _lookup_record_field(rec, order_seed_key)
        ord_s = int(init_s if raw_ord is None else raw_ord)

        scope_key_used: str | None = None
        scope_val = ""
        for sk in scope_keys:
            sv = _lookup_record_field(rec, str(sk))
            if sv is not None and str(sv).strip() != "":
                scope_key_used = str(sk)
                scope_val = str(sv).strip()
                break

        row_info = {
            "index": idx,
            "arm": arm_val,
            "init_seed": init_s,
            "order_seed": ord_s,
            "scope_key": scope_key_used,
            "scope": scope_val,
            "job_id": _lookup_record_field(rec, "job_id"),
        }
        raw_groups.setdefault((arm_val, init_s, ord_s), []).append(row_info)
        if scope_val:
            scoped_groups.setdefault((scope_val, arm_val, init_s, ord_s), []).append(row_info)

    collisions: list[dict[str, Any]] = []
    scoped_collisions: list[dict[str, Any]] = []
    for (arm_val, init_s, ord_s) in sorted(raw_groups):
        rows = raw_groups[(arm_val, init_s, ord_s)]
        if len(rows) <= 1:
            continue
        scopes = [str(r["scope"]) for r in rows]
        job_ids = [str(r["job_id"]) for r in rows if r["job_id"] is not None]
        disambiguated = all(bool(s) for s in scopes) and len(set(scopes)) == len(scopes)
        entry = {
            "arm": arm_val,
            "init_seed": init_s,
            "order_seed": ord_s,
            "count": len(rows),
            "scopes": scopes,
            "job_ids": job_ids,
            "disambiguated_by_scope": disambiguated,
        }
        collisions.append(entry)
        if not disambiguated:
            missing_scope_count = sum(1 for s in scopes if not s)
            dup_scopes = sorted({s for s in scopes if s and scopes.count(s) > 1})
            scoped_collisions.append(
                {
                    **entry,
                    "missing_scope_count": missing_scope_count,
                    "duplicate_scopes": dup_scopes,
                }
            )

    if not collisions:
        passed = True
        status = "UNIQUE_ARM_SEED_KEYS"
    elif require_unique_without_scope is True:
        passed = False
        status = "COLLIDING_ARM_SEED_KEYS"
    elif not scoped_collisions:
        passed = True
        status = "SCOPED_ARM_SEED_KEYS_UNIQUE"
    else:
        passed = False
        any_scope = any(bool(s) for c in scoped_collisions for s in c.get("scopes", ()))
        if require_unique_without_scope is False or any_scope:
            status = "COLLIDING_SCOPED_ARM_SEED_KEYS"
        else:
            status = "COLLIDING_ARM_SEED_KEYS"

    remediation = (
        "No paired arm-seed collisions detected."
        if not collisions
        else (
            "Key multi-stage contrasts by stage/study (e.g. build_paired_seed_observations(..., scope_key='stage', "
            "scope_value=...)) or deduplicate arm_records over (arm_id, init_seed, order_seed) with deduplicate='first'/'last'."
        )
    )
    report = {
        "schema": "anra-planthir-paired-arm-preflight-v1",
        "passed": passed,
        "status": status,
        "record_count": len(records),
        "unique_arm_seed_count": len(raw_groups),
        "unique_scoped_arm_seed_count": len(scoped_groups),
        "collision_count": len(collisions),
        "scoped_collision_count": len(scoped_collisions),
        "requires_scope_key": bool(collisions),
        "recommended_scope_keys": [str(k) for k in scope_keys],
        "collisions": collisions,
        "scoped_collisions": scoped_collisions,
        "remediation": remediation,
    }
    if fail_on_collision and not passed:
        preview = ", ".join(
            f"({c['arm']}, {c['init_seed']}, {c['order_seed']}) x{c['count']}" for c in collisions[:5]
        )
        raise ValueError(f"{status}: paired arm-seed collision(s) on {preview}; {remediation}")
    return report


def build_paired_seed_observations(
    arm_records: Sequence[Mapping[str, Any]],
    *,
    contrast_id: str = "PRIMARY",
    control_arm: str,
    treatment_arm: str,
    metric_key: str = "value",
    init_seed_key: str = "init_seed",
    order_seed_key: str = "order_seed",
    arm_key: str = "architecture",
    scope_key: str | None = None,
    scope_value: str | None = None,
    deduplicate: str = "error",
) -> dict[str, Any]:
    """Pair arm-level job rows into typed `PairedSeedObservation` objects, reporting missing arms cleanly without discarding completed rows."""

    if deduplicate not in ("error", "first", "last"):
        raise ValueError(f"deduplicate must be 'error', 'first', or 'last', got {deduplicate!r}")
    if scope_key is not None and scope_value is None:
        raise ValueError("scope_value must be provided when scope_key is set")

    filtered_records: list[Mapping[str, Any]] = []
    for rec in arm_records:
        if scope_key is not None:
            sc_val = _lookup_record_field(rec, str(scope_key))
            if sc_val is None or str(sc_val) != str(scope_value):
                continue
        filtered_records.append(rec)

    grouped: dict[tuple[int, int], dict[str, Mapping[str, Any]]] = {}
    kept_slots: dict[tuple[int, int, str], int] = {}
    surviving_records: list[dict[str, Any] | None] = []
    deduplicated_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(filtered_records):
        if arm_key not in rec or init_seed_key not in rec or metric_key not in rec:
            raise ValueError(f"arm record at index {idx} missing required key ({arm_key!r}, {init_seed_key!r}, or {metric_key!r})")
        init_s = int(rec[init_seed_key])
        ord_s = int(rec.get(order_seed_key, init_s))
        arm_val = str(rec[arm_key])
        bucket = grouped.setdefault((init_s, ord_s), {})
        slot_key = (init_s, ord_s, arm_val)
        if arm_val in bucket:
            if deduplicate == "error":
                raise ValueError(f"duplicate record for arm {arm_val!r} at seed ({init_s}, {ord_s})")
            if deduplicate == "first":
                deduplicated_records.append(
                    {
                        "arm": arm_val,
                        "init_seed": init_s,
                        "order_seed": ord_s,
                        "action": "skipped_duplicate",
                        "record": dict(rec),
                    }
                )
                continue
            # deduplicate == "last"
            prev_rec = bucket[arm_val]
            prev_idx = kept_slots[slot_key]
            deduplicated_records.append(
                {
                    "arm": arm_val,
                    "init_seed": init_s,
                    "order_seed": ord_s,
                    "action": "replaced_earlier",
                    "record": dict(prev_rec),
                }
            )
            bucket[arm_val] = rec
            surviving_records[prev_idx] = None
            kept_slots[slot_key] = len(surviving_records)
            surviving_records.append(dict(rec))
            continue

        bucket[arm_val] = rec
        kept_slots[slot_key] = len(surviving_records)
        surviving_records.append(dict(rec))

    preserved_records = [r for r in surviving_records if r is not None]

    observations: list[PairedSeedObservation] = []
    missing_pairs: list[dict[str, Any]] = []
    for (init_s, ord_s) in sorted(grouped):
        arms = grouped[(init_s, ord_s)]
        has_ctrl = control_arm in arms
        has_trt = treatment_arm in arms
        if has_ctrl and has_trt:
            c_rec = arms[control_arm]
            t_rec = arms[treatment_arm]
            c_se = c_rec.get("family_se")
            t_se = t_rec.get("family_se")
            comb_se = (math.sqrt(float(c_se) ** 2 + float(t_se) ** 2) if (c_se is not None and t_se is not None) else (float(c_se) if c_se is not None else (float(t_se) if t_se is not None else None)))
            observations.append(
                PairedSeedObservation(
                    contrast_id=str(contrast_id),
                    pair_id=f"{init_s}:{ord_s}",
                    init_seed=init_s,
                    order_seed=ord_s,
                    control_arm_id=str(c_rec.get("arm_id", control_arm)),
                    treatment_arm_id=str(t_rec.get("arm_id", treatment_arm)),
                    control_value=float(c_rec[metric_key]),
                    treatment_value=float(t_rec[metric_key]),
                    family_se=comb_se,
                )
            )
        else:
            missing = [a for a, present in ((control_arm, has_ctrl), (treatment_arm, has_trt)) if not present]
            present = sorted(arms)
            missing_pairs.append(
                {
                    "pair_id": f"{init_s}:{ord_s}",
                    "init_seed": init_s,
                    "order_seed": ord_s,
                    "missing_arms": missing,
                    "present_arms": present,
                    "explanation": (
                        f"Seed pair (init_seed={init_s}, order_seed={ord_s}) is missing arm(s) {missing}; "
                        f"present arm(s): {present}."
                    ),
                }
            )

    if len(observations) >= 2:
        inference = analyze_paired_seed_runs([o.to_dict() for o in observations])
    else:
        inference = {
            "schema": "anra-planthir-paired-seed-analysis-v1",
            "passed": False,
            "status": "INSUFFICIENT_COMPLETE_PAIRS",
            "defects": [f"fewer than 2 complete matched seed pairs ({len(observations)} found)"],
            "contrasts": {},
        }

    complete = not missing_pairs and len(observations) >= 2 and bool(inference.get("passed", False))
    return {
        "schema": "anra-planthir-paired-seed-bundle-v1",
        "status": "COMPLETE_PAIRS" if complete else "INCOMPLETE_PAIRS_REPORTED",
        "contrast_id": str(contrast_id),
        "control_arm": str(control_arm),
        "treatment_arm": str(treatment_arm),
        "scope_key": scope_key,
        "scope_value": (str(scope_value) if scope_value is not None else None),
        "deduplicate_mode": deduplicate,
        "deduplicated_records": deduplicated_records,
        "complete_pair_count": len(observations),
        "observations": [o.to_dict() for o in observations],
        "missing_pairs": missing_pairs,
        "preserved_arm_records": preserved_records,
        "inference": inference,
    }


def run_paired_comparison_preflight(
    *,
    control_arm: str = "P",
    treatment_arm: str = "R",
    seeds: Sequence[int] = (7, 19, 41),
) -> dict[str, Any]:
    """Validate the paired comparison & dropped-arm reporting pipeline on tiny synthetic fixtures before GPU spend."""

    seed_list = [int(s) for s in seeds]
    if len(seed_list) < 2:
        raise ValueError("run_paired_comparison_preflight requires at least 2 seeds")

    complete_rows: list[dict[str, Any]] = []
    for idx, s in enumerate(seed_list):
        complete_rows.append({"architecture": control_arm, "init_seed": s, "order_seed": s, "value": 0.60 + 0.02 * idx})
        complete_rows.append({"architecture": treatment_arm, "init_seed": s, "order_seed": s, "value": 0.62 + 0.03 * (idx % 2)})

    complete_fx = build_paired_seed_observations(
        complete_rows,
        contrast_id="PREFLIGHT_PRIMARY",
        control_arm=control_arm,
        treatment_arm=treatment_arm,
    )
    dropped_rows = complete_rows[:-1]  # drop final seed's treatment row while keeping control + earlier traces
    dropped_fx = build_paired_seed_observations(
        dropped_rows,
        contrast_id="PREFLIGHT_PRIMARY",
        control_arm=control_arm,
        treatment_arm=treatment_arm,
    )

    multi_stage_rows: list[dict[str, Any]] = [dict(r, stage="S2") for r in complete_rows]
    for idx, s in enumerate(seed_list):
        multi_stage_rows.append({"stage": "S3", "architecture": control_arm, "init_seed": s, "order_seed": s, "value": 0.60 + 0.02 * idx})
        multi_stage_rows.append({"stage": "S3", "architecture": f"{treatment_arm}_INTEG", "init_seed": s, "order_seed": s, "value": 0.64 + 0.02 * idx})

    unscoped_pf = validate_paired_arm_records_preflight(
        multi_stage_rows,
        arm_key="architecture",
        require_unique_without_scope=True,
    )
    scoped_pf = validate_paired_arm_records_preflight(
        multi_stage_rows,
        arm_key="architecture",
        require_unique_without_scope=False,
    )
    scoped_fx = build_paired_seed_observations(
        multi_stage_rows,
        contrast_id="PREFLIGHT_MULTI_STAGE_SCOPED",
        control_arm=control_arm,
        treatment_arm=treatment_arm,
        scope_key="stage",
        scope_value="S2",
    )
    dedup_fx = build_paired_seed_observations(
        multi_stage_rows,
        contrast_id="PREFLIGHT_MULTI_STAGE_DEDUP",
        control_arm=control_arm,
        treatment_arm=treatment_arm,
        deduplicate="first",
    )

    last_s = seed_list[-1]
    complete_ok = (
        complete_fx["status"] == "COMPLETE_PAIRS"
        and complete_fx["complete_pair_count"] == len(seed_list)
        and complete_fx["missing_pairs"] == []
        and bool(complete_fx["inference"].get("passed", False))
    )
    dropped_ok = (
        dropped_fx["status"] == "INCOMPLETE_PAIRS_REPORTED"
        and dropped_fx["complete_pair_count"] == len(seed_list) - 1
        and len(dropped_fx["missing_pairs"]) == 1
        and dropped_fx["missing_pairs"][0]["missing_arms"] == [treatment_arm]
        and str(last_s) in dropped_fx["missing_pairs"][0]["explanation"]
        and len(dropped_fx["preserved_arm_records"]) == len(dropped_rows)
        and (len(seed_list) - 1 < 2 or bool(dropped_fx["inference"].get("passed", False)))
    )
    multi_stage_ok = (
        unscoped_pf["passed"] is False
        and unscoped_pf["status"] == "COLLIDING_ARM_SEED_KEYS"
        and unscoped_pf["collision_count"] == len(seed_list)
        and scoped_pf["passed"] is True
        and scoped_pf["status"] == "SCOPED_ARM_SEED_KEYS_UNIQUE"
        and scoped_fx["status"] == "COMPLETE_PAIRS"
        and scoped_fx["complete_pair_count"] == len(seed_list)
        and dedup_fx["status"] == "COMPLETE_PAIRS"
        and dedup_fx["complete_pair_count"] == len(seed_list)
        and len(dedup_fx["deduplicated_records"]) == len(seed_list)
    )
    passed = bool(complete_ok and dropped_ok and multi_stage_ok)
    return {
        "schema": "anra-planthir-paired-preflight-v1",
        "passed": passed,
        "status": "PREFLIGHT_PASSED" if passed else "PREFLIGHT_FAILED",
        "complete_fixture": complete_fx,
        "dropped_arm_fixture": dropped_fx,
        "multi_stage_collision_fixture": {
            "unscoped_preflight": unscoped_pf,
            "scoped_preflight": scoped_pf,
            "scoped_bundle": scoped_fx,
            "dedup_bundle": dedup_fx,
            "passed": multi_stage_ok,
        },
    }


def exact_mcnemar_test(
    baseline_correct: Sequence[bool],
    treatment_correct: Sequence[bool],
) -> dict[str, Any]:
    """Compute an exact two-sided McNemar binomial test on paired binary episode outcomes."""

    b_seq = [bool(x) for x in baseline_correct]
    t_seq = [bool(x) for x in treatment_correct]
    if not b_seq or len(b_seq) != len(t_seq):
        raise ValueError("baseline_correct and treatment_correct must be non-empty and equal length")

    both_correct = 0
    both_wrong = 0
    b_only = 0
    t_only = 0
    for b_ok, t_ok in zip(b_seq, t_seq):
        if b_ok and t_ok:
            both_correct += 1
        elif b_ok and not t_ok:
            b_only += 1
        elif not b_ok and t_ok:
            t_only += 1
        else:
            both_wrong += 1

    n = len(b_seq)
    discordant = b_only + t_only
    if discordant == 0:
        p_value = 1.0
        method = "exact_zero_discordant"
    else:
        k = min(b_only, t_only)
        if 2 * k == discordant:
            p_value = 1.0
            method = "exact_symmetry"
        elif k == 0:
            p_value = min(1.0, math.ldexp(2.0, -discordant))
            method = "exact_ldexp"
        elif discordant <= 512:
            num = sum(math.comb(discordant, i) for i in range(k + 1))
            tail = math.ldexp(float(num), -discordant)
            p_value = min(1.0, float(2.0 * tail))
            method = "exact_integer"
        else:
            # Log-space downward recurrence from mode-facing tail boundary k -> 0.
            # Avoids float(1 << discordant) OverflowError for discordant >= 1024
            # and handles arbitrary sample sizes without integer blow-up.
            log_p_k = (
                math.lgamma(discordant + 1)
                - math.lgamma(k + 1)
                - math.lgamma(discordant - k + 1)
                - discordant * math.log(2.0)
            )
            ratio = 1.0
            total_ratio = 1.0
            for i in range(k, 0, -1):
                ratio *= i / (discordant - i + 1)
                total_ratio += ratio
                if ratio < 1e-16 * total_ratio:
                    break
            log_tail = log_p_k + math.log(total_ratio)
            if log_tail < -745.0:
                p_value = 0.0
            else:
                p_value = min(1.0, float(2.0 * math.exp(log_tail)))
            method = "exact_log_binomial"

    return {
        "schema": "anra-planthir-mcnemar-v1",
        "n": n,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "b_baseline_only": b_only,
        "c_treatment_only": t_only,
        "discordant": discordant,
        "accuracy_delta": float(t_only - b_only) / float(n),
        "p_value": p_value,
        "significant_at_005": p_value < 0.05,
        "computation_method": method,
    }


def holm_bonferroni_adjust(
    p_values: Mapping[str, float] | Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Apply step-down Holm-Bonferroni multiple-comparison adjustment to named or indexed p-values."""

    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError("alpha must satisfy 0 < alpha < 1")

    if isinstance(p_values, Mapping):
        items = [(str(k), float(v)) for k, v in p_values.items()]
    else:
        items = [(str(idx), float(v)) for idx, v in enumerate(p_values)]
    if not items:
        raise ValueError("p_values must be non-empty")
    for k, v in items:
        if not math.isfinite(v) or not (0.0 <= v <= 1.0):
            raise ValueError(f"invalid p-value for {k!r}: {v!r}")

    m = len(items)
    ordered = sorted(items, key=lambda kv: (kv[1], kv[0]))
    adjusted_map: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, raw_p) in enumerate(ordered):
        scaled = min(1.0, (m - rank) * raw_p)
        running_max = max(running_max, scaled)
        adjusted_map[key] = running_max

    rejected_map = {k: adjusted_map[k] < alpha_f for k, _ in items}
    return {
        "schema": "anra-planthir-holm-bonferroni-v1",
        "alpha": alpha_f,
        "m": m,
        "adjusted_p_values": adjusted_map,
        "adjusted_list": [adjusted_map[k] for k, _ in items],
        "rejected": rejected_map,
        "rejected_keys": [k for k, _ in items if rejected_map[k]],
    }


def audit_matched_exposure(
    arm_receipts: Sequence[Mapping[str, Any]],
    *,
    arm_key: str = "arm_id",
    fallback_arm_keys: Sequence[str] = ("architecture",),
    require_equal_updates: bool = True,
    require_equal_successful_updates: bool = True,
    require_equal_effective_batch: bool = True,
    require_equal_target_tokens: bool = False,
    max_relative_token_diff: float = 0.02,
    max_overflow_skip_rate: float = 0.05,
) -> dict[str, Any]:
    """Audit equal-experience training exposure across arms/scales (catches S20 vs S50 budget or FP16 skip skew)."""

    rows = [dict(r) for r in arm_receipts]
    if not rows:
        return {
            "schema": "anra-planthir-matched-exposure-audit-v1",
            "passed": False,
            "status": "EMPTY_ARM_RECEIPTS",
            "arm_summaries": {},
            "mismatches": [{"code": "EMPTY_ARM_RECEIPTS", "detail": "No arm receipts supplied."}],
        }

    def _arm_name(row: Mapping[str, Any]) -> str:
        val = row.get(arm_key)
        if val not in (None, ""):
            return str(val)
        for fk in fallback_arm_keys:
            fv = row.get(fk)
            if fv not in (None, ""):
                return str(fv)
        return str(row.get("job_id", "unknown"))

    arm_summaries: dict[str, dict[str, Any]] = {}
    mismatches: list[dict[str, Any]] = []

    for r in rows:
        arm = _arm_name(r)
        attempted = int(r.get("attempted_updates", r.get("completed_updates", r.get("updates", 0))))
        successful = int(r.get("successful_updates", r.get("completed_updates", attempted)))
        skipped = int(r.get("skipped_overflow_updates", max(0, attempted - successful)))
        eff_batch = int(r.get("effective_batch_size", r.get("batch_size", 0)))
        tgt_tok = int(r.get("cumulative_target_tokens", r.get("target_tokens", 0)))
        skip_rate = float(skipped) / float(max(1, attempted)) if attempted > 0 else 0.0

        ent = arm_summaries.setdefault(
            arm,
            {
                "count": 0,
                "attempted_updates": [],
                "successful_updates": [],
                "effective_batch_sizes": [],
                "target_tokens": [],
                "max_overflow_skip_rate": 0.0,
            },
        )
        ent["count"] += 1
        ent["attempted_updates"].append(attempted)
        ent["successful_updates"].append(successful)
        ent["effective_batch_sizes"].append(eff_batch)
        ent["target_tokens"].append(tgt_tok)
        ent["max_overflow_skip_rate"] = max(ent["max_overflow_skip_rate"], skip_rate)

        if skip_rate > float(max_overflow_skip_rate):
            mismatches.append(
                {
                    "code": "EXCESSIVE_OVERFLOW_SKIP_RATE",
                    "arm": arm,
                    "skip_rate": round(skip_rate, 6),
                    "limit": float(max_overflow_skip_rate),
                }
            )

    if len(arm_summaries) >= 2:
        ref_att = [sum(v["attempted_updates"]) / len(v["attempted_updates"]) for v in arm_summaries.values()]
        ref_suc = [sum(v["successful_updates"]) / len(v["successful_updates"]) for v in arm_summaries.values()]
        ref_bs = [sum(v["effective_batch_sizes"]) / len(v["effective_batch_sizes"]) for v in arm_summaries.values()]
        ref_tok = [sum(v["target_tokens"]) / len(v["target_tokens"]) for v in arm_summaries.values()]

        if require_equal_updates and len(set(round(x, 6) for x in ref_att)) > 1:
            mismatches.append(
                {
                    "code": "UNEQUAL_ATTEMPTED_UPDATES",
                    "by_arm": {a: v["attempted_updates"] for a, v in arm_summaries.items()},
                }
            )
        if require_equal_successful_updates and len(set(round(x, 6) for x in ref_suc)) > 1:
            mismatches.append(
                {
                    "code": "UNEQUAL_SUCCESSFUL_UPDATES",
                    "by_arm": {a: v["successful_updates"] for a, v in arm_summaries.items()},
                }
            )
        if require_equal_effective_batch and len(set(round(x, 6) for x in ref_bs)) > 1:
            mismatches.append(
                {
                    "code": "UNEQUAL_EFFECTIVE_BATCH_SIZE",
                    "by_arm": {a: v["effective_batch_sizes"] for a, v in arm_summaries.items()},
                }
            )
        if require_equal_target_tokens and any(t > 0 for t in ref_tok):
            hi = max(ref_tok)
            lo = min(ref_tok)
            rel = (hi - lo) / float(max(1.0, hi))
            if rel > float(max_relative_token_diff):
                mismatches.append(
                    {
                        "code": "UNEQUAL_TARGET_TOKEN_EXPOSURE",
                        "relative_diff": round(rel, 6),
                        "limit": float(max_relative_token_diff),
                        "by_arm": {a: v["target_tokens"] for a, v in arm_summaries.items()},
                    }
                )

    passed = len(mismatches) == 0
    return {
        "schema": "anra-planthir-matched-exposure-audit-v1",
        "passed": passed,
        "status": "MATCHED_EXPOSURE_PASS" if passed else "MATCHED_EXPOSURE_FAILED",
        "arm_summaries": arm_summaries,
        "mismatches": mismatches,
    }


__all__ = [
    "ALLOWED_FACTOR_TYPES",
    "CohortClusterSpec",
    "PairedSeedObservation",
    "SeedPairSpec",
    "TypedContrastSpec",
    "TypedFactorSpec",
    "analyze_paired_seed_runs",
    "audit_matched_exposure",
    "audit_typed_experimental_design",
    "bootstrap_paired_families",
    "build_paired_seed_observations",
    "canonical_ast_hash",
    "canonical_graph_isomorphism_hash",
    "canonical_horn_clause_hash",
    "canonical_structural_hash",
    "compare_paired_episode_records",
    "exact_mcnemar_test",
    "holm_bonferroni_adjust",
    "run_paired_comparison_preflight",
    "validate_cohort_and_split_transitivity",
    "validate_paired_arm_records_preflight",
    "verify_production_split_disjointness",
    "verify_split_disjointness",
]
