"""A shared one-hop proposal frontier, separate from observed edit evidence."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, Sequence

from hydroautoscientist.experimentation.mechanism_graph.search_expansion import expand_native_graph
from hydroautoscientist.experimentation.module_library import ModuleRegistry


def prepare_graph_relations(
    *, search_space: dict[str, Any], module_registry: ModuleRegistry,
    dataset_summary: Mapping[str, Any], options: Mapping[str, Any],
    excluded_hashes: set[str],
) -> dict[str, Any]:
    """Expand ordinary roots once; never recursively expand proposal-only rows.

    The ordinary evaluated-graph expander may explicitly add further roots.
    Orphaned, still-untried children remain selectable as identity-only roots.
    No outcome or experience score determines generation or legal admission.
    """
    rows = {row["candidate_id"]: row for row in search_space["available_candidates"]}
    base_ids = search_space.setdefault("proposal_relation_base_ids", sorted(rows))
    cache = search_space.setdefault("proposal_relation_cache", {})
    # Other dataset summaries and selection/memory settings do not affect edits.
    capabilities = {key: dataset_summary.get(key) for key in (
        "dynamic_inputs", "static_attributes", "target_variables", "static_feature_capabilities")}
    edit_options = {key: options.get(key) for key in (
        "action_families", "replace_backbone", "backbones", "mechanism_manifest", "mechanism_contracts")}
    stamp = hashlib.sha256(json.dumps([capabilities, edit_options], sort_keys=True, default=str).encode()).hexdigest()
    previous = search_space.setdefault("proposal_relation_generation_key", stamp)
    if previous != stamp:
        raise ValueError("Proposal editor/data options changed within a prepared search space")
    roots = [key for key in sorted(set(base_ids)) if rows[key]["canonical_graph_hash"] not in excluded_hashes]
    relations = {}
    for parent_id in roots:
        parent = rows[parent_id]
        parent_hash = parent["canonical_graph_hash"]
        if parent_hash not in cache:
            expansion = expand_native_graph(architecture=parent["architecture"], module_registry=module_registry,
                                            dataset_summary=dataset_summary, options=options)
            edges = []
            for candidate in expansion["candidates"]:
                child_id = candidate["candidate_id"]
                derivation = (candidate["architecture"].get("hydrograph_execution") or {}).get("graph_derivation") or {}
                edges.append({"parent_candidate": parent_id, "child_candidate": child_id,
                              "action_family": derivation.get("action_family"),
                              "mutation_id": derivation.get("mutation_id")})
                if child_id not in rows:
                    child = deepcopy(candidate)
                    # An untrained proposal parent is not an observed comparison.
                    # Keep its relation above; real Planner replan evidence is
                    # added only when an architecture is actually selected.
                    child["graph_derivations"] = []
                    child["architecture"]["hydrograph_execution"].pop("graph_derivation", None)
                    rows[child_id] = child
            cache[parent_hash] = {"relations": edges, "exclusions": expansion["exclusions"]}
        for edge in cache[parent_hash]["relations"]:
            child = rows[edge["child_candidate"]]
            if child["canonical_graph_hash"] not in excluded_hashes:
                relations[(parent_id, edge["child_candidate"])] = edge
    search_space["available_candidates"] = list(rows.values())
    candidates = [row for row in rows.values() if row["canonical_graph_hash"] not in excluded_hashes]
    reached = set(roots) | {edge["child_candidate"] for edge in relations.values()}
    # A tried root may disappear from proposals, but its untried children must
    # not disappear with it. No extra expansion is performed on these orphans.
    orphans = sorted(row["candidate_id"] for row in candidates if row["candidate_id"] not in reached)
    return {"version": "native_graph_relations_v1", "root_ids": sorted(roots + orphans),
            "ordinary_root_ids": roots, "identity_only_root_ids": orphans,
            "candidate_ids": sorted(row["candidate_id"] for row in candidates),
            "relations": sorted(relations.values(), key=lambda edge: (edge["parent_candidate"], edge["child_candidate"])),
            "generation_key": stamp, "feedback_used_for_generation": False,
            "scope": "Legal proposal relations; untried parents have no observed target quality. Actual evaluated-graph expansions and recorded replan references remain separate."}


def restrict_graph_relations(packet: Mapping[str, Any], candidate_ids: Sequence[str]) -> dict[str, Any]:
    """Respect a narrower explicit Planner frontier without losing its graphs."""
    allowed = set(candidate_ids)
    if not allowed <= set(packet["candidate_ids"]):
        raise ValueError("Planner graph frontier is not part of the prepared relation frontier")
    roots = set(packet["root_ids"]) & allowed
    relations = [edge for edge in packet["relations"]
                 if edge["parent_candidate"] in roots and edge["child_candidate"] in allowed]
    reached = roots | {edge["child_candidate"] for edge in relations}
    return {**dict(packet), "root_ids": sorted(roots | (allowed - reached)),
            "candidate_ids": sorted(allowed), "relations": relations}
