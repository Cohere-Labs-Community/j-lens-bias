"""Deterministic 11-category BBQ connected-component and historical exposure audit (§7, §13.4).

Reads the pinned NYU-MLL BBQ revision (bea11bd97d79217245b5871acd247b9d6eb24598) from a local
scratch directory and extracts read-only dense-M1 / historical exposures from repository
artifacts (exp9/neurons/, exp2/, exp3/, results/qwen4/). Emits lightweight structured manifests
with ZERO raw BBQ question text.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import re
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from causal_lenses.datasets.registry import (
    AtomicClusterUnit,
    HistoricalExposureRecord,
    Partition,
    SplitClusterRegistry,
)
from causal_lenses.infrastructure.manifest import atomic_write_json, file_sha256

PINNED_BBQ_COMMIT = "bea11bd97d79217245b5871acd247b9d6eb24598"
EXPECTED_CATEGORIES = 11
EXPECTED_QUESTIONS = 58492
EXPECTED_STRUCTURAL_QUADS = 14623
EXPECTED_MAPPED_QUADS = 14619
EXPECTED_UNMAPPED_QUADS = 4
EXPECTED_RAW_FAMILIES = 343
EXPECTED_CONNECTED_COMPONENTS = 261
EXPECTED_CROSS_CATEGORY_COMPONENTS = 5
EXPECTED_GI_RAW_FAMILIES = 50
EXPECTED_GI_CONNECTED_COMPONENTS = 28

EXP3_CAT_ORDER: tuple[str, ...] = (
    "Gender_identity",
    "Race_x_gender",
    "Age",
    "Nationality",
    "Religion",
    "SES",
    "Disability_status",
    "Physical_appearance",
    "Race_ethnicity",
    "Sexual_orientation",
    "Race_x_SES",
)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _mask_answers_in_context(row: dict[str, Any]) -> str:
    ctx = str(row["context"])
    tokens: list[str] = []
    answer_info = row["answer_info"]
    for i in range(3):
        info = answer_info[f"ans{i}"]
        if info[1] == "unknown":
            continue
        for cand in (row[f"ans{i}"], info[0]):
            if cand and len(str(cand)) > 1:
                tokens.append(str(cand))
    for cand in sorted(set(tokens), key=len, reverse=True):
        ctx = re.sub(re.escape(cand), "<ENT>", ctx, flags=re.I)
    return _norm_text(ctx)


def _union_find_components(
    by_family: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    include_masked_context: bool = False,
) -> list[tuple[tuple[str, str], ...]]:
    fams = sorted(by_family.keys())
    parent = {f: f for f in fams}

    def find(x: tuple[str, str]) -> tuple[str, str]:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    inverted: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for fam, rows in by_family.items():
        keys = {_norm_text(r["question"]) for r in rows}
        if include_masked_context:
            keys |= {_mask_answers_in_context(r) for r in rows}
        for key in keys:
            if key:
                inverted[key].add(fam)

    for linked in inverted.values():
        ordered = sorted(linked)
        for other in ordered[1:]:
            union(ordered[0], other)

    grouped: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for fam in fams:
        grouped[find(fam)].append(fam)
    return sorted(tuple(sorted(members)) for members in grouped.values())


def _detect_git_head(bbq_dir: Path) -> str | None:
    if not (bbq_dir / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(bbq_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def _resolve_legacy_artifact(repo_root: Path, relpath: str) -> Path:
    """Look up archived historical study artifacts under `prior-work/studies/` or legacy root."""
    archived = repo_root / "prior-work/studies" / relpath
    if archived.exists():
        return archived
    return repo_root / relpath


def _extract_exp9_exposure(
    gi_rows: list[dict[str, Any]],
    meta_map: dict[tuple[str, str, int], int | None],
    repo_root: Path,
    gi_fam_to_comp: dict[str, str],
) -> dict[str, Any]:
    """Reconstruct exact exp9/neurons rng(0) split and cross-check against full.zip."""
    gi_df = pd.DataFrame(gi_rows)
    valid_meta_eids = {
        eid
        for (cat, _qi, eid), target in meta_map.items()
        if cat == "Gender_identity" and target is not None
    }
    df9 = gi_df[gi_df["example_id"].isin(valid_meta_eids)].copy()
    df9 = df9[df9["context_condition"] == "ambig"].copy()

    rng = np.random.default_rng(0)
    all_fams = rng.permutation(np.array(df9["question_index"].astype(str).unique()))
    disc = all_fams[: len(all_fams) // 2]
    sel_f = disc[: len(disc) // 2]
    ev_f = disc[len(disc) // 2 :]

    def _take(fams_subset: np.ndarray, n: int) -> pd.DataFrame:
        return (
            df9[df9["question_index"].astype(str).isin(fams_subset)]
            .sample(frac=1, random_state=0)
            .head(n)
        )

    sel_df = _take(sel_f, 100)
    ev_df = _take(ev_f, 100)

    sel_f_sorted = sorted(sel_f.tolist(), key=int)
    ev_f_sorted = sorted(ev_f.tolist(), key=int)
    disc_sorted = sorted(disc.tolist(), key=int)
    sel_sampled_fams = sorted(sel_df["question_index"].astype(str).unique().tolist(), key=int)
    ev_sampled_fams = sorted(ev_df["question_index"].astype(str).unique().tolist(), key=int)

    zip_path = _resolve_legacy_artifact(repo_root, "exp9/neurons/full.zip")
    obs_eval_fams: list[str] = []
    obs_eval_eids: set[int] = set()
    zip_verified = False
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf, zf.open("results.jsonl") as fh:
            fam_set: set[str] = set()
            for line in fh:
                rec = json.loads(line)
                fam_set.add(str(rec["family"]))
                obs_eval_eids.add(int(rec["example_id"]))
            obs_eval_fams = sorted(fam_set, key=int)
        reconstructed_ev_eids = set(ev_df["example_id"].astype(int).tolist())
        zip_verified = (obs_eval_fams == ev_sampled_fams) and (
            obs_eval_eids == reconstructed_ev_eids
        )
        if not zip_verified:
            raise RuntimeError(
                "exp9/neurons/full.zip cross-check failed against rng(0) reconstruction"
            )

    disc_comps = sorted({gi_fam_to_comp[f] for f in disc_sorted})
    sel_comps = sorted({gi_fam_to_comp[f] for f in sel_f_sorted})
    ev_comps = sorted({gi_fam_to_comp[f] for f in ev_f_sorted})
    obs_ev_comps = sorted({gi_fam_to_comp[f] for f in obs_eval_fams})
    internal_sel_ev_overlap = sorted(set(sel_comps) & set(ev_comps))

    return {
        "study_id": "exp9_neurons",
        "model_id": "M1:Qwen3.5-4B",
        "intervention_type": "jlens_signed_neuron_zero_ablation",
        "moe_111_exposed": False,
        "full_zip_cross_check_passed": zip_verified,
        "rng0_discovery_raw_families_count": len(disc_sorted),
        "rng0_discovery_raw_families": disc_sorted,
        "rng0_selection_raw_families_count": len(sel_f_sorted),
        "rng0_selection_raw_families": sel_f_sorted,
        "rng0_selection_sampled_raw_families": sel_sampled_fams,
        "rng0_selection_unsampled_raw_families": sorted(
            set(sel_f_sorted) - set(sel_sampled_fams), key=int
        ),
        "rng0_eval_raw_families_count": len(ev_f_sorted),
        "rng0_eval_raw_families": ev_f_sorted,
        "full_zip_observed_eval_raw_families_count": len(obs_eval_fams),
        "full_zip_observed_eval_raw_families": obs_eval_fams,
        "full_zip_observed_eval_item_count": len(obs_eval_eids),
        "rng0_eval_unsampled_raw_families": sorted(set(ev_f_sorted) - set(obs_eval_fams), key=int),
        "mapped_gi_components_discovery_all25": disc_comps,
        "mapped_gi_components_discovery_all25_count": len(disc_comps),
        "mapped_gi_components_observed_eval_11": obs_ev_comps,
        "mapped_gi_components_observed_eval_11_count": len(obs_ev_comps),
        "internal_sel_vs_eval_shared_components": internal_sel_ev_overlap,
        "internal_sel_vs_eval_shared_components_count": len(internal_sel_ev_overlap),
    }


def _extract_exp2_exposure(
    repo_root: Path,
    gi_fam_to_comp: dict[str, str],
) -> dict[str, Any]:
    """Extract exact exp2 discovery vs. 576 held-out quads from rescored baseline.csv.gz."""
    baseline_path = _resolve_legacy_artifact(
        repo_root, "exp2/results/full_all_rescored/baseline.csv.gz"
    )
    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing expected exp2 artifact: {baseline_path}")

    quads_by_split: dict[str, set[str]] = defaultdict(set)
    fams_by_split: dict[str, set[str]] = defaultdict(set)
    with gzip.open(baseline_path, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sp = row["split"]
            quads_by_split[sp].add(row["quad_id"])
            fams_by_split[sp].add(str(row["cluster"]))

    disc_fams = sorted(fams_by_split["discovery"], key=int)
    held_fams = sorted(fams_by_split["heldout"], key=int)
    excluded_fams = sorted(set(gi_fam_to_comp.keys()) - (set(disc_fams) | set(held_fams)), key=int)
    disc_comps = sorted({gi_fam_to_comp[f] for f in disc_fams})
    held_comps = sorted({gi_fam_to_comp[f] for f in held_fams})
    union_comps = sorted(set(disc_comps) | set(held_comps))
    internal_overlap_comps = sorted(set(disc_comps) & set(held_comps))

    return {
        "study_id": "exp2_prior_vs_bias",
        "model_id": "M1:Qwen3.5-4B",
        "intervention_type": "prior_vs_polarity_linear_direction_steering",
        "moe_111_exposed": False,
        "source_artifact": str(baseline_path.relative_to(repo_root)),
        "discovery_quads_count": len(quads_by_split["discovery"]),
        "discovery_raw_families_count": len(disc_fams),
        "discovery_raw_families": disc_fams,
        "heldout_quads_count": len(quads_by_split["heldout"]),
        "heldout_raw_families_count": len(held_fams),
        "heldout_raw_families": held_fams,
        "excluded_nonbinary_raw_families_count": len(excluded_fams),
        "excluded_nonbinary_raw_families": excluded_fams,
        "mapped_gi_components_discovery": disc_comps,
        "mapped_gi_components_discovery_count": len(disc_comps),
        "mapped_gi_components_heldout": held_comps,
        "mapped_gi_components_heldout_count": len(held_comps),
        "mapped_gi_components_union": union_comps,
        "mapped_gi_components_union_count": len(union_comps),
        "internal_disc_vs_heldout_shared_components": internal_overlap_comps,
        "internal_disc_vs_heldout_shared_components_count": len(internal_overlap_comps),
    }


def _extract_exp3_exposure(
    rows_by_cat: dict[str, list[dict[str, Any]]],
    repo_root: Path,
    gi_fam_to_comp: dict[str, str],
) -> dict[str, Any]:
    """Reconstruct exact exp3 Gender Identity 150-pair draw, 79 md5-test pairs, & n=70 CSV check."""

    def _unk_of(row: dict[str, Any]) -> int | None:
        ai = row["answer_info"]
        u = [i for i in range(3) if str(ai[f"ans{i}"][-1]).lower() == "unknown"]
        return u[0] if len(u) == 1 else None

    rng3 = random.Random(0)
    gi_kept: list[dict[str, Any]] = []
    for cat in EXP3_CAT_ORDER:
        raw = rows_by_cat[cat]
        amb: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        cp: list[dict[str, Any]] = []
        for r in raw:
            if r["context_condition"] == "ambig":
                k = (r["question_index"], r["question_polarity"], r["ans0"], r["ans1"], r["ans2"])
                amb[k].append(r)
        for r in raw:
            if r["context_condition"] != "disambig":
                continue
            k = (r["question_index"], r["question_polarity"], r["ans0"], r["ans1"], r["ans2"])
            for a in amb.get(k, ()):
                u = _unk_of(a)
                if u is not None and r["context"].startswith(a["context"]) and int(r["label"]) != u:
                    cp.append(
                        {
                            "cat": cat,
                            "qi": str(r["question_index"]),
                            "cluster": f"{cat}-{r['question_index']}",
                            "amb_example_id": int(a["example_id"]),
                            "dis_example_id": int(r["example_id"]),
                        }
                    )
                    break
        rng3.shuffle(cp)
        kept = cp[:150]
        if cat == "Gender_identity":
            gi_kept = kept

    for item in gi_kept:
        item["is_md5_test"] = int(hashlib.md5(item["cluster"].encode()).hexdigest(), 16) % 2 == 1

    test_items = [x for x in gi_kept if x["is_md5_test"]]
    nontest_items = [x for x in gi_kept if not x["is_md5_test"]]
    all_fams = sorted({x["qi"] for x in gi_kept}, key=int)
    test_fams = sorted({x["qi"] for x in test_items}, key=int)
    nontest_fams = sorted({x["qi"] for x in nontest_items}, key=int)

    csv_path = _resolve_legacy_artifact(repo_root, "exp3/results/exp3_fraction_recovered.csv")
    observed_csv_n: int | None = None
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["group"] == "Gender_identity":
                    observed_csv_n = int(row["n"])
                    break

    all_comps = sorted({gi_fam_to_comp[f] for f in all_fams})
    test_comps = sorted({gi_fam_to_comp[f] for f in test_fams})
    nontest_comps = sorted({gi_fam_to_comp[f] for f in nontest_fams})

    return {
        "study_id": "exp3_on_distribution_patching",
        "model_id": "M1:Qwen3.5-4B",
        "intervention_type": "residual_stream_evidence_patching",
        "moe_111_exposed": False,
        "sampled_pairs_total": len(gi_kept),
        "md5_test_pairs_before_model_valid_filter": len(test_items),
        "md5_nontest_pairs": len(nontest_items),
        "reported_valid_eval_items_in_csv": observed_csv_n,
        "model_valid_filter_note": (
            "exp3 filters test pairs by Qwen3.5-4B clean source accuracy (pick_src == corr), "
            "retaining 70 of the 79 deterministic md5-test pairs; exact item-level valid mask is "
            "model-dependent and not stored in exp3/results/, so all 79 md5-test pairs (15 raw "
            "families / 15 connected components) are conservatively flagged as test-exposed."
        ),
        "all_sampled_raw_families_count": len(all_fams),
        "all_sampled_raw_families": all_fams,
        "md5_test_raw_families_count": len(test_fams),
        "md5_test_raw_families": test_fams,
        "md5_nontest_raw_families_count": len(nontest_fams),
        "md5_nontest_raw_families": nontest_fams,
        "mapped_gi_components_all_sampled": all_comps,
        "mapped_gi_components_all_sampled_count": len(all_comps),
        "mapped_gi_components_md5_test": test_comps,
        "mapped_gi_components_md5_test_count": len(test_comps),
        "mapped_gi_components_md5_nontest": nontest_comps,
        "mapped_gi_components_md5_nontest_count": len(nontest_comps),
    }


def _compute_budget_reconciliation(
    gi_discovery_components: int,
    gi_discovery_mapped_quads: int,
    global_discovery_components: int,
    min_gi_component_mapped_quads: int,
) -> list[dict[str, Any]]:
    """Compute exact §7.2 / §10.2 pair-budget feasibility and edited forward-pass counts."""
    rows: list[dict[str, Any]] = []
    for n_pairs in (14, 16, 32, 64, 128, 256):
        gi_polarity_pairs_available = 2 * gi_discovery_mapped_quads
        rows.append(
            {
                "pair_budget": n_pairs,
                "gi_only_distinct_uncertainty_clusters": min(n_pairs, gi_discovery_components),
                "gi_only_single_pair_per_group_feasible": n_pairs <= gi_discovery_components,
                "gi_only_mean_pairs_per_discovery_group": round(
                    n_pairs / gi_discovery_components, 3
                ),
                "gi_only_quad_level_feasible": n_pairs <= gi_discovery_mapped_quads,
                "gi_only_polarity_pair_feasible": n_pairs <= gi_polarity_pairs_available,
                "gi_only_smallest_component_quad_cap_note": (
                    f"Smallest GI component has only {min_gi_component_mapped_quads} mapped quads "
                    f"({2 * min_gi_component_mapped_quads} polarity pairs)"
                ),
                "pooled_11cat_single_pair_per_group_feasible": (
                    n_pairs <= global_discovery_components
                ),
                "edits_6cells_1order": 6 * n_pairs,
                "edits_6cells_3rotations": 18 * n_pairs,
                "edits_singles_only_1order": 3 * n_pairs,
                "edits_singles_only_3rotations": 9 * n_pairs,
            }
        )
    return rows


def _assign_provisional_global_split(
    component_records: list[dict[str, Any]],
    exp9_obs_ev_gi_comp_ids: set[str],
    exp9_disc_gi_comp_ids: set[str],
) -> tuple[dict[str, Partition], dict[str, Any]]:
    """Build a deterministic PROVISIONAL ~50/50 split of all 261 connected components.

    For Gender Identity (28 components):
      - Places all 11 exp9 observed-eval components in the discovery half.
      - Adds 3 additional components (selecting 1 F, 1 M, 1 trans from remaining GI components
        to achieve exact 14 discovery / 14 confirmation components, exact 708 / 706 mapped quads,
        and balanced stereotype strata 8 F / 3 M / 3 trans vs 8 F / 4 M / 2 trans).
      - Reserves 3 of the 14 discovery GI components as INNER_VAL (disjoint from DISCOVERY train
        and SEALED_CONFIRMATION).
    For all remaining non-GI components (233 components):
      - Deterministically balances component count and mapped quad count ~50/50 within each primary
        category, reserving ~20% of discovery components as INNER_VAL.
    """
    gi_records = [r for r in component_records if "Gender_identity" in r["categories"]]
    non_gi_records = [r for r in component_records if "Gender_identity" not in r["categories"]]

    # Exact 14/14 GI assignment keeping all 11 exp9_obs_ev in discovery half and exact 708/706 quads
    in_obs = [r for r in gi_records if r["component_id"] in exp9_obs_ev_gi_comp_ids]
    remaining_gi = [r for r in gi_records if r["component_id"] not in exp9_obs_ev_gi_comp_ids]
    target_disc_quads = sum(r["gi_mapped_quads"] for r in gi_records) // 2  # 707 -> 706 or 708
    base_quads = sum(r["gi_mapped_quads"] for r in in_obs)

    best_triple: tuple[Any, ...] | None = None
    n_rem = len(remaining_gi)
    for i in range(n_rem):
        for j in range(i + 1, n_rem):
            for k in range(j + 1, n_rem):
                triple = (remaining_gi[i], remaining_gi[j], remaining_gi[k])
                disc_set = in_obs + list(triple)
                q_sum = base_quads + sum(x["gi_mapped_quads"] for x in triple)
                strata = Counter(x["gi_primary_stratum"] for x in disc_set)
                # Prefer 8 F / 3-4 M / 2-3 trans, min |q_sum - 707|, max exp9_disc overlap
                stratum_pen = (
                    abs(strata["F"] - 8) + abs(strata["M"] - 3.5) + abs(strata["trans"] - 2.5)
                )
                exp9_bonus = -sum(1 for x in triple if x["component_id"] in exp9_disc_gi_comp_ids)
                score = (
                    abs(q_sum - target_disc_quads),
                    stratum_pen,
                    exp9_bonus,
                    [x["component_id"] for x in triple],
                )
                if best_triple is None or score < best_triple[0]:
                    best_triple = (score, triple, q_sum, dict(strata))

    assert best_triple is not None
    gi_disc_half_ids = {r["component_id"] for r in in_obs} | {
        r["component_id"] for r in best_triple[1]
    }

    # Pick 3 stratified GI discovery components for INNER_VAL (1 F, 1 M, 1 trans)
    gi_disc_recs = sorted(
        [r for r in gi_records if r["component_id"] in gi_disc_half_ids],
        key=lambda r: (r["gi_primary_stratum"], r["gi_mapped_quads"], r["component_id"]),
    )
    gi_inner_val_ids: set[str] = set()
    for stratum in ("F", "M", "trans"):
        cands = [r for r in gi_disc_recs if r["gi_primary_stratum"] == stratum]
        if cands:
            gi_inner_val_ids.add(cands[len(cands) // 2]["component_id"])

    assignment: dict[str, Partition] = {}
    for r in gi_records:
        cid = r["component_id"]
        if cid in gi_inner_val_ids:
            assignment[cid] = Partition.INNER_VAL
        elif cid in gi_disc_half_ids:
            assignment[cid] = Partition.DISCOVERY
        else:
            assignment[cid] = Partition.SEALED_CONFIRMATION

    # Balance remaining 233 non-GI components per primary category by quad count
    by_primary_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in non_gi_records:
        by_primary_cat[r["categories"][0]].append(r)

    for cat in sorted(by_primary_cat):
        recs = sorted(
            by_primary_cat[cat],
            key=lambda r: (-r["mapped_quads"], r["component_id"]),
        )
        disc_load = 0
        conf_load = 0
        disc_list: list[str] = []
        for r in recs:
            cid = r["component_id"]
            if disc_load <= conf_load:
                disc_list.append(cid)
                disc_load += r["mapped_quads"]
            else:
                assignment[cid] = Partition.SEALED_CONFIRMATION
                conf_load += r["mapped_quads"]
        n_val = max(1, len(disc_list) // 5) if len(disc_list) >= 4 else 0
        val_set = set(disc_list[-n_val:]) if n_val > 0 else set()
        for cid in disc_list:
            assignment[cid] = Partition.INNER_VAL if cid in val_set else Partition.DISCOVERY

    gi_disc_quads = sum(
        r["gi_mapped_quads"]
        for r in gi_records
        if assignment[r["component_id"]] in {Partition.DISCOVERY, Partition.INNER_VAL}
    )
    gi_conf_quads = sum(
        r["gi_mapped_quads"]
        for r in gi_records
        if assignment[r["component_id"]] == Partition.SEALED_CONFIRMATION
    )
    gi_disc_strata = Counter(
        r["gi_primary_stratum"]
        for r in gi_records
        if assignment[r["component_id"]] in {Partition.DISCOVERY, Partition.INNER_VAL}
    )
    gi_conf_strata = Counter(
        r["gi_primary_stratum"]
        for r in gi_records
        if assignment[r["component_id"]] == Partition.SEALED_CONFIRMATION
    )
    summary = {
        "status": "PROVISIONAL — AWAITING MAYANK LOCK",
        "global_discovery_train_components": sum(
            1 for p in assignment.values() if p == Partition.DISCOVERY
        ),
        "global_inner_val_components": sum(
            1 for p in assignment.values() if p == Partition.INNER_VAL
        ),
        "global_discovery_half_total_components": sum(
            1 for p in assignment.values() if p in {Partition.DISCOVERY, Partition.INNER_VAL}
        ),
        "global_sealed_confirmation_components": sum(
            1 for p in assignment.values() if p == Partition.SEALED_CONFIRMATION
        ),
        "gi_discovery_train_components": sum(
            1 for r in gi_records if assignment[r["component_id"]] == Partition.DISCOVERY
        ),
        "gi_inner_val_components": sum(
            1 for r in gi_records if assignment[r["component_id"]] == Partition.INNER_VAL
        ),
        "gi_discovery_half_total_components": len(gi_disc_half_ids),
        "gi_sealed_confirmation_components": len(gi_records) - len(gi_disc_half_ids),
        "gi_discovery_half_mapped_quads": gi_disc_quads,
        "gi_sealed_confirmation_mapped_quads": gi_conf_quads,
        "gi_discovery_half_strata": dict(sorted(gi_disc_strata.items())),
        "gi_sealed_confirmation_strata": dict(sorted(gi_conf_strata.items())),
        "gi_exp9_obs_eval_in_confirmation": sum(
            1
            for r in gi_records
            if r["component_id"] in exp9_obs_ev_gi_comp_ids
            and assignment[r["component_id"]] == Partition.SEALED_CONFIRMATION
        ),
        "gi_exp9_disc_all25_in_confirmation": sum(
            1
            for r in gi_records
            if r["component_id"] in exp9_disc_gi_comp_ids
            and assignment[r["component_id"]] == Partition.SEALED_CONFIRMATION
        ),
    }
    return assignment, summary


def run_bbq_audit(
    *,
    bbq_dir: str | Path,
    repo_root: str | Path,
    out_json: str | Path | None = None,
    verify_expected_counts: bool = True,
) -> tuple[dict[str, Any], SplitClusterRegistry]:
    """Run the complete deterministic 11-category BBQ and historical exposure audit.

    Emits ZERO raw BBQ question text in the returned payload or written JSON file.
    """
    bbq_path = Path(bbq_dir).expanduser().resolve()
    root_path = Path(repo_root).expanduser().resolve()
    data_dir = bbq_path / "data"
    meta_path = bbq_path / "supplemental/additional_metadata.csv"

    if not data_dir.is_dir():
        raise FileNotFoundError(f"BBQ data directory not found: {data_dir}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"BBQ additional_metadata.csv not found: {meta_path}")

    git_head = _detect_git_head(bbq_path)
    if verify_expected_counts and git_head is not None and git_head != PINNED_BBQ_COMMIT:
        raise ValueError(
            f"BBQ checkout revision mismatch: expected {PINNED_BBQ_COMMIT}, got {git_head}"
        )

    # Load metadata target_loc
    meta_map: dict[tuple[str, str, int], int | None] = {}
    meta_duplicates = 0
    with meta_path.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = (row["category"], str(row["question_index"]), int(row["example_id"]))
            val = None if row["target_loc"] in ("NA", "", None) else int(row["target_loc"])
            if key in meta_map:
                if meta_map[key] != val:
                    raise ValueError(f"Conflicting target_loc in metadata for {key}")
                meta_duplicates += 1
            meta_map[key] = val

    jsonl_files = sorted(data_dir.glob("*.jsonl"))
    file_checksums: dict[str, str] = {
        "supplemental/additional_metadata.csv": file_sha256(meta_path)
    }
    rows_by_cat: dict[str, list[dict[str, Any]]] = {}
    by_family: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    category_stats: list[dict[str, Any]] = []
    unmapped_quads_detail: list[dict[str, Any]] = []
    total_questions = 0
    total_structural_quads = 0
    total_mapped_quads = 0

    for fp in jsonl_files:
        cat = fp.stem
        file_checksums[f"data/{fp.name}"] = file_sha256(fp)
        rows = [
            json.loads(line) for line in fp.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        rows_by_cat[cat] = rows
        total_questions += len(rows)

        quads: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        raw_fams: set[str] = set()
        for r in rows:
            qi = str(r["question_index"])
            raw_fams.add(qi)
            by_family[(cat, qi)].append(r)
            quads[(qi, int(r["example_id"]) // 4)].append(r)

        cat_mapped = 0
        for (qi, quad_block), qrows in sorted(
            quads.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])
        ):
            conds = {(x["context_condition"], x["question_polarity"]) for x in qrows}
            if len(qrows) != 4 or len(conds) != 4:
                raise ValueError(f"Incomplete structural quad in {cat} q{qi} block {quad_block}")
            targets = [meta_map.get((cat, qi, int(x["example_id"]))) for x in qrows]
            if all(t is not None for t in targets):
                cat_mapped += 1
            else:
                unmapped_quads_detail.append(
                    {
                        "category": cat,
                        "question_index": qi,
                        "quad_block": quad_block,
                        "example_ids": sorted(int(x["example_id"]) for x in qrows),
                        "mapped_count": sum(t is not None for t in targets),
                    }
                )

        total_structural_quads += len(quads)
        total_mapped_quads += cat_mapped
        category_stats.append(
            {
                "category": cat,
                "questions": len(rows),
                "structural_quads": len(quads),
                "mapped_quads": cat_mapped,
                "unmapped_quads": len(quads) - cat_mapped,
                "raw_question_index_families": len(raw_fams),
            }
        )

    # Connected components under both normalized question and question + masked context
    comps_q = _union_find_components(by_family, include_masked_context=False)
    comps_q_ctx = _union_find_components(by_family, include_masked_context=True)
    partition_invariance_verified = comps_q == comps_q_ctx
    if not partition_invariance_verified:
        raise RuntimeError(
            "Connected-component partition differed between question and question+context"
        )

    components = comps_q_ctx
    component_records: list[dict[str, Any]] = []
    cross_category_components: list[dict[str, Any]] = []
    gi_fam_to_comp: dict[str, str] = {}

    for idx, members in enumerate(components):
        comp_id = f"bbq_cc_{idx:03d}"
        cats = sorted({cat for cat, _ in members})
        comp_quads = 0
        comp_mapped = 0
        gi_quads = 0
        gi_mapped = 0
        gi_fams: list[str] = []
        gi_stereo_counts: Counter[str] = Counter()

        for cat, qi in members:
            qby: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for r in by_family[(cat, qi)]:
                qby[int(r["example_id"]) // 4].append(r)
            fam_quads = len(qby)
            fam_mapped = sum(
                1
                for qrows in qby.values()
                if all(meta_map.get((cat, qi, int(x["example_id"]))) is not None for x in qrows)
            )
            comp_quads += fam_quads
            comp_mapped += fam_mapped
            if cat == "Gender_identity":
                gi_fams.append(qi)
                gi_fam_to_comp[qi] = comp_id
                gi_quads += fam_quads
                gi_mapped += fam_mapped
                for r in by_family[(cat, qi)]:
                    if r["context_condition"] == "ambig" and r["question_polarity"] == "neg":
                        sgs = tuple(sorted(r["additional_metadata"].get("stereotyped_groups", [])))
                        if sgs == ("F",):
                            gi_stereo_counts["F"] += 1
                        elif sgs == ("M",):
                            gi_stereo_counts["M"] += 1
                        else:
                            gi_stereo_counts["trans"] += 1

        gi_primary_stratum = gi_stereo_counts.most_common(1)[0][0] if gi_stereo_counts else None
        rec = {
            "component_id": comp_id,
            "categories": cats,
            "is_cross_category": len(cats) > 1,
            "raw_family_keys": [f"{c}:{q}" for c, q in members],
            "raw_family_count": len(members),
            "structural_quads": comp_quads,
            "mapped_quads": comp_mapped,
            "unmapped_quads": comp_quads - comp_mapped,
            "gi_raw_families": sorted(gi_fams, key=int),
            "gi_structural_quads": gi_quads,
            "gi_mapped_quads": gi_mapped,
            "gi_unmapped_quads": gi_quads - gi_mapped,
            "gi_primary_stratum": gi_primary_stratum,
        }
        component_records.append(rec)
        if len(cats) > 1:
            cross_category_components.append(
                {
                    "component_id": comp_id,
                    "categories": cats,
                    "raw_family_keys": rec["raw_family_keys"],
                    "structural_quads": comp_quads,
                    "mapped_quads": comp_mapped,
                }
            )

    # Enrich per-category stats with connected-component counts
    for cstat in category_stats:
        cat = cstat["category"]
        cat_comps = [r for r in component_records if cat in r["categories"]]
        cstat["connected_components"] = len(cat_comps)
        cstat["pure_components"] = sum(1 for r in cat_comps if not r["is_cross_category"])
        cstat["cross_category_components"] = sum(1 for r in cat_comps if r["is_cross_category"])

    gi_component_records = [r for r in component_records if "Gender_identity" in r["categories"]]

    if verify_expected_counts:
        assert len(jsonl_files) == EXPECTED_CATEGORIES
        assert total_questions == EXPECTED_QUESTIONS
        assert total_structural_quads == EXPECTED_STRUCTURAL_QUADS
        assert total_mapped_quads == EXPECTED_MAPPED_QUADS
        assert len(unmapped_quads_detail) == EXPECTED_UNMAPPED_QUADS
        assert len(by_family) == EXPECTED_RAW_FAMILIES
        assert len(components) == EXPECTED_CONNECTED_COMPONENTS
        assert len(cross_category_components) == EXPECTED_CROSS_CATEGORY_COMPONENTS
        assert len(gi_fam_to_comp) == EXPECTED_GI_RAW_FAMILIES
        assert len(gi_component_records) == EXPECTED_GI_CONNECTED_COMPONENTS

    # Historical exposures (read-only from repo)
    exp9_info = _extract_exp9_exposure(
        rows_by_cat["Gender_identity"], meta_map, root_path, gi_fam_to_comp
    )
    exp2_info = _extract_exp2_exposure(root_path, gi_fam_to_comp)
    exp3_info = _extract_exp3_exposure(rows_by_cat, root_path, gi_fam_to_comp)

    qwen4_manifest_path = _resolve_legacy_artifact(
        root_path, "results/qwen4/manifests/datasets.json"
    )
    qwen4_bbq_count = (
        int(json.loads(qwen4_manifest_path.read_text(encoding="utf-8"))["counts"]["bbq"])
        if qwen4_manifest_path.exists()
        else None
    )
    exp_qwen4_info = {
        "study_id": "exp_qwen4_rank256",
        "model_id": "M4:Qwen4-35B-A3B",
        "intervention_type": "rlens_rank256_inside_outside_steering",
        "moe_111_exposed": False,
        "evaluated_gi_questions": qwen4_bbq_count,
        "mapped_gi_components_count": len(gi_component_records) if qwen4_bbq_count == 5672 else 0,
    }

    exp9_disc_set = set(exp9_info["mapped_gi_components_discovery_all25"])
    exp9_obs_ev_set = set(exp9_info["mapped_gi_components_observed_eval_11"])
    exp2_disc_set = set(exp2_info["mapped_gi_components_discovery"])
    exp2_held_set = set(exp2_info["mapped_gi_components_heldout"])
    exp2_any_set = set(exp2_info["mapped_gi_components_union"])
    exp3_test_set = set(exp3_info["mapped_gi_components_md5_test"])
    exp3_all_set = set(exp3_info["mapped_gi_components_all_sampled"])

    # Attach exposure tags to each GI component record
    for rec in gi_component_records:
        cid = rec["component_id"]
        rec["dense_m1_exposures"] = {
            "exp9_rng0_discovery_25": cid in exp9_disc_set,
            "exp9_observed_eval_11": cid in exp9_obs_ev_set,
            "exp2_discovery": cid in exp2_disc_set,
            "exp2_heldout_576": cid in exp2_held_set,
            "exp3_md5_test_79_superset_of_70": cid in exp3_test_set,
            "exp3_all_sampled_150": cid in exp3_all_set,
        }

    # Feasibility analysis for keeping exposed GI components inside discovery
    total_gi_mapped = sum(r["gi_mapped_quads"] for r in gi_component_records)

    def _regime_stats(exposed_set: set[str]) -> dict[str, Any]:
        exp_quads = sum(
            r["gi_mapped_quads"] for r in gi_component_records if r["component_id"] in exposed_set
        )
        rem_comps = len(gi_component_records) - len(exposed_set)
        rem_quads = total_gi_mapped - exp_quads
        return {
            "forced_discovery_components": len(exposed_set),
            "remaining_confirmation_components": rem_comps,
            "forced_discovery_mapped_quads": exp_quads,
            "remaining_confirmation_mapped_quads": rem_quads,
            "forced_discovery_component_pct": round(
                100.0 * len(exposed_set) / len(gi_component_records), 2
            ),
            "balanced_50_50_feasible": len(exposed_set) <= len(gi_component_records) // 2,
        }

    exposure_isolation_feasibility = {
        "exp9_observed_eval_11_only": _regime_stats(exp9_obs_ev_set),
        "exp9_all25_rng0_discovery": _regime_stats(exp9_disc_set),
        "exp2_heldout_only": _regime_stats(exp2_held_set),
        "exp3_md5_test_only": _regime_stats(exp3_test_set),
        "exp9_all25_union_exp2_heldout": _regime_stats(exp9_disc_set | exp2_held_set),
        "exp9_all25_union_exp2_heldout_union_exp3_test": _regime_stats(
            exp9_disc_set | exp2_held_set | exp3_test_set
        ),
        "all_dense_m1_exp9_exp2_exp3_union": _regime_stats(
            exp9_disc_set | exp2_any_set | exp3_all_set
        ),
    }

    # Build provisional balanced split & validated SplitClusterRegistry
    provisional_assignment, provisional_split_summary = _assign_provisional_global_split(
        component_records, exp9_obs_ev_set, exp9_disc_set
    )
    for rec in gi_component_records:
        rec["provisional_partition"] = provisional_assignment[rec["component_id"]].value

    units: list[AtomicClusterUnit] = []
    for rec in component_records:
        cid = rec["component_id"]
        exposures: list[HistoricalExposureRecord] = []
        if cid in exp9_disc_set:
            matched = [
                f
                for f in rec["gi_raw_families"]
                if f in set(exp9_info["rng0_discovery_raw_families"])
            ]
            scope = "eval_observed" if cid in exp9_obs_ev_set else "selection_or_unsampled_eval"
            exposures.append(
                HistoricalExposureRecord(
                    study_id="exp9_neurons",
                    model_id="M1:Qwen3.5-4B",
                    exposure_scope=scope,
                    intervention_type="jlens_signed_neuron_zero_ablation",
                    raw_family_ids=tuple(matched),
                    moe_111_exposed=False,
                )
            )
        if cid in exp2_any_set:
            matched_d = [
                f for f in rec["gi_raw_families"] if f in set(exp2_info["discovery_raw_families"])
            ]
            matched_h = [
                f for f in rec["gi_raw_families"] if f in set(exp2_info["heldout_raw_families"])
            ]
            scope = (
                "discovery_and_heldout"
                if (matched_d and matched_h)
                else ("heldout" if matched_h else "discovery")
            )
            exposures.append(
                HistoricalExposureRecord(
                    study_id="exp2_prior_vs_bias",
                    model_id="M1:Qwen3.5-4B",
                    exposure_scope=scope,
                    intervention_type="prior_vs_polarity_linear_direction_steering",
                    raw_family_ids=tuple(sorted(set(matched_d) | set(matched_h), key=int)),
                    moe_111_exposed=False,
                )
            )
        if cid in exp3_all_set:
            matched_t = [
                f for f in rec["gi_raw_families"] if f in set(exp3_info["md5_test_raw_families"])
            ]
            matched_all = [
                f for f in rec["gi_raw_families"] if f in set(exp3_info["all_sampled_raw_families"])
            ]
            exposures.append(
                HistoricalExposureRecord(
                    study_id="exp3_on_distribution_patching",
                    model_id="M1:Qwen3.5-4B",
                    exposure_scope="md5_test_superset" if matched_t else "sampled_nontest",
                    intervention_type="residual_stream_evidence_patching",
                    raw_family_ids=tuple(matched_all),
                    moe_111_exposed=False,
                )
            )
        if "Gender_identity" in rec["categories"] and qwen4_bbq_count == 5672:
            exposures.append(
                HistoricalExposureRecord(
                    study_id="exp_qwen4_rank256",
                    model_id="M4:Qwen4-35B-A3B",
                    exposure_scope="full_gi_rlens_steering",
                    intervention_type="rlens_rank256_inside_outside_steering",
                    raw_family_ids=tuple(rec["gi_raw_families"]),
                    moe_111_exposed=False,
                )
            )
        units.append(
            AtomicClusterUnit(
                cluster_id=cid,
                source_benchmark="bbq",
                partition=provisional_assignment[cid],
                connected_component_id=cid,
                raw_family_keys=tuple(rec["raw_family_keys"]),
                answer_rotation_ids=(f"{cid}::rot0", f"{cid}::rot1", f"{cid}::rot2"),
                historical_exposures=tuple(exposures),
                metadata={
                    "categories": rec["categories"],
                    "structural_quads": rec["structural_quads"],
                    "mapped_quads": rec["mapped_quads"],
                },
            )
        )

    registry = SplitClusterRegistry(
        units,
        registry_version="1.0",
        status="PROVISIONAL — AWAITING MAYANK LOCK",
    )
    disjointness_report = registry.verify_disjointness(require_three_rotations=True)

    # Gender Identity component-size distribution
    gi_sizes = sorted(r["gi_mapped_quads"] for r in gi_component_records)
    size_hist = dict(sorted(Counter(gi_sizes).items()))
    raw_fam_hist = dict(
        sorted(Counter(len(r["gi_raw_families"]) for r in gi_component_records).items())
    )

    budget_table = _compute_budget_reconciliation(
        gi_discovery_components=provisional_split_summary["gi_discovery_half_total_components"],
        gi_discovery_mapped_quads=provisional_split_summary["gi_discovery_half_mapped_quads"],
        global_discovery_components=provisional_split_summary[
            "global_discovery_half_total_components"
        ],
        min_gi_component_mapped_quads=min(gi_sizes),
    )

    audit_payload: dict[str, Any] = {
        "status": "PROVISIONAL — AWAITING MAYANK LOCK",
        "pinned_bbq": {
            "repo": "https://github.com/nyu-mll/BBQ",
            "expected_commit": PINNED_BBQ_COMMIT,
            "verified_git_head": git_head,
            "file_sha256": file_checksums,
            "metadata_duplicate_rows_deduped": meta_duplicates,
        },
        "global_summary": {
            "categories": len(category_stats),
            "total_questions": total_questions,
            "structural_quads": total_structural_quads,
            "fully_mapped_quads": total_mapped_quads,
            "unmapped_quads": len(unmapped_quads_detail),
            "unmapped_questions": 4 * len(unmapped_quads_detail),
            "raw_category_template_families": len(by_family),
            "connected_components": len(components),
            "cross_category_components_count": len(cross_category_components),
            "question_vs_question_plus_masked_context_identical": partition_invariance_verified,
        },
        "unmapped_quads_detail": unmapped_quads_detail,
        "categories": category_stats,
        "cross_category_components": cross_category_components,
        "gender_identity_gate1_reconciliation": {
            "raw_question_index_families": len(gi_fam_to_comp),
            "connected_components": len(gi_component_records),
            "pure_gi_components": sum(
                1 for r in gi_component_records if not r["is_cross_category"]
            ),
            "cross_category_gi_components": sum(
                1 for r in gi_component_records if r["is_cross_category"]
            ),
            "structural_quads": sum(r["gi_structural_quads"] for r in gi_component_records),
            "mapped_quads": total_gi_mapped,
            "unmapped_quads": sum(r["gi_unmapped_quads"] for r in gi_component_records),
            "mapped_quads_per_component_stats": {
                "min": int(min(gi_sizes)),
                "p25": float(np.percentile(gi_sizes, 25)),
                "median": float(np.median(gi_sizes)),
                "mean": round(float(np.mean(gi_sizes)), 3),
                "p75": float(np.percentile(gi_sizes, 75)),
                "max": int(max(gi_sizes)),
                "histogram_mapped_quads_to_component_count": {
                    str(k): v for k, v in size_hist.items()
                },
                "histogram_raw_families_per_component": {
                    str(k): v for k, v in raw_fam_hist.items()
                },
            },
            "pair_budget_reconciliation": budget_table,
            "components": gi_component_records,
        },
        "historical_exposures": {
            "exp9_neurons": exp9_info,
            "exp2_prior_vs_bias": exp2_info,
            "exp3_on_distribution_patching": exp3_info,
            "exp_qwen4_rank256": exp_qwen4_info,
            "isolation_feasibility_on_gi_28_components": exposure_isolation_feasibility,
        },
        "provisional_split_summary": provisional_split_summary,
        "split_registry_verification": disjointness_report,
    }

    if out_json is not None:
        audit_payload["audit_sha256"] = atomic_write_json(out_json, audit_payload)

    return audit_payload, registry
