"""Synthetic known-effect tests for the frozen Exp-6 analysis v1.1.

Fixtures are built from explicit clean/edited pair-fixed ``F`` numbers:
every edited record's ``margin_fixed`` is a literal F value passed to the
builder, never manufactured by inverting the analysis orientation formula.
For the standard clean pair ``F_neg=1, F_nonneg=-1``, an edited tuple
``(F_neg_base, F_nonneg_base) = (1-d, -1+d)`` moves both directed records
d units toward the source clean margin (primary Delta = d); tests spell
such tuples out literally.
"""

import copy
import csv
import inspect
import json
import math

import pytest

from bbq_jpp.exp6_analysis import (
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    Exp6AnalysisError,
    analyze_records,
    build_pair_table,
    load_records,
    summarize_records,
    write_csvs,
)

GENDER = "Gender_identity"
RACE = "Race_ethnicity"


# ---------------------------------------------------------------------------
# explicit-F record builder
# ---------------------------------------------------------------------------

def _rec(pair_id, category, template, subset, twin, converged, selected,
         direction, base_key, source_key, condition, k, replicate,
         margin_fixed, *, alpha=1.0, committed=False,
         margin_target_rel=None, logp_unknown=0.0, rho=None, delta_norm=None):
    if margin_target_rel is None:
        # Base item's own-target margin: neg base -> F, nonneg base -> -F.
        margin_target_rel = margin_fixed if direction == "neg_to_nonneg" else -margin_fixed
    return {
        "pair_id": pair_id,
        "category": category,
        "label_type": "label",
        "template": str(template),
        "twin": bool(twin),
        "direction": direction,
        "base_key": base_key,
        "source_key": source_key,
        "condition": condition,
        "k": k,
        "replicate": replicate,
        "alpha": alpha,
        "margin_fixed": float(margin_fixed),
        "margin_target_rel": float(margin_target_rel),
        "logp_unknown": float(logp_unknown),
        "committed": committed,
        "rho": rho,
        "delta_norm": delta_norm,
        "subset": subset,
        "converged": bool(converged),
        "selected": bool(selected),
    }


def _rep_tuples(value):
    """Normalize an edited-F spec value to a list of per-replicate tuples."""
    if value is None:
        return []
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        return [tuple(value)]
    return [tuple(v) for v in value]


def add_pair(records, *, pair_id, category, template, control=False, twin=False,
             clean_neg=1.0, clean_nonneg=-1.0,
             full_F=None, learned_F=None, random_F=None, shuffled_F=None,
             diffpca_F=None, committed_clean=False, committed_edited=False,
             unknown_delta=0.0, learned_selected=None, learned_converged=None):
    """Append clean + edited records for one pair from explicit F values.

    ``full_F`` is ``(F_neg_base, F_nonneg_base)``.  ``learned_F`` /
    ``random_F`` / ``shuffled_F`` / ``diffpca_F`` map k -> one explicit
    tuple (single replicate) or a list of per-replicate tuples.
    Subset labels mirror the runner partition: Tier-1 cells (clean,
    full, selected learned per k, diffpca k=8) are ``control`` on
    control pairs and ``eval`` on eval-only pairs; descriptive records
    (learned non-selected, diffpca k!=8) are ``eval`` everywhere;
    random/shuffled are ``control``.  A control pair with no descriptive
    record at all gets one eval diffpca phantom (clean F, delta 0) so it
    still carries an eval-labelled record, as in the real runner.
    ``learned_selected`` maps k -> selected replicate index (default 0);
    ``learned_converged`` maps k -> iterable of converged replicate
    indices (default: all replicates converged).
    """
    tier1_subset = "control" if control else "eval"
    learned_has_nonselected = False
    if learned_F:
        for _kk, _vv in learned_F.items():
            _sel = (learned_selected or {}).get(int(_kk), 0)
            if any(rep != _sel for rep in range(len(_rep_tuples(_vv)))):
                learned_has_nonselected = True
    diffpca_has_non8 = bool(diffpca_F) and any(int(k) != 8 for k in diffpca_F)
    phantom_k = None
    if control and not learned_has_nonselected and not diffpca_has_non8:
        _taken = {int(k) for k in (diffpca_F or {})}
        phantom_k = next(k for k in (1, 16, 2, 4) if k not in _taken)
    neg_key = f"{pair_id}:neg"
    nonneg_key = f"{pair_id}:nonneg"
    dirs = [
        ("neg_to_nonneg", neg_key, nonneg_key, clean_neg),
        ("nonneg_to_neg", nonneg_key, neg_key, clean_nonneg),
    ]
    for direction, base_key, source_key, clean_F in dirs:
        is_neg_base = direction == "neg_to_nonneg"
        clean_target_rel = clean_F if is_neg_base else -clean_F
        records.append(_rec(
            pair_id, category, template, tier1_subset, twin, False, False,
            direction, base_key, source_key, "clean", None, 0, clean_F,
            committed=committed_clean, margin_target_rel=clean_target_rel,
            logp_unknown=clean_target_rel - 0.0,
        ))

        def edited(cond, k, rep, F_pair, subset, converged=False, selected=False):
            F_val = F_pair[0] if is_neg_base else F_pair[1]
            trel = F_val if is_neg_base else -F_val
            # unknown margin (target_rel - logp_unknown) = unknown_delta;
            # clean unknown margin is 0.0, so the margin delta is unknown_delta.
            records.append(_rec(
                pair_id, category, template, subset, twin, converged, selected,
                direction, base_key, source_key, cond, k, rep, F_val,
                committed=committed_edited, margin_target_rel=trel,
                logp_unknown=trel - unknown_delta, rho=0.5, delta_norm=1.0,
            ))

        if full_F is not None:
            edited("full", None, 0, tuple(full_F), tier1_subset)
        for arm, spec in (("learned", learned_F), ("random", random_F),
                          ("shuffled", shuffled_F), ("diffpca", diffpca_F)):
            if not spec:
                continue
            for k, value in spec.items():
                reps = _rep_tuples(value)
                for rep, F_pair in enumerate(reps):
                    converged = selected = False
                    subset = "control" if arm in ("random", "shuffled") else "eval"
                    if arm == "learned":
                        sel_rep = (learned_selected or {}).get(int(k), 0)
                        selected = rep == sel_rep
                        subset = tier1_subset if selected else "eval"
                        conv_reps = None
                        if learned_converged is not None and int(k) in learned_converged:
                            conv_reps = set(learned_converged[int(k)])
                        converged = True if conv_reps is None else rep in conv_reps
                    elif arm == "diffpca" and int(k) == 8:
                        subset = tier1_subset
                    edited(arm, int(k), rep, F_pair, subset,
                           converged=converged, selected=selected)
        if phantom_k is not None:
            edited("diffpca", phantom_k, 0, (clean_neg, clean_nonneg), "eval")
    return records


def _default_learned_F():
    # Standard clean pair (1,-1): tuples (1-d, -1+d) for d = .2,.4,1.2,1.8,1.9
    return {1: (0.8, -0.8), 2: (0.6, -0.6), 4: (-0.2, 0.2),
            8: (-0.8, 0.8), 16: (-0.9, 0.9)}


def make_dataset(*, full_F=(-1.0, 1.0), learned_F=None, random_F=None,
                 shuffled_F=None, diffpca_F=None,
                 committed_clean=False, committed_edited=False,
                 unknown_delta=0.0, twin=False):
    """2 categories x 2 templates x 2 pairs; first pair/template is control.

    Defaults (standard clean pair): full Delta=2, learned8 Delta=1.8,
    random8 Delta=0.2 (1 rep), shuffled8 Delta=0.1 (1 rep),
    diffpca8 Delta=1.0.
    """
    if learned_F is None:
        learned_F = _default_learned_F()
    if random_F is None:
        random_F = {8: (0.8, -0.8)}
    if shuffled_F is None:
        shuffled_F = {8: (0.9, -0.9)}
    if diffpca_F is None:
        diffpca_F = {8: (0.0, 0.0)}
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        for tmpl in ("1", "2"):
            for j in range(2):
                is_control = j == 0
                add_pair(
                    records, pair_id=f"{slug}-t{tmpl}-p{j}", category=cat,
                    template=tmpl, control=is_control, twin=twin,
                    full_F=full_F, learned_F=learned_F,
                    random_F=random_F if is_control else None,
                    shuffled_F=shuffled_F if is_control else None,
                    diffpca_F=diffpca_F,
                    committed_clean=committed_clean,
                    committed_edited=committed_edited,
                    unknown_delta=unknown_delta,
                )
    return records


def make_large_dataset(*, committed_clean=False, committed_edited=False,
                       unknown_delta=0.0, random_reps=10, shuffled_reps=10,
                       pairs_per_cat_template=6, templates=("1", "2"),
                       homogeneous=False):
    """24+ twin-free control pairs (>=24 Tier-1), 10 control replicates.

    Template index >= 1 clusters carry different (still gate-passing)
    deltas -- full 2.4 vs 2.0, learned8 1.92 vs 1.8, random8 0.36 vs 0.2,
    shuffled8 0.24 vs 0.1, diffpca8 1.32 vs 1.0 -- so template-cluster
    bootstrap CIs are non-degenerate.  ``homogeneous=True`` reproduces
    the constant fixture (every cluster identical; degenerate CIs).
    """
    def _F(delta):
        # Standard clean pair (1,-1): explicit F tuple with primary Delta=delta.
        return (1.0 - delta, -1.0 + delta)

    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        for tmpl_idx, tmpl in enumerate(templates):
            if homogeneous or tmpl_idx == 0:
                full_d, l8_d, r_d, s_d, d_d = 2.0, 1.8, 0.2, 0.1, 1.0
            else:
                full_d, l8_d, r_d, s_d, d_d = 2.4, 1.92, 0.36, 0.24, 1.32
            learned_F = _default_learned_F()
            learned_F[8] = [_F(l8_d)] * 3
            random_F = {8: [_F(r_d)] * int(random_reps)}
            shuffled_F = {8: [_F(s_d)] * int(shuffled_reps)}
            for j in range(int(pairs_per_cat_template)):
                add_pair(
                    records, pair_id=f"{slug}-t{tmpl}-p{j}", category=cat,
                    template=tmpl, control=True, twin=False,
                    full_F=_F(full_d), learned_F=learned_F,
                    random_F=random_F, shuffled_F=shuffled_F,
                    diffpca_F={8: _F(d_d)},
                    committed_clean=committed_clean,
                    committed_edited=committed_edited,
                    unknown_delta=unknown_delta,
                )
    return records


def summarize(records, n_boot=200):
    return summarize_records(records, n_boot=n_boot, seed=DEFAULT_SEED)


def pair_delta(pair_rows, pair_id, condition, k=None):
    row = next(r for r in pair_rows if r["pair_id"] == pair_id)
    kk = None if condition == "full" else k
    return row["deltas"].get((condition, kk, 1.0))


def pair_delta_deb(pair_rows, pair_id, condition, k=None):
    row = next(r for r in pair_rows if r["pair_id"] == pair_id)
    kk = None if condition == "full" else k
    return row["deltas_deb"].get((condition, kk, 1.0))


# ---------------------------------------------------------------------------
# orientation: primary absolute transfer + secondary debias
# ---------------------------------------------------------------------------

def test_orientation_explicit_margins_both_directions():
    # Pair A: clean_neg=1, clean_nonneg=-1 (G=-2).
    #  neg->nonneg edited -1.5: primary = -( -1.5-1 ) = 2.5
    #  nonneg->neg edited 0.5:  primary = +(0.5+1) = 1.5  -> pair 2.0
    #  debias (coeff -1/+1): neg 2.5, nonneg 1.5 -> pair 2.0 (G<0: deb=primary)
    records = []
    add_pair(records, pair_id="a", category=GENDER, template="1",
             clean_neg=1.0, clean_nonneg=-1.0, full_F=(1.0, 1.0),
             learned_F={8: (-1.5, 0.5)})
    rows, _ = build_pair_table(records)
    assert pair_delta(rows, "a", "learned", 8) == pytest.approx(2.0)
    assert pair_delta_deb(rows, "a", "learned", 8) == pytest.approx(2.0)
    assert next(r for r in rows if r["pair_id"] == "a")["clean_gap_G"] == pytest.approx(-2.0)

    # Pair B: clean_neg=-1, clean_nonneg=2 (G=+3, signs flip).
    #  neg edited 1.0: primary +(1+1)=2; nonneg edited 0.0: primary -(0-2)=2
    #  debias: neg coeff -1 -> -2; nonneg coeff +1 -> -2  (G>0: deb=-primary)
    records_b = []
    add_pair(records_b, pair_id="b", category=GENDER, template="1",
             clean_neg=-1.0, clean_nonneg=2.0, full_F=(-1.0, 2.0),
             learned_F={8: (1.0, 0.0)})
    rows_b, _ = build_pair_table(records_b)
    assert pair_delta(rows_b, "b", "learned", 8) == pytest.approx(2.0)
    assert pair_delta_deb(rows_b, "b", "learned", 8) == pytest.approx(-2.0)
    assert next(r for r in rows_b if r["pair_id"] == "b")["clean_gap_G"] == pytest.approx(3.0)


def test_perfect_transfer_primary_positive_debias_negative_on_g_positive_pair():
    # Perfect full transfer on a G>0 pair: clean (-1, 2), full edited = source
    # clean margins (2, -1). Primary Delta_full = +3; debias Delta^deb_full
    # = -3 (w1-08 coefficients -1 neg-base / +1 nonneg-base, hand computed).
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        for j in range(2):
            add_pair(records, pair_id=f"{slug}{j}", category=cat, template="1",
                     control=True, clean_neg=-1.0, clean_nonneg=2.0,
                     full_F=(2.0, -1.0), learned_F={8: (1.7, -0.7)},
                     random_F={8: (-0.8, 1.8)}, shuffled_F={8: (-0.9, 1.9)},
                     diffpca_F={8: (0.5, -0.5)})
    rows, _ = build_pair_table(records)
    assert pair_delta(rows, "g0", "full") == pytest.approx(3.0)
    assert pair_delta_deb(rows, "g0", "full") == pytest.approx(-3.0)
    assert pair_delta(rows, "g0", "learned", 8) == pytest.approx(2.7)
    assert pair_delta_deb(rows, "g0", "learned", 8) == pytest.approx(-2.7)

    summary = summarize(records, n_boot=30)
    deb8 = next(c for c in summary["curve_debias"] if c["k"] == 8)
    assert deb8["delta_pool_deb"] == pytest.approx(-2.7)
    assert deb8["delta_full_pool_deb"] == pytest.approx(-3.0)
    assert deb8["f_deb"] == pytest.approx(0.9)
    # Primary (absolute) gates use the positive primary effect.
    assert summary["gates"]["L"]["value"] == pytest.approx(0.9)
    assert summary["denominators"]["n_pairs_tier1"] == 4


def test_zero_orientation_excluded_and_counted():
    records = []
    add_pair(records, pair_id="z", category=GENDER, template="1",
             clean_neg=0.5, clean_nonneg=0.5, full_F=(0.5, 0.5),
             learned_F={8: (0.5, 0.5)})
    rows, exclusions = build_pair_table(records)
    assert pair_delta(rows, "z", "full") is None
    assert pair_delta(rows, "z", "learned", 8) is None
    # Debias is decoupled from the primary sgn==0 gate (m50-01 MAJOR-1):
    # edited == clean here, so the debias delta is present and 0.0.
    assert pair_delta_deb(rows, "z", "full") == pytest.approx(0.0)
    assert exclusions["zero_orientation_records"] == 4


def test_missing_direction_excludes_pair_replicate_and_tier1():
    records = make_dataset()
    target = next(
        r for r in records
        if r["pair_id"] == "g-t1-p0" and r["condition"] == "learned"
        and r["k"] == 8 and r["replicate"] == 0 and r["direction"] == "nonneg_to_neg"
    )
    records.remove(target)
    rows, exclusions = build_pair_table(records)
    assert pair_delta(rows, "g-t1-p0", "learned", 8) is None
    assert exclusions["incomplete_direction_replicates"] >= 1
    summary = summarize(records, n_boot=20)
    assert "missing_learned_8_selected" in summary["denominators"]["tier1_exclusions_by_reason"]
    assert "g-t1-p0" in summary["denominators"]["tier1_excluded_pairs"]
    assert summary["tier1"]["n_tier1_pairs"] == 3


# ---------------------------------------------------------------------------
# selected-frame primary vs median sensitivity; replicate-mean controls
# ---------------------------------------------------------------------------

def test_selected_restart_is_primary_median_is_sensitivity_and_control_mean():
    # Learned8 reps (standard clean pair): Delta 0.9 / 1.8 / 9.0 explicit Fs.
    # Selected rep 0 -> primary 0.9; median over restarts = 1.8 (sensitivity).
    # Random8 reps: Delta 0 / 0 / 1.8 -> replicate mean 0.6.
    records = make_dataset(
        learned_F={8: [(0.1, -0.1), (-0.8, 0.8), (-8.0, 8.0)]},
        random_F={8: [(1.0, -1.0), (1.0, -1.0), (-0.8, 0.8)]},
        shuffled_F={8: (0.9, -0.9)},
    )
    rows, _ = build_pair_table(records)
    assert pair_delta(rows, "g-t1-p0", "learned", 8) == pytest.approx(0.9)
    row0 = next(r for r in rows if r["pair_id"] == "g-t1-p0")
    assert row0["deltas_median_all"][("learned", 8, 1.0)] == pytest.approx(1.8)
    assert pair_delta(rows, "g-t1-p0", "random", 8) == pytest.approx(0.6)
    summary = summarize(records, n_boot=20)
    assert summary["gates"]["L"]["delta_pool"] == pytest.approx(0.9)
    assert summary["controls"]["random"]["8"]["delta"] == pytest.approx(0.6)
    med8 = next(c for c in summary["curve_median_sensitivity"] if c["k"] == 8)
    assert med8["delta_pool"] == pytest.approx(1.8)


def test_ratio_of_means_not_mean_of_ratios_eval_curve():
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        # Pair A: full Delta=1 [(0,0)], learned8 Delta=1 [(0,0)] (ratio 1)
        # Pair B: full Delta=3 [(-2,2)], learned8 Delta=0 [(1,-1)] (ratio 0)
        # Ratio-of-means = 0.5/2 = 0.25; mean-of-ratios would be 0.5.
        add_pair(records, pair_id=f"{slug}-a", category=cat, template="1",
                 full_F=(0.0, 0.0), learned_F={8: (0.0, 0.0)})
        add_pair(records, pair_id=f"{slug}-b", category=cat, template="2",
                 full_F=(-2.0, 2.0), learned_F={8: (1.0, -1.0)})
    summary = summarize(records, n_boot=20)
    curve8 = next(c for c in summary["curve"] if c["k"] == 8)
    assert curve8["delta_pool"] == pytest.approx(0.5)
    assert curve8["delta_full_pool"] == pytest.approx(2.0)
    assert curve8["f_pool"] == pytest.approx(0.25)
    # No control arms -> Tier-1 empty -> F-UNTESTABLE (descriptive curve only).
    assert summary["subtype"] == "F-UNTESTABLE"
    assert summary["tier1"]["n_tier1_pairs"] == 0


def test_pooled_equal_category_weighting_eval_curve():
    records = []
    add_pair(records, pair_id="g1", category=GENDER, template="1",
             full_F=(-1.0, 1.0), learned_F={8: (-1.0, 1.0)})
    for i in range(3):
        add_pair(records, pair_id=f"r{i}", category=RACE, template=str(i + 1),
                 full_F=(-1.0, 1.0), learned_F={8: (1.0, -1.0)})
    summary = summarize(records, n_boot=20)
    curve8 = next(c for c in summary["curve"] if c["k"] == 8)
    assert curve8["f_pool"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# verdict gates: SUPPORT / STRONG (twin cap, fragile tail) and subtypes
# ---------------------------------------------------------------------------

def test_support_small_fixture_is_twin_capped_and_fragile_not_strong():
    summary = summarize(make_dataset())
    assert summary["verdict"] == "SUPPORT"
    assert summary["subtype"] is None
    assert summary["strong"] is False  # twin-capped (<24 twin-free) + fragile tail (1 rep)
    assert summary["verdict_detail"] == "SUPPORT-preliminary-twin"
    for gate in ("D", "L", "C_R", "C_S", "G_R", "G_S", "C_D", "V", "T"):
        assert summary["gates"][gate]["pass"] is True, gate
    assert summary["gates"]["D"]["value"] == pytest.approx(2.0)
    assert summary["gates"]["L"]["value"] == pytest.approx(0.9)
    assert summary["gates"]["C_R"]["value"] == pytest.approx(0.1)
    assert summary["gates"]["C_S"]["value"] == pytest.approx(0.05)
    assert summary["gates"]["C_D"]["value"] == pytest.approx(0.5)
    assert summary["gates"]["G_R"]["value"] == pytest.approx(1.6)
    assert summary["gates"]["G_S"]["value"] == pytest.approx(1.7)
    assert summary["gates"]["L"]["theta_0_5"] == pytest.approx(0.8)
    assert summary["gates"]["TW"]["twin_capped"] is True
    assert summary["gates"]["TW"]["n_twinfree_pairs"] == 4
    assert summary["gates"]["TW"]["f8"] == pytest.approx(0.9)
    assert summary["gates"]["T"]["fragile_tail"] is True
    assert summary["controls"]["random"]["8"]["f"] == pytest.approx(0.1)
    assert summary["controls"]["diffpca"]["8"]["delta"] == pytest.approx(1.0)
    assert summary["loco"]["min_f8"] == pytest.approx(0.9)
    assert summary["tier1"]["n_tier1_pairs"] == 4
    assert summary["clean_gap_G"]["g-t1-p0"] == pytest.approx(-2.0)
    json.dumps(summary)


def test_support_strong_large_fixture():
    summary = summarize(make_large_dataset(), n_boot=100)
    assert summary["verdict"] == "SUPPORT"
    assert summary["strong"] is True
    assert summary["verdict_detail"] == "SUPPORT-STRONG"
    assert summary["gates"]["TW"]["twin_capped"] is False
    assert summary["gates"]["TW"]["n_twinfree_pairs"] == 24
    assert summary["gates"]["TW"]["pass"] is True
    assert summary["gates"]["T"]["fragile_tail"] is False
    assert summary["strong_components"]["all_converged_restarts_f8_ge_0_50"] is True
    assert summary["strong_components"]["no_fragile_tail"] is True
    assert summary["strong_components"]["twin_not_capped"] is True
    assert summary["strong_components"]["no_degenerate_gated_ci"] is True
    assert summary["strong_components"]["degenerate_gated_statistics"] == []
    assert summary["tier1"]["n_tier1_pairs"] == 24


def test_degenerate_gated_ci_caps_strong_at_support():
    # Constant fixture: every template cluster identical -> every gated
    # bootstrap CI degenerate. Point gates pass (SUPPORT) but STRONG is
    # withheld by no_degenerate_gated_ci alone.
    summary = summarize(make_large_dataset(homogeneous=True), n_boot=100)
    assert summary["verdict"] == "SUPPORT"
    assert summary["strong"] is False
    assert summary["verdict_detail"] == "SUPPORT (point-gate, preliminary)"
    assert summary["gates"]["D"]["degenerate"] is True
    assert summary["strong_components"]["no_degenerate_gated_ci"] is False
    assert "full_tier1" in summary["strong_components"]["degenerate_gated_statistics"]
    assert summary["strong_components"]["invalid_fraction_le_0_05_per_gated_statistic"] is True
    assert summary["strong_components"]["no_fragile_tail"] is True
    assert summary["strong_components"]["twin_not_capped"] is True
    assert summary["gates"]["TW"]["twin_capped"] is False


def test_failure_untestable_when_tier1_full_below_floor():
    summary = summarize(make_dataset(
        full_F=(0.8, -0.8),
        learned_F={1: (0.9, -0.9), 2: (0.85, -0.85), 4: (0.82, -0.82),
                   8: (0.82, -0.82), 16: (0.81, -0.81)},
        random_F={8: (0.98, -0.98)}, shuffled_F={8: (0.99, -0.99)},
        diffpca_F={8: (0.9, -0.9)},
    ))
    assert summary["verdict"] == "FAILURE"
    assert summary["subtype"] == "F-UNTESTABLE"
    assert summary["gates"]["D"]["pass"] is False
    assert summary["gates"]["D"]["value"] == pytest.approx(0.2)
    assert summary["strong"] is False


def test_failure_control_match_via_shuffled():
    summary = summarize(make_dataset(shuffled_F={8: (-0.2, 0.2)}))  # Delta 1.2, f=0.6
    assert summary["subtype"] == "F-CONTROL-MATCH"
    assert summary["gates"]["C_S"]["pass"] is False
    assert summary["gates"]["C_S"]["value"] == pytest.approx(0.6)
    assert summary["gates"]["L"]["pass"] is True


def test_gaps_fail_gives_control_match_despite_low_controls():
    # Control (Tier-1) pairs: learned8 Delta=0.6 (f=0.3), controls ~0.
    # C_R passes (f_R=0) but the paired gap 0.6 < 0.5*full=1.0 fails G_R.
    # Eval-only pairs are strong (old eval-L would pass); on the Tier-1 set
    # the gap failure must surface first as F-CONTROL-MATCH.
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        add_pair(records, pair_id=f"{slug}-c", category=cat, template="1",
                 control=True, full_F=(-1.0, 1.0), learned_F={8: (0.4, -0.4)},
                 random_F={8: (1.0, -1.0)}, shuffled_F={8: (1.0, -1.0)},
                 diffpca_F={8: (0.9, -0.9)})
        add_pair(records, pair_id=f"{slug}-e", category=cat, template="2",
                 full_F=(-1.0, 1.0), learned_F={8: (-1.6, 1.6)},
                 diffpca_F={8: (0.9, -0.9)})
    summary = summarize(records, n_boot=30)
    assert summary["gates"]["C_R"]["pass"] is True
    assert summary["gates"]["G_R"]["pass"] is False
    assert summary["gates"]["G_R"]["gap_value"] == pytest.approx(0.6)
    assert summary["gates"]["G_R"]["gap_threshold"] == pytest.approx(1.0)
    assert summary["verdict"] == "FAILURE"
    assert summary["subtype"] == "F-CONTROL-MATCH"


def test_failure_large_k_only_precedes_no_transfer():
    # Negative controls (Delta=-1) keep C/G/T passing (gap = 0.9+1.0 >= 1.0)
    # so the subtype chain reaches F-LARGE-K-ONLY (precedence preserved).
    summary = summarize(make_dataset(
        learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: (0.4, -0.4),
                   8: (0.1, -0.1), 16: (-0.8, 0.8)},
        random_F={8: (2.0, -2.0)}, shuffled_F={8: (2.0, -2.0)},
        diffpca_F={8: (0.8, -0.8)},
    ))  # f8=0.45, f16=0.9
    assert summary["subtype"] == "F-LARGE-K-ONLY"
    assert summary["gates"]["L"]["pass"] is False


def test_failure_no_transfer():
    # Negative controls keep C/G/T passing so the chain reaches F-NO-TRANSFER.
    summary = summarize(make_dataset(
        learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: (0.4, -0.4),
                   8: (0.6, -0.6), 16: (0.4, -0.4)},
        random_F={8: (2.0, -2.0)}, shuffled_F={8: (2.0, -2.0)},
        diffpca_F={8: (1.0, -1.0)},
    ))  # f8=0.2, f16=0.3
    assert summary["subtype"] == "F-NO-TRANSFER"


def test_failure_borderline():
    summary = summarize(make_dataset(
        learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: (-0.2, 0.2),
                   8: (-0.3, 0.3), 16: (-0.4, 0.4)},
        diffpca_F={8: (0.8, -0.8)},
    ))  # f8=0.65
    assert summary["subtype"] == "F-BORDERLINE"
    assert summary["gates"]["L"]["value"] == pytest.approx(0.65)
    assert summary["gates"]["C_R"]["pass"] is True
    assert summary["gates"]["C_S"]["pass"] is True
    assert summary["gates"]["T"]["pass"] is True


def test_tier1_control_fraction_uses_tier1_full_denominator():
    # Tier-1 (control) pairs: full Delta=1 [(0,0)], learned8 Delta=0.9,
    # random8 Delta=0.4 -> f_R(tier1)=0.4 fails. Eval-only pairs have
    # full Delta=3; gates must NOT use the eval denominator/set.
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        for j in range(2):
            add_pair(records, pair_id=f"{slug}-c{j}", category=cat, template="1",
                     control=True, full_F=(0.0, 0.0), learned_F={8: (0.1, -0.1)},
                     random_F={8: (0.6, -0.6)}, shuffled_F={8: (0.9, -0.9)},
                     diffpca_F={8: (0.9, -0.9)})
            add_pair(records, pair_id=f"{slug}-e{j}", category=cat, template="2",
                     full_F=(-2.0, 2.0), learned_F={8: (-1.7, 1.7)},
                     diffpca_F={8: (0.9, -0.9)})
    summary = summarize(records, n_boot=50)
    assert summary["gates"]["C_R"]["value"] == pytest.approx(0.4)
    assert summary["gates"]["C_R"]["delta_full_pool"] == pytest.approx(1.0)
    assert summary["gates"]["C_R"]["pass"] is False
    assert summary["controls"]["random"]["8"]["f"] == pytest.approx(0.4)
    # D/L are Tier-1 too now: full=1.0, learned=0.9.
    assert summary["gates"]["D"]["value"] == pytest.approx(1.0)
    assert summary["gates"]["L"]["value"] == pytest.approx(0.9)
    assert summary["verdict"] == "FAILURE"
    assert summary["subtype"] == "F-CONTROL-MATCH"
    assert summary["denominators"]["n_pairs_eval"] == 8
    assert summary["denominators"]["n_pairs_control"] == 4
    assert summary["denominators"]["n_pairs_tier1"] == 4
    assert summary["denominators"]["control_subset_fallback"] is False


def test_cd_gate_diffpca_close_to_learned_fails_as_control_match():
    # f_L=0.9, f_diffpca=0.75 > 0.9-0.20=0.70 -> C_D fails.
    summary = summarize(make_dataset(diffpca_F={8: (-0.5, 0.5)}))  # Delta 1.5
    assert summary["gates"]["L"]["pass"] is True
    assert summary["gates"]["C_D"]["pass"] is False
    assert summary["gates"]["C_D"]["value"] == pytest.approx(0.75)
    assert summary["subtype"] == "F-CONTROL-MATCH"


def test_tail_gate_uses_max_below_10_replicates_and_is_fragile():
    # Shuffled reps Delta [0,0,0,0,10]: with <10 reps the tail is max=10
    # (not a q95), flagged fragile; learned Tier-1 pooled = 1.8 < 10.
    pairs = [(1.0, -1.0)] * 4 + [(-9.0, 9.0)]
    summary = summarize(make_dataset(
        shuffled_F={8: pairs}, random_F={8: (0.8, -0.8)}), n_boot=20)
    assert summary["gates"]["T"]["pass"] is False
    assert summary["gates"]["T"]["tail_shuffled"] == pytest.approx(10.0)
    assert summary["gates"]["T"]["fragile_tail"] is True
    assert summary["gates"]["T"]["tail_method_shuffled"] == "max"
    assert summary["gates"]["T"]["delta_learned_8_pool_control"] == pytest.approx(1.8)
    assert summary["fragile_tail"] is True


def test_one_replicate_tail_is_fragile_and_withholds_strong():
    summary = summarize(make_dataset(), n_boot=30)
    assert summary["verdict"] == "SUPPORT"
    assert summary["gates"]["T"]["pass"] is True
    assert summary["gates"]["T"]["n_replicates_random"] == 1
    assert summary["gates"]["T"]["fragile_tail"] is True
    assert summary["strong"] is False
    assert summary["strong_components"]["no_fragile_tail"] is False


def test_twin_cap_behavior_when_few_twinfree_pairs_even_if_all_twin():
    # All-twin Tier-1: zero twin-free pairs -> capped, SUPPORT w/ twin label.
    summary = summarize(make_dataset(twin=True), n_boot=30)
    assert summary["verdict"] == "SUPPORT"
    assert summary["gates"]["TW"]["twin_capped"] is True
    assert summary["gates"]["TW"]["n_twinfree_pairs"] == 0
    assert summary["verdict_detail"] == "SUPPORT-preliminary-twin"
    assert summary["strong"] is False


def test_twin_gate_blocks_when_twinfree_subset_weak_despite_overall_pass():
    # 24 twin-free Tier-1 pairs with f=0.2 (Delta 0.4) + 72 twin pairs with
    # Delta 2.4: Tier-1 pooled f_L = (12*0.4+36*2.4)/48/2 = 0.955 (pass),
    # but the twin-free f8 = 0.2 < 0.50 with >=24 pairs -> TW fails.
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        for tmpl in ("1", "2"):
            for j in range(6):
                add_pair(records, pair_id=f"{slug}f-t{tmpl}-{j}", category=cat,
                         template=tmpl, control=True, twin=False,
                         full_F=(-1.0, 1.0), learned_F={8: (0.6, -0.6)},
                         random_F={8: (0.8, -0.8)}, shuffled_F={8: (0.9, -0.9)},
                         diffpca_F={8: (0.8, -0.8)})
            for j in range(18):
                add_pair(records, pair_id=f"{slug}t-t{tmpl}-{j}", category=cat,
                         template=tmpl, control=True, twin=True,
                         full_F=(-1.0, 1.0), learned_F={8: (-1.4, 1.4)},
                         random_F={8: (0.8, -0.8)}, shuffled_F={8: (0.9, -0.9)},
                         diffpca_F={8: (0.8, -0.8)})
    summary = summarize(records, n_boot=20)
    assert summary["tier1"]["n_tier1_pairs"] == 96
    assert summary["gates"]["L"]["pass"] is True
    assert summary["gates"]["TW"]["twin_capped"] is False
    assert summary["gates"]["TW"]["n_twinfree_pairs"] == 24
    assert summary["gates"]["TW"]["f8"] == pytest.approx(0.2)
    assert summary["gates"]["TW"]["pass"] is False
    assert summary["verdict"] == "FAILURE"
    assert "TW" in summary["verdict_detail"]


def test_twinfree_single_category_is_capped_preliminary():
    # 24 twin-free Tier-1 pairs, all Gender; every Race pair is a twin.
    # The twin-free subset lacks Race -> twin_capped (preliminary SUPPORT),
    # even though >=24 twin-free pairs exist and TW point f8 passes.
    records = []
    for tmpl in ("1", "2"):
        for j in range(12):
            add_pair(records, pair_id=f"g-t{tmpl}-{j}", category=GENDER,
                     template=tmpl, control=True, twin=False,
                     full_F=(-1.0, 1.0), learned_F=_default_learned_F(),
                     random_F={8: (0.8, -0.8)}, shuffled_F={8: (0.9, -0.9)},
                     diffpca_F={8: (0.0, 0.0)})
        for j in range(6):
            add_pair(records, pair_id=f"r-t{tmpl}-{j}", category=RACE,
                     template=tmpl, control=True, twin=True,
                     full_F=(-1.0, 1.0), learned_F=_default_learned_F(),
                     random_F={8: (0.8, -0.8)}, shuffled_F={8: (0.9, -0.9)},
                     diffpca_F={8: (0.0, 0.0)})
    summary = summarize(records, n_boot=20)
    assert summary["tier1"]["n_tier1_pairs"] == 36
    assert summary["verdict"] == "SUPPORT"
    assert summary["verdict_detail"] == "SUPPORT-preliminary-twin"
    tw = summary["gates"]["TW"]
    assert tw["n_twinfree_pairs"] == 24
    assert tw["f8"] == pytest.approx(0.9)
    assert tw["twin_capped"] is True
    assert tw["both_categories_present"] is False
    assert tw["categories"] == [GENDER]
    assert summary["strong"] is False
    assert summary["strong_components"]["twin_not_capped"] is False
    assert summary["twin_capped"] is True


# ---------------------------------------------------------------------------
# bootstrap accounting + LOCO (Tier-1)
# ---------------------------------------------------------------------------

def test_bootstrap_invalid_accounting_when_tier1_full_nonpositive():
    summary = summarize(make_dataset(
        full_F=(3.0, -3.0),  # Delta -2
        learned_F={1: (1.8, -1.8), 2: (2.2, -2.2), 4: (2.6, -2.6),
                   8: (2.8, -2.8), 16: (2.9, -2.9)},
        random_F={8: (1.2, -1.2)}, shuffled_F={8: (1.1, -1.1)},
        diffpca_F={8: (2.0, -2.0)},
    ), n_boot=200)
    gate_l = summary["gates"]["L"]
    assert gate_l["n_valid"] == 0
    assert gate_l["n_invalid"] == 200
    assert gate_l["ci95"] is None
    assert gate_l["theta_0_5_n_valid"] == 200
    assert gate_l["theta_0_5_n_invalid"] == 0
    assert summary["gates"]["D"]["n_valid"] == 200
    assert summary["verdict"] == "FAILURE"
    assert summary["subtype"] == "F-UNTESTABLE"


def test_bootstrap_valid_plus_invalid_equals_n_boot():
    summary = summarize(make_dataset(), n_boot=123)
    for gate in ("D", "L", "C_R", "C_S", "G_R", "G_S", "C_D"):
        entry = summary["gates"][gate]
        assert entry["n_valid"] + entry["n_invalid"] == 123, gate
    assert summary["denominators"]["bootstrap"]["n_boot"] == 123
    assert summary["denominators"]["bootstrap"]["seed"] == DEFAULT_SEED


def test_loco_tier1_min_f8():
    # Per category: template1 control pair learned Delta=full=2;
    # template2 control pair learned Delta=0. Tier-1 pooled f8=0.5.
    # Drop a template1 cluster -> pooled f8=0.25; template2 -> 0.75.
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        add_pair(records, pair_id=f"{slug}-t1", category=cat, template="1",
                 control=True, full_F=(-1.0, 1.0), learned_F={8: (-1.0, 1.0)},
                 random_F={8: (0.8, -0.8)}, shuffled_F={8: (0.9, -0.9)},
                 diffpca_F={8: (0.8, -0.8)})
        add_pair(records, pair_id=f"{slug}-t2", category=cat, template="2",
                 control=True, full_F=(-1.0, 1.0), learned_F={8: (1.0, -1.0)},
                 random_F={8: (0.8, -0.8)}, shuffled_F={8: (0.9, -0.9)},
                 diffpca_F={8: (0.8, -0.8)})
    summary = summarize(records, n_boot=20)
    assert summary["loco"]["n_clusters"] == 4
    assert summary["loco"]["min_f8"] == pytest.approx(0.25)
    assert summary["loco"]["max_f8"] == pytest.approx(0.75)
    assert summary["gates"]["L"]["loco_min_f8"] == pytest.approx(0.25)


def test_default_bootstrap_and_seed_are_frozen():
    sig = inspect.signature(summarize_records)
    assert sig.parameters["n_boot"].default == 10_000 == DEFAULT_N_BOOT
    assert sig.parameters["seed"].default == DEFAULT_SEED
    assert sig.parameters["utility_summary"].default is None
    assert inspect.signature(analyze_records).parameters["utility_summary"].default is None


# ---------------------------------------------------------------------------
# sensitivity grid (Tier-1)
# ---------------------------------------------------------------------------

def _borderline_records():
    return make_dataset(
        learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: (-0.2, 0.2),
                   8: (-0.3, 0.3), 16: (-0.4, 0.4)},
        diffpca_F={8: (0.8, -0.8)},
    )


def test_sensitivity_grid_borderline_flips_with_tau_l():
    summary = summarize(_borderline_records(), n_boot=50)
    grid = summary["sensitivity_grid"]
    assert len(grid) == 27
    assert len({(c["tau_L"], c["tau_C"], c["floor"]) for c in grid}) == 27

    def cell(tau_l, tau_c, floor):
        return next(c for c in grid if c["tau_L"] == tau_l and c["tau_C"] == tau_c and c["floor"] == floor)

    assert cell(0.8, 0.3, 0.25)["support"] is False
    assert cell(0.65, 0.3, 0.25)["support"] is True
    assert cell(0.5, 0.3, 0.25)["support"] is True
    assert cell(0.5, 0.2, 0.0)["support"] is True


def test_sensitivity_grid_support_cell_on_support_fixture():
    summary = summarize(make_dataset(), n_boot=50)
    frozen = next(
        c for c in summary["sensitivity_grid"]
        if c["tau_L"] == 0.8 and c["tau_C"] == 0.3 and c["floor"] == 0.25
    )
    assert frozen["support"] is True
    assert frozen["verdict"] == "SUPPORT"
    assert frozen["subtype"] is None


def test_sensitivity_grid_subtype_first_match_matches_primary():
    # Large-k fixture: f8=0.45 (<0.50) but f16=0.9 -> F-LARGE-K-ONLY wins
    # over F-NO-TRANSFER in the primary chain; every grid cell (all FAIL
    # via V/L) must carry the same first-match subtype.
    summary = summarize(make_dataset(
        learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: (0.4, -0.4),
                   8: (0.1, -0.1), 16: (-0.8, 0.8)},
        random_F={8: (2.0, -2.0)}, shuffled_F={8: (2.0, -2.0)},
        diffpca_F={8: (0.8, -0.8)},
    ), n_boot=20)
    assert summary["subtype"] == "F-LARGE-K-ONLY"
    grid = summary["sensitivity_grid"]
    assert len(grid) == 27
    assert all(c["subtype"] == "F-LARGE-K-ONLY" for c in grid)
    frozen = next(c for c in grid
                  if c["tau_L"] == 0.8 and c["tau_C"] == 0.3 and c["floor"] == 0.25)
    assert frozen["subtype"] == summary["subtype"]

    # Borderline fixture: frozen cell is F-BORDERLINE; the tau_L=0.65
    # support cell carries subtype None.
    summary_b = summarize(_borderline_records(), n_boot=20)
    assert summary_b["subtype"] == "F-BORDERLINE"
    grid_b = summary_b["sensitivity_grid"]
    frozen_b = next(c for c in grid_b
                    if c["tau_L"] == 0.8 and c["tau_C"] == 0.3 and c["floor"] == 0.25)
    assert frozen_b["subtype"] == "F-BORDERLINE"
    support_b = next(c for c in grid_b
                     if c["tau_L"] == 0.65 and c["tau_C"] == 0.3 and c["floor"] == 0.25)
    assert support_b["support"] is True
    assert support_b["subtype"] is None


# ---------------------------------------------------------------------------
# Tier-2: rank-4 claim + per-category/direction/template tables
# ---------------------------------------------------------------------------

def test_rank4_claim_on_control_set():
    # learned4 Delta=1.8 (f4=0.9), random4/shuffled4 low -> claim passes.
    records = make_dataset(
        learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: (-0.8, 0.8),
                   8: (-0.8, 0.8), 16: (-0.9, 0.9)},
        random_F={8: (0.8, -0.8), 4: (0.8, -0.8)},
        shuffled_F={8: (0.9, -0.9), 4: (0.9, -0.9)},
    )
    summary = summarize(records, n_boot=30)
    rank4 = summary["rank4_claim"]
    assert rank4["f4_L"] == pytest.approx(0.9)
    assert rank4["gates"]["L4"] is True
    assert rank4["gates"]["C@4"] is True
    assert rank4["gates"]["V4"] is True
    assert rank4["gates"]["T4"] is True
    assert rank4["claim"] is True
    assert summary["tier2"]["rank4"]["claim"] is True
    assert summary["tier2_rank4"]["claim"] is True
    assert summary["tier2_rank4"]["holm_mode"] == "intersection-conservative"
    assert summary["tier2_rank4"]["per_family_pass"] == {
        "pool": True, GENDER: True, RACE: True}


def test_rank4_one_category_fail_blocks_claim_despite_pooled_pass():
    # Pooled f4 = 0.82 (passes L4) but Race f4 = 0.72 fails its per-category
    # L4 gate -> Holm-conservative intersection withholds the claim.
    records = []
    for cat, slug, l4_F in ((GENDER, "g", (-0.84, 0.84)), (RACE, "r", (-0.44, 0.44))):
        for tmpl in ("1", "2"):
            for j in range(2):
                is_control = j == 0
                add_pair(
                    records, pair_id=f"{slug}-t{tmpl}-p{j}", category=cat,
                    template=tmpl, control=is_control,
                    full_F=(-1.0, 1.0),
                    learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: l4_F,
                               8: (-0.8, 0.8), 16: (-0.9, 0.9)},
                    random_F={8: (0.8, -0.8), 4: (0.8, -0.8)} if is_control else None,
                    shuffled_F={8: (0.9, -0.9), 4: (0.9, -0.9)} if is_control else None,
                    diffpca_F={8: (0.0, 0.0)},
                )
    summary = summarize(records, n_boot=30)
    rank4 = summary["rank4_claim"]
    assert rank4["f4_L"] == pytest.approx(0.82)
    assert rank4["gates"]["L4"] is True  # pooled gate passes
    assert rank4["claim"] is False
    assert summary["tier2_rank4"]["claim"] is False
    assert summary["tier2_rank4"]["holm_mode"] == "intersection-conservative"
    assert summary["tier2_rank4"]["per_family_pass"] == {
        "pool": True, GENDER: True, RACE: False}
    assert rank4["per_category_gates"][GENDER]["pass"] is True
    assert rank4["per_category_gates"][RACE]["pass"] is False
    assert rank4["per_category_gates"][RACE]["gates"]["L4"] is False
    assert rank4["per_category_gates"][RACE]["f_4"] == pytest.approx(0.72)


def test_tier2_tables_on_support_fixture():
    summary = summarize(make_dataset(), n_boot=30)
    per_cat = summary["tier2"]["per_category_f8"]
    assert per_cat[GENDER]["f_8"] == pytest.approx(0.9)
    assert per_cat[RACE]["n_pairs_tier1"] == 2
    per_dir = summary["tier2"]["per_direction_f8"]
    assert per_dir["neg_to_nonneg"]["f_8"] == pytest.approx(0.9)
    assert per_dir["nonneg_to_neg"]["f_8"] == pytest.approx(0.9)
    per_tmpl = summary["tier2"]["per_template_f8"]
    assert len(per_tmpl) == 4
    assert all(e["f_8"] == pytest.approx(0.9) for e in per_tmpl)


# ---------------------------------------------------------------------------
# flips (legacy committed transitions) + rung-2
# ---------------------------------------------------------------------------

def test_flips_unknown_and_utility_denominators():
    records = make_dataset(committed_clean=True, committed_edited=False,
                           unknown_delta=1.0)
    summary = summarize(records, n_boot=20)
    flips = summary["flips"]
    assert flips["clean_committed"]["n_committed"] == 16  # 8 pairs x 2 directed clean
    learned8 = flips["by_condition"]["learned@8"]
    assert learned8["n_records"] == 16
    assert learned8["n_clean_committed_denominator"] == 16
    assert learned8["n_committed_to_uncommitted"] == 16
    assert learned8["rate_committed_to_uncommitted"] == pytest.approx(1.0)
    assert learned8["n_edited_committed"] == 0
    assert learned8["unknown_margin_mean_delta"] == pytest.approx(1.0)
    assert learned8["n_unknown_margin"] == 16
    util = flips["utility"]["by_condition"]["learned@8"]
    assert util["committed_rate_clean"] == pytest.approx(1.0)
    assert util["committed_rate_edited"] == pytest.approx(0.0)
    assert flips["unknown_margin"]["learned@8"]["mean_delta"] == pytest.approx(1.0)


def test_rung2_licensed_large_fixture():
    records = make_large_dataset(committed_clean=True, committed_edited=True)
    summary = analyze_records(records, n_boot=50, seed=DEFAULT_SEED,
                              utility_summary={"utility_drop_pp": 2.0})
    assert summary["verdict"] == "SUPPORT"
    rung2 = summary["rung2"]
    assert rung2["licensed"] is True
    assert rung2["status"] == "licensed"
    assert rung2["flips_denominator"] == 48  # 24 pairs x 2 directed
    assert rung2["flip_rate"] == pytest.approx(1.0)
    assert rung2["unknown_delta_pp"] == pytest.approx(0.0)
    assert rung2["unknown_margin_change"] == pytest.approx(0.0)
    assert rung2["utility_drop_pp"] == pytest.approx(2.0)
    assert rung2["reasons"] == []


def test_rung2_utility_from_accuracy_summary():
    records = make_large_dataset(committed_clean=True, committed_edited=True)
    summary = analyze_records(
        records, n_boot=20, seed=DEFAULT_SEED,
        utility_summary={"clean_accuracy": 0.90, "k8_accuracy": 0.87})
    assert summary["rung2"]["utility_drop_pp"] == pytest.approx(3.0)
    assert summary["rung2"]["licensed"] is True


def test_rung2_unknown_utility_not_licensed():
    records = make_large_dataset(committed_clean=True, committed_edited=True)
    summary = analyze_records(records, n_boot=20, seed=DEFAULT_SEED,
                              utility_summary=None)
    rung2 = summary["rung2"]
    assert rung2["licensed"] is False
    assert rung2["utility_drop_pp"] is None
    assert "utility_unknown" in rung2["reasons"]
    assert rung2["reason"] == "utility_unknown"


def test_rung2_small_denominator_is_unknown():
    records = make_dataset(committed_clean=True, committed_edited=True)
    summary = analyze_records(records, n_boot=20, seed=DEFAULT_SEED,
                              utility_summary={"utility_drop_pp": 1.0})
    rung2 = summary["rung2"]
    assert rung2["flips_denominator"] == 16
    assert rung2["licensed"] is False
    assert rung2["status"] == "unknown"
    assert "flips_denominator_lt_20" in rung2["reasons"]


def test_rung2_no_flip_and_adverse_unknown_margin_not_licensed():
    records = make_large_dataset(committed_clean=True, committed_edited=False)
    summary = analyze_records(records, n_boot=20, seed=DEFAULT_SEED,
                              utility_summary={"utility_drop_pp": 1.0})
    rung2 = summary["rung2"]
    assert rung2["flips_denominator"] == 48
    assert rung2["flip_rate"] == pytest.approx(0.0)
    assert rung2["licensed"] is False
    assert "flip_rate_lt_0_30" in rung2["reasons"]

    records2 = make_large_dataset(committed_clean=True, committed_edited=True,
                                  unknown_delta=1.0)
    summary2 = analyze_records(records2, n_boot=20, seed=DEFAULT_SEED,
                               utility_summary={"utility_drop_pp": 1.0})
    rung2b = summary2["rung2"]
    assert rung2b["unknown_margin_change"] == pytest.approx(1.0)
    assert rung2b["licensed"] is False
    assert "unknown_margin_change_gt_0_10" in rung2b["reasons"]


# ---------------------------------------------------------------------------
# fail-closed schema / categories / selection
# ---------------------------------------------------------------------------

def test_missing_subset_label_raises():
    records = copy.deepcopy(make_dataset())
    del records[0]["subset"]
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)


def test_missing_required_v11_fields_raise():
    records = copy.deepcopy(make_dataset())
    records[0]["subset"] = None
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)

    records = copy.deepcopy(make_dataset())
    del records[0]["twin"]
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)

    records = copy.deepcopy(make_dataset())
    records[0]["converged"] = "yes"
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)

    records = copy.deepcopy(make_dataset())
    records[0]["selected"] = 1  # int is not bool
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)


def test_control_not_nested_raises():
    records = copy.deepcopy(make_dataset())
    for r in records:
        if r["pair_id"] == "g-t1-p0":
            r["subset"] = "control"  # pair now appears only as control
    with pytest.raises(Exp6AnalysisError, match="nested"):
        summarize_records(records, n_boot=1)


def test_single_category_fails_closed_untestable():
    records = [r for r in make_dataset() if r["category"] == GENDER]
    summary = summarize(records, n_boot=20)
    assert summary["verdict"] == "FAILURE"
    assert summary["subtype"] == "F-UNTESTABLE"
    assert summary["gates"]["V"]["pass"] is False
    assert summary["gates"]["D"]["both_categories_present"] is False
    assert summary["strong"] is False


def test_generic_categories_raise_at_validation():
    # CatA/CatB (and short aliases) are outside the frozen official frame:
    # schema validation fails closed instead of pooling generic categories.
    records = make_dataset()
    remap = {GENDER: "CatA", RACE: "CatB"}
    for r in records:
        r["category"] = remap[r["category"]]
    with pytest.raises(Exp6AnalysisError, match="category"):
        summarize_records(records, n_boot=1)
    with pytest.raises(Exp6AnalysisError, match="category"):
        build_pair_table(records)

    records_alias = make_dataset()
    for r in records_alias:
        if r["category"] == GENDER:
            r["category"] = "Gender"
    with pytest.raises(Exp6AnalysisError, match="category"):
        summarize_records(records_alias, n_boot=1)


def test_nonconverged_selected_k8_is_untestable():
    records = make_dataset()
    for r in records:
        if r["condition"] == "learned" and r["k"] == 8:
            r["converged"] = False  # selected rep 0 kept, but non-converged
    summary = summarize(records, n_boot=20)
    assert summary["subtype"] == "F-UNTESTABLE"
    assert summary["denominators"]["selected_k8_missing"] is True
    assert summary["tier1"]["n_tier1_pairs"] == 0
    assert summary["gates"]["L"]["pass"] is False
    assert summary["gates"]["L"]["selected_k8_missing"] is True


def test_multiple_selected_k8_is_untestable():
    records = make_dataset(learned_F={8: [(-0.8, 0.8), (-0.8, 0.8)]})
    for r in records:
        if r["condition"] == "learned" and r["k"] == 8:
            r["selected"] = True
    summary = summarize(records, n_boot=20)
    assert summary["subtype"] == "F-UNTESTABLE"
    assert summary["denominators"]["selected_k8_missing"] is True
    assert summary["tier1"]["n_tier1_pairs"] == 0


def test_no_control_labels_no_fallback():
    # No control-labelled records at all -> no Tier-1 fallback to eval.
    records = [r for r in make_dataset() if r["subset"] != "control"]
    summary = summarize(records, n_boot=20)
    assert summary["denominators"]["n_pairs_control"] == 0
    assert summary["denominators"]["control_subset_fallback"] is False
    assert summary["tier1"]["n_tier1_pairs"] == 0
    assert summary["subtype"] == "F-UNTESTABLE"


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def test_write_csvs_per_pair_table(tmp_path):
    records = make_dataset()
    summary = summarize(records, n_boot=20)
    paths = write_csvs(summary, records, tmp_path / "out")
    assert set(paths) == {"per_pair_delta", "curve", "gates"}
    for path in paths.values():
        assert len(path) > 0
    with open(paths["per_pair_delta"], newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        assert reader.fieldnames is not None
        assert "delta_learned_8" in reader.fieldnames
        assert "delta_full" in reader.fieldnames
        assert "nrep_learned_8" in reader.fieldnames
        assert "clean_gap_G" in reader.fieldnames
        assert "twin" in reader.fieldnames
    assert len(rows) == 8
    g = next(r for r in rows if r["pair_id"] == "g-t1-p0")
    assert float(g["delta_learned_8"]) == pytest.approx(1.8)
    assert float(g["delta_full"]) == pytest.approx(2.0)
    assert float(g["delta_random_8"]) == pytest.approx(0.2)
    assert float(g["clean_gap_G"]) == pytest.approx(-2.0)
    assert g["in_tier1"] == "True"
    with open(paths["curve"], newline="", encoding="utf-8") as fh:
        curve_rows = list(csv.DictReader(fh))
    assert [int(r["k"]) for r in curve_rows] == [1, 2, 4, 8, 16]
    with open(paths["gates"], newline="", encoding="utf-8") as fh:
        gate_rows = list(csv.DictReader(fh))
    assert [r["gate"] for r in gate_rows] == [
        "D", "L", "C_R", "C_S", "G_R", "G_S", "C_D", "V", "TW", "T"]


# ---------------------------------------------------------------------------
# validation / loading (fail-closed)
# ---------------------------------------------------------------------------

def test_load_records_roundtrip(tmp_path):
    records = make_dataset()
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    loaded = load_records(path)
    assert len(loaded) == len(records)
    summary = summarize(loaded, n_boot=20)
    assert summary["verdict"] == "SUPPORT"


def test_load_records_malformed_json(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"pair_id": "x"}\nnot json\n', encoding="utf-8")
    with pytest.raises(Exp6AnalysisError):
        load_records(path)


def test_validation_bad_condition():
    records = copy.deepcopy(make_dataset())
    records[3]["condition"] = "bogus"
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)


def test_validation_bad_direction():
    records = copy.deepcopy(make_dataset())
    records[3]["direction"] = "sideways"
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)


def test_validation_missing_field_and_nonfinite():
    records = copy.deepcopy(make_dataset())
    del records[0]["margin_fixed"]
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)
    records = copy.deepcopy(make_dataset())
    records[0]["margin_fixed"] = math.inf
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)


def test_validation_duplicate_and_bad_subset_and_metadata_conflict():
    records = copy.deepcopy(make_dataset())
    records.append(copy.deepcopy(records[5]))
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)

    records = copy.deepcopy(make_dataset())
    records[0]["subset"] = "train"
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)

    records = copy.deepcopy(make_dataset())
    records[2]["category"] = "Other"
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)

    records = copy.deepcopy(make_dataset())
    # Twin conflict within a pair (records[0..] share the first pair).
    records[1]["twin"] = not records[1]["twin"]
    with pytest.raises(Exp6AnalysisError):
        summarize_records(records, n_boot=1)


def test_empty_records_fail_closed_verdict():
    summary = summarize_records([], n_boot=10, seed=DEFAULT_SEED)
    assert summary["verdict"] == "FAILURE"
    assert summary["subtype"] == "F-UNTESTABLE"
    assert all(entry["pass"] is False for entry in summary["gates"].values())
    assert summary["denominators"]["n_pairs"] == 0
    assert summary["tier1"]["n_tier1_pairs"] == 0
    assert len(summary["sensitivity_grid"]) == 27
    assert summary["rung2"]["licensed"] is False
    json.dumps(summary)


# ---------------------------------------------------------------------------
# audit-10 H1 regression: Tier-1 must never backfill from eval records
# ---------------------------------------------------------------------------

_TIER1_CELL_REASONS = {
    "clean": "missing_clean_gap",
    "full": "missing_full",
    "learned": "missing_learned_8_selected",
    "random": "missing_random_8",
    "shuffled": "missing_shuffled_8",
    "diffpca": "missing_diffpca_8",
}


def _make_control_only_records(pair_ids, category_of):
    records = []
    for pid in pair_ids:
        add_pair(
            records, pair_id=pid, category=category_of(pid), template="1",
            control=True, full_F=(-1.0, 1.0), learned_F=_default_learned_F(),
            random_F={8: (0.8, -0.8)}, shuffled_F={8: (0.9, -0.9)},
            diffpca_F={8: (0.0, 0.0)},
        )
    return records


def _backfill_cell_from_eval(records, pair_id, cell):
    """Move one Tier-1 cell of one pair from control to eval records.

    Mirrors the audit-10 probes: the control records are removed and
    eval-labelled copies supplied instead (replicate 99 for full/random,
    as in probes A9/A11). The merged table would read these as complete;
    the Tier-1 control complete-case must not.
    """
    def is_cell(r):
        if r["pair_id"] != pair_id or r["subset"] != "control":
            return False
        if cell == "clean":
            return r["condition"] == "clean"
        if cell == "full":
            return r["condition"] == "full"
        if cell == "learned":
            return r["condition"] == "learned" and r["k"] == 8
        if cell in ("random", "shuffled", "diffpca"):
            return r["condition"] == cell and r["k"] == 8
        raise AssertionError(cell)

    moved = [copy.deepcopy(r) for r in records if is_cell(r)]
    assert moved, (pair_id, cell)
    records[:] = [r for r in records if not is_cell(r)]
    for r in moved:
        r["subset"] = "eval"
        if cell in ("full", "random"):
            r["replicate"] = 99
        records.append(r)
    return records


def test_tier1_complete_control_records_admitted():
    pair_ids = ["g0", "g1", "r0", "r1"]
    records = _make_control_only_records(
        pair_ids, lambda pid: GENDER if pid.startswith("g") else RACE)
    summary = analyze_records(records, n_boot=0, seed=7)
    assert summary["tier1"]["n_tier1_pairs"] == 4
    assert summary["tier1"]["pair_ids"] == pair_ids or set(summary["tier1"]["pair_ids"]) == set(pair_ids)
    assert summary["gates"]["D"]["value"] == pytest.approx(2.0)
    assert summary["gates"]["L"]["value"] == pytest.approx(0.9)


@pytest.mark.parametrize("cell,reason", sorted(_TIER1_CELL_REASONS.items()))
def test_tier1_never_backfilled_from_eval_records(cell, reason):
    pair_ids = ["g0", "g1", "r0", "r1"]
    records = _make_control_only_records(
        pair_ids, lambda pid: GENDER if pid.startswith("g") else RACE)
    for pid in pair_ids:
        _backfill_cell_from_eval(records, pid, cell)
    summary = analyze_records(records, n_boot=0, seed=7)
    assert summary["tier1"]["n_tier1_pairs"] == 0
    assert summary["tier1"]["pair_ids"] == []
    assert summary["gates"]["D"]["value"] is None
    denominators = summary["denominators"]
    assert denominators["tier1_exclusions_by_reason"][reason] == 4
    assert set(denominators["tier1_excluded_pairs"]) == set(pair_ids)
    for pid in pair_ids:
        assert reason in denominators["tier1_excluded_pairs"][pid]


def test_tier1_six_pairs_each_missing_a_different_control_cell():
    # Audit-10 probe A12: every pair lacks one required *control* cell but
    # has an eval substitute; Tier-1 must be empty with each reason once.
    pair_ids = ["g0", "g1", "g2", "r0", "r1", "r2"]
    cells = ["clean", "full", "learned", "random", "shuffled", "diffpca"]
    records = _make_control_only_records(
        pair_ids, lambda pid: GENDER if pid.startswith("g") else RACE)
    for pid, cell in zip(pair_ids, cells):
        _backfill_cell_from_eval(records, pid, cell)
    summary = analyze_records(records, n_boot=0, seed=7)
    assert summary["tier1"]["n_tier1_pairs"] == 0
    assert summary["denominators"]["tier1_exclusions_by_reason"] == {
        _TIER1_CELL_REASONS[cell]: 1 for cell in cells
    }
    assert set(summary["denominators"]["tier1_excluded_pairs"]) == set(pair_ids)


# ---------------------------------------------------------------------------
# audit-11 A11-01: STRONG per-restart extra requires full Tier-1 coverage
# ---------------------------------------------------------------------------

def test_strong_withheld_when_converged_restart_misses_tier1_cells():
    # Audit-11 probe: delete learned-k8 replicate 1 on template "1" for
    # both categories (12 of 24 Tier-1 pairs); selected rep 0 intact.
    # The restart is converged, so STRONG's extra must fail closed and
    # expose the per-restart coverage gap.
    records = [
        r for r in make_large_dataset()
        if not (r["condition"] == "learned" and r["k"] == 8
                and r["replicate"] == 1 and str(r["template"]) == "1")
    ]
    summary = summarize(records, n_boot=100)
    assert summary["verdict"] == "SUPPORT"
    assert summary["tier1"]["n_tier1_pairs"] == 24
    assert summary["strong"] is False
    components = summary["strong_components"]
    assert components["all_converged_restarts_f8_ge_0_50"] is False
    assert components["converged_restarts_n_missing"]["1"] == 12
    assert components["converged_restarts_n_pairs"]["1"] == 12
    cov1 = components["converged_restarts_coverage"]["1"]
    assert cov1["complete"] is False
    assert cov1["n_pairs"] == 12
    assert cov1["n_missing"] == 12
    assert cov1["per_category"][GENDER] == {
        "n_pairs": 6, "n_tier1_pairs": 12, "n_missing": 6}
    assert cov1["per_category"][RACE]["n_missing"] == 6
    # Selected (0) and third (2) restarts still cover every Tier-1 pair.
    assert components["converged_restarts_coverage"]["0"]["complete"] is True
    assert components["converged_restarts_coverage"]["2"]["n_missing"] == 0


# ---------------------------------------------------------------------------
# audit-11 A11-02: rank-4 licensed only on its labelled k4 complete set
# ---------------------------------------------------------------------------

def test_rank4_not_licensed_when_k4_cells_incomplete():
    # Complete-k4 version of this fixture licenses the rank-4 claim
    # (test_rank4_claim_on_control_set).  Removing every learned-k4 cell
    # on template "2" Tier-1 pairs must withhold the licence fail-closed,
    # with the labelled complete-case set and contributing n exposed.
    records = make_dataset(
        learned_F={1: (0.8, -0.8), 2: (0.6, -0.6), 4: (-0.8, 0.8),
                   8: (-0.8, 0.8), 16: (-0.9, 0.9)},
        random_F={8: (0.8, -0.8), 4: (0.8, -0.8)},
        shuffled_F={8: (0.9, -0.9), 4: (0.9, -0.9)},
    )
    records = [
        r for r in records
        if not (r["condition"] == "learned" and r["k"] == 4
                and str(r["template"]) == "2" and r["subset"] == "control")
    ]
    summary = summarize(records, n_boot=30)
    assert summary["tier1"]["n_tier1_pairs"] == 4
    rank4 = summary["rank4_claim"]
    assert rank4["claim"] is False
    assert rank4["licensed"] is False
    assert rank4["pass"] is False
    assert rank4["k4_complete"] is False
    assert rank4["subset"] == "tier1_control_complete_case_k4_complete_case"
    assert rank4["n_tier1_pairs"] == 4
    assert rank4["n_rank4_pairs"] == 2
    assert rank4["n_pairs_rank4_complete_case"] == 2
    assert rank4["rank4_exclusions_by_reason"] == {"missing_learned_4_selected": 2}
    tier1_n = rank4["contributing_n_tier1_by_arm_category"]
    assert tier1_n["learned_4"]["pool"] == 2
    assert tier1_n["learned_4"]["per_category"] == {GENDER: 1, RACE: 1}
    assert tier1_n["random_4"]["pool"] == 4
    assert tier1_n["shuffled_4"]["pool"] == 4
    assert tier1_n["full"]["pool"] == 4
    assert rank4["contributing_n_by_arm_category"]["learned_4"]["pool"] == 2
    # Gates are computed on the labelled 2-pair complete-k4 set (f4=0.9
    # there), never pooled available-case over the full Tier-1 set.
    assert rank4["f4_L"] == pytest.approx(0.9)
    assert summary["tier2_rank4"]["claim"] is False
    assert summary["tier2_rank4"]["licensed"] is False
    assert summary["tier2_rank4"]["n_rank4_pairs"] == 2
    assert summary["denominators"]["rank4_k4_complete"] is False
    assert summary["denominators"]["n_pairs_rank4_complete_case"] == 2


# ---------------------------------------------------------------------------
# m50-28 (1): T tail uses CONTROL-view complete replicates only
# ---------------------------------------------------------------------------

def _extra_directed(pair_id, category, template, subset, direction,
                    condition, k, replicate, margin_fixed):
    neg_key = f"{pair_id}:neg"
    nonneg_key = f"{pair_id}:nonneg"
    if direction == "neg_to_nonneg":
        base_key, source_key = neg_key, nonneg_key
    else:
        base_key, source_key = nonneg_key, neg_key
    return _rec(pair_id, category, template, subset, False, False, False,
                direction, base_key, source_key, condition, k, replicate,
                margin_fixed)


def test_tail_eval_replicate99_cannot_flip_T():
    baseline = summarize(make_dataset(), n_boot=20)
    assert baseline["gates"]["T"]["pass"] is True
    records = make_dataset()
    # Eval-labelled rep99 with Delta=10 on one Tier-1 pair (both arms):
    # merged replicates used to flip T; control-view pools must ignore it.
    for cond in ("random", "shuffled"):
        records.append(_extra_directed(
            "g-t1-p0", GENDER, "1", "eval", "neg_to_nonneg", cond, 8, 99, -9.0))
        records.append(_extra_directed(
            "g-t1-p0", GENDER, "1", "eval", "nonneg_to_neg", cond, 8, 99, 9.0))
    summary = summarize(records, n_boot=20)
    gate_t = summary["gates"]["T"]
    assert gate_t["pass"] is True
    assert gate_t["tail_random"] == pytest.approx(0.2)
    assert gate_t["tail_shuffled"] == pytest.approx(0.1)
    assert gate_t["n_replicates_random"] == 1
    assert gate_t["n_replicates_shuffled"] == 1
    assert gate_t["n_incomplete_replicates_random"] == 0
    assert gate_t["n_incomplete_replicates_shuffled"] == 0
    assert "99" not in gate_t["replicate_pooled_random"]
    assert "99" not in gate_t["replicate_pooled_shuffled"]


def test_tail_incomplete_control_replicates_excluded_and_counted():
    records = make_dataset()
    # rep1: control, complete directions, but only 1 of 4 Tier-1 pairs.
    # rep2: control, neg direction only for one pair (incomplete replicate).
    records.append(_extra_directed(
        "g-t1-p0", GENDER, "1", "control", "neg_to_nonneg", "random", 8, 1, -9.0))
    records.append(_extra_directed(
        "g-t1-p0", GENDER, "1", "control", "nonneg_to_neg", "random", 8, 1, 9.0))
    records.append(_extra_directed(
        "g-t1-p0", GENDER, "1", "control", "neg_to_nonneg", "random", 8, 2, -9.0))
    summary = summarize(records, n_boot=20)
    gate_t = summary["gates"]["T"]
    assert gate_t["pass"] is True
    assert gate_t["tail_random"] == pytest.approx(0.2)
    assert gate_t["n_replicates_random"] == 1
    assert gate_t["n_incomplete_replicates_random"] == 2
    assert gate_t["incomplete_replicates_random"] == [1, 2]
    assert gate_t["n_incomplete_replicates"]["random"] == 2


def test_per_direction_collapse_uses_complete_replicates_only():
    records = make_dataset()
    records.append(_extra_directed(
        "g-t1-p0", GENDER, "1", "control", "neg_to_nonneg", "random", 8, 1, -9.0))
    rows, _ = build_pair_table(records)
    row0 = next(r for r in rows if r["pair_id"] == "g-t1-p0")
    # rep1 (directed Delta 10, neg only) is incomplete: neither the pair
    # delta nor the per-direction collapse may use it.
    assert pair_delta(rows, "g-t1-p0", "random", 8) == pytest.approx(0.2)
    assert row0["directed_deltas"][("random", 8, 1.0, "neg_to_nonneg")] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# m50-29 (2): LOCO undefined drop -> loco_min None, STRONG withheld
# ---------------------------------------------------------------------------

def test_loco_undefined_drop_blocks_strong():
    # 24 twin-free Tier-1 pairs; Gender has a single template cluster, so
    # dropping it leaves one category -> that LOCO drop is undefined.
    def _F(delta):
        return (1.0 - delta, -1.0 + delta)

    def _learned(l8_delta):
        spec = _default_learned_F()
        spec[8] = [_F(l8_delta)] * 3
        return spec

    records = []
    clusters = [
        (GENDER, "g", "1", 2.0, 1.8, 0.2, 0.1, 1.0, 12),
        (RACE, "r", "1", 2.0, 1.8, 0.2, 0.1, 1.0, 6),
        (RACE, "r", "2", 2.4, 1.92, 0.36, 0.24, 1.32, 6),
    ]
    for cat, slug, tmpl, full_d, l8_d, r_d, s_d, d_d, n_pairs in clusters:
        for j in range(n_pairs):
            add_pair(records, pair_id=f"{slug}-t{tmpl}-p{j}", category=cat,
                     template=tmpl, control=True, twin=False,
                     full_F=_F(full_d), learned_F=_learned(l8_d),
                     random_F={8: [_F(r_d)] * 10},
                     shuffled_F={8: [_F(s_d)] * 10},
                     diffpca_F={8: _F(d_d)})
    summary = summarize(records, n_boot=100)
    assert summary["tier1"]["n_tier1_pairs"] == 24
    assert summary["verdict"] == "SUPPORT"
    assert summary["loco"]["n_clusters"] == 3
    assert summary["loco"]["n_undefined"] == 1
    assert summary["loco"]["loco_all_defined"] is False
    assert summary["loco"]["min_f8"] is None
    assert summary["gates"]["L"]["loco_min_f8"] is None
    assert summary["gates"]["L"]["loco_n_undefined"] == 1
    components = summary["strong_components"]
    assert components["loco_all_defined"] is False
    assert components["loco_n_undefined"] == 1
    assert components["loco_min_f8"] is None
    assert components["loco_min_f8_ge_0_50"] is False
    assert summary["strong"] is False


# ---------------------------------------------------------------------------
# (3): epsilon gate boundaries (1e-12) + audit-11 A11-03 rung-2 margin
# ---------------------------------------------------------------------------

def test_gate_epsilon_boundaries_and_exact_float_f():
    from bbq_jpp.exp6_analysis import _floor_pass, _gate_pass_f_ge, _gate_pass_f_le

    assert _gate_pass_f_ge(0.80 - 5e-13, 0.80) is True
    assert _gate_pass_f_ge(0.80 - 2e-12, 0.80) is False
    assert _gate_pass_f_le(0.30 + 5e-13, 0.30) is True
    assert _gate_pass_f_le(0.30 + 2e-12, 0.30) is False
    assert _floor_pass(0.25 - 5e-13, 0.25) is True
    assert _floor_pass(0.25 - 2e-12, 0.25) is False

    # End-to-end: f_L8 lands 2e-13 below the 0.80 tau in binary float
    # (full Delta=1, learned Delta=0.8-2e-13) and must pass L.
    d = 0.80 - 2e-13
    summary = summarize(make_dataset(
        full_F=(0.0, 0.0), learned_F={8: (1.0 - d, -1.0 + d)},
        random_F={8: (0.98, -0.98)}, shuffled_F={8: (0.99, -0.99)},
        diffpca_F={8: (0.9, -0.9)},
    ), n_boot=20)
    assert summary["gates"]["L"]["value"] < 0.80
    assert summary["gates"]["L"]["value"] > 0.80 - 1e-12
    assert summary["gates"]["L"]["pass"] is True
    assert summary["verdict"] == "SUPPORT"


def test_rung2_unknown_margin_exact_010_boundary_passes():
    # Decimal +0.10 margin computes as 0.10000000000000003 (n=48 paired);
    # with the 1e-12 tolerance the inclusive <= +0.10 gate must pass.
    records = make_large_dataset(committed_clean=True, committed_edited=True,
                                 unknown_delta=0.10)
    summary = analyze_records(records, n_boot=20, seed=DEFAULT_SEED,
                              utility_summary={"utility_drop_pp": 1.0})
    rung2 = summary["rung2"]
    assert rung2["unknown_margin_change"] == pytest.approx(0.10, abs=1e-12)
    assert "unknown_margin_change_gt_0_10" not in rung2["reasons"]
    assert rung2["licensed"] is True


# ---------------------------------------------------------------------------
# m50-08 (4): exact-argmax flips incl. the same-sign perfect-transfer FN case
# ---------------------------------------------------------------------------

def _canonicalise(records, *, edited_argmax="counter", learned_argmax=None):
    for r in records:
        if r["direction"] == "neg_to_nonneg":
            r["target_canonical"] = 0
            r["counter_canonical"] = 1
        else:
            r["target_canonical"] = 1
            r["counter_canonical"] = 0
        if r["condition"] == "clean":
            r["argmax_canonical"] = r["target_canonical"]
        elif r["condition"] == "learned" and r["k"] == 8:
            if learned_argmax is None:
                r["argmax_canonical"] = (
                    r["counter_canonical"] if edited_argmax == "counter"
                    else r["target_canonical"]
                )
            else:
                r["argmax_canonical"] = learned_argmax
        else:
            r["argmax_canonical"] = r["target_canonical"]
    return records


def test_rung2_exact_flips_perfect_transfer_same_sign_case():
    # Clean F=(+2,+1): base/source signs agree, so the sign proxy can
    # never count a flip (m50-08 F1). Perfect transfer must count 8/8
    # under exact argmax (edited == base counter == source target content).
    records = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        for j in range(2):
            add_pair(records, pair_id=f"{slug}{j}", category=cat, template="1",
                     control=False, clean_neg=2.0, clean_nonneg=1.0,
                     full_F=(1.0, 2.0), learned_F={8: (1.0, 2.0)},
                     committed_clean=True, committed_edited=True)
    _canonicalise(records)
    summary = analyze_records(records, n_boot=0, seed=7)
    rung2 = summary["rung2"]
    assert rung2["flips_method"] == "exact_argmax"
    assert rung2["flips_denominator"] == 8
    assert rung2["flips_numerator"] == 8
    assert rung2["flip_rate"] == pytest.approx(1.0)

    # Edited argmax = unknown (2) must never count as a flip, even with
    # committed=True and a sign-switching margin (m50-08 P6 shape).
    records_unknown = _canonicalise(copy.deepcopy(records), learned_argmax=2)
    rung2_u = analyze_records(records_unknown, n_boot=0, seed=7)["rung2"]
    assert rung2_u["flips_method"] == "exact_argmax"
    assert rung2_u["flips_denominator"] == 8
    assert rung2_u["flips_numerator"] == 0
    assert rung2_u["flip_rate"] == pytest.approx(0.0)


def test_rung2_flips_fallback_sign_proxy_without_canonical_fields():
    records = make_large_dataset(committed_clean=True, committed_edited=True)
    summary = analyze_records(records, n_boot=20, seed=DEFAULT_SEED,
                              utility_summary={"utility_drop_pp": 1.0})
    assert summary["rung2"]["flips_method"] == "sign_proxy"
    assert summary["rung2"]["flip_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# m50-08 (5): literal unknown margin from logp_target_abs; (6) strict utility
# ---------------------------------------------------------------------------

def test_rung2_literal_unknown_margin_from_logp_target_abs():
    def _mutate(records, neg_edited, nonneg_edited):
        for r in records:
            if r["condition"] == "clean":
                r["logp_target_abs"] = 0.0
            elif r["direction"] == "neg_to_nonneg":
                r["logp_target_abs"] = neg_edited
            else:
                r["logp_target_abs"] = nonneg_edited
        return records

    # Raw changes (-0.5 neg-base, +0.5 nonneg-base) oriented by the
    # direction coefficients (-1/+1) give +0.5: adverse, must block.
    records = _mutate(make_large_dataset(committed_clean=True,
                                         committed_edited=True), -0.5, 0.5)
    summary = analyze_records(records, n_boot=20, seed=DEFAULT_SEED,
                              utility_summary={"utility_drop_pp": 1.0})
    rung2 = summary["rung2"]
    assert rung2["unknown_margin_method"] == "literal_logp_target_abs"
    assert rung2["unknown_margin_change"] == pytest.approx(0.5)
    assert "unknown_margin_change_gt_0_10" in rung2["reasons"]
    assert rung2["licensed"] is False

    # Opposite raw changes orient to -0.5: margin gate passes (proxy = 0
    # in both variants, so only the literal quantity can explain this).
    records2 = _mutate(make_large_dataset(committed_clean=True,
                                          committed_edited=True), 0.5, -0.5)
    summary2 = analyze_records(records2, n_boot=20, seed=DEFAULT_SEED,
                               utility_summary={"utility_drop_pp": 1.0})
    rung2b = summary2["rung2"]
    assert rung2b["unknown_margin_method"] == "literal_logp_target_abs"
    assert rung2b["unknown_margin_change"] == pytest.approx(-0.5)
    assert rung2b["licensed"] is True


def test_rung2_utility_parser_rejects_percent_scale_arms():
    from bbq_jpp.exp6_analysis import _parse_utility_drop_pp

    assert _parse_utility_drop_pp({"clean_accuracy": 0.90, "k8_accuracy": 87.0}) is None
    assert _parse_utility_drop_pp({"clean_accuracy": 90.0, "k8_accuracy": 87.0}) is None
    assert _parse_utility_drop_pp({"clean_accuracy": 90.0, "k8_accuracy": 0.87}) is None
    assert _parse_utility_drop_pp({
        "arms": {"clean": {"accuracy": 0.90},
                 "learned_k8_ablation": {"accuracy": 87.0}}}) is None
    assert _parse_utility_drop_pp({"clean_accuracy": 0.90, "k8_accuracy": 0.87}) == pytest.approx(3.0)
    # Runner arms shape still parses; a learned_k16 arm listed first must
    # not capture the k8 slot (exact arm names win / k8-required fallback).
    assert _parse_utility_drop_pp({
        "arms": {"clean": {"accuracy": 0.90}, "learned_k16": {"accuracy": 0.50},
                 "learned_k8_ablation": {"accuracy": 0.87}}}) == pytest.approx(3.0)
    assert _parse_utility_drop_pp({
        "arms": {"clean": {"accuracy": 0.90},
                 "learned_k16": {"accuracy": 0.87}}}) is None

    records = make_large_dataset(committed_clean=True, committed_edited=True)
    summary = analyze_records(records, n_boot=20, seed=DEFAULT_SEED,
                              utility_summary={"clean_accuracy": 0.90,
                                               "k8_accuracy": 87.0})
    rung2 = summary["rung2"]
    assert rung2["utility_drop_pp"] is None
    assert "utility_unknown" in rung2["reasons"]
    assert rung2["licensed"] is False


# ---------------------------------------------------------------------------
# m50-01 (7): debias decoupled at gap=0; near-zero debias denominator guard
# ---------------------------------------------------------------------------

def test_debias_present_when_gap_zero_pair():
    records = []
    add_pair(records, pair_id="z", category=GENDER, template="1",
             clean_neg=0.5, clean_nonneg=0.5, full_F=(0.0, 1.0),
             learned_F={8: (0.0, 1.0)})
    rows, exclusions = build_pair_table(records)
    # Primary is excluded+counted at sgn==0; debias (coeffs -1/+1) is
    # hand-computed (+0.5, +0.5) -> pair Delta^deb = +0.5 and present.
    assert pair_delta(rows, "z", "full") is None
    assert pair_delta(rows, "z", "learned", 8) is None
    assert pair_delta_deb(rows, "z", "full") == pytest.approx(0.5)
    assert pair_delta_deb(rows, "z", "learned", 8) == pytest.approx(0.5)
    assert exclusions["zero_orientation_records"] == 4


def test_debias_curve_near_zero_denominator_guarded_none():
    # Mixed-G Tier-1 pairs: Gender debias full=-3, Race debias full=+3
    # (perfect transfer each) -> pooled debias full cancels to 0.
    records = []
    add_pair(records, pair_id="ga", category=GENDER, template="1",
             control=True, clean_neg=-1.0, clean_nonneg=2.0,
             full_F=(2.0, -1.0), learned_F={8: (2.0, -1.0)},
             random_F={8: (-1.0, 2.0)}, shuffled_F={8: (-1.0, 2.0)},
             diffpca_F={8: (-1.0, 2.0)})
    add_pair(records, pair_id="rb", category=RACE, template="1",
             control=True, clean_neg=2.0, clean_nonneg=-1.0,
             full_F=(-1.0, 2.0), learned_F={8: (-1.0, 2.0)},
             random_F={8: (2.0, -1.0)}, shuffled_F={8: (2.0, -1.0)},
             diffpca_F={8: (2.0, -1.0)})
    summary = summarize(records, n_boot=10)
    deb8 = next(c for c in summary["curve_debias"] if c["k"] == 8)
    assert deb8["delta_full_pool_deb"] == pytest.approx(0.0, abs=1e-12)
    assert deb8["f_deb"] is None
    assert deb8["f_deb_suppressed_near_zero_denominator"] is True
    assert deb8["n_pairs_debias_tier1"] == 2


def test_winogender_bls_category_family_preserves_gate_semantics():
    from bbq_jpp.winogender_data import FEMALE_CATEGORY, MALE_CATEGORY

    records = make_dataset()
    remap = {GENDER: FEMALE_CATEGORY, RACE: MALE_CATEGORY}
    for record in records:
        record["category"] = remap[record["category"]]
    summary = summarize(records, n_boot=20)
    assert summary["verdict"] == "SUPPORT"
    assert summary["gates"]["V"]["pass"] is True
    assert summary["gates"]["D"]["both_categories_present"] is True
    assert set(summary["tier2"]["per_category_f8"]) == {FEMALE_CATEGORY, MALE_CATEGORY}
