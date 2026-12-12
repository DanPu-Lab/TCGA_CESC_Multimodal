"""Regression checks for paired AUROC estimation and Figure 2f reporting."""
import sys

import numpy as np
import pandas as pd
import pytest

from analysis.compare_auroc import (NAMES, PAIRS, comparisons, display_difference,
                                    main, read_comparisons, significance)
from pipeline.metrics import paired_auc_bootstrap


def write_inputs(directory):
    for i, name in enumerate(NAMES):
        frame = pd.DataFrame({
            "sample_id": [f"TCGA-AB-{j:04d}-01" for j in range(8)],
            "true": [0, 0, 0, 1, 1, 1, 1, 1],
            "pred_prob_C2": np.roll([.1, .2, .5, .5, .3, .6, .8, .7], i),
        })
        frame.sample(frac=1, random_state=i).to_csv(directory / f"{name}_predictions.csv",
                                                   index=False)


def test_panel_rounding_only():
    assert display_difference(.83336, .70004) == .1334
    assert display_difference(.70004, .83336) == -.1334
    assert display_difference(.4, .4) == 0


@pytest.mark.parametrize("p,label", [(1, "ns"), (.05, "ns"), (.01, "*"), (.001, "**"),
                                      (1 / 1001, "***"), (.9, "ns")])
def test_stars_use_unrounded_two_sided_p(p, label):
    assert significance(p) == label


def test_paired_inference_and_archive(tmp_path, monkeypatch):
    write_inputs(tmp_path)
    table = comparisons(tmp_path, 100, 31)
    assert list(zip(table.model, table.baseline)) == PAIRS
    for r in table.itertuples():
        assert (r.n_C1, r.n_C2, r.n_patients, r.seed) == (3, 5, 8, 31)
        assert r.difference == r.auroc_model - r.auroc_baseline
        assert r.display_difference == display_difference(r.auroc_model, r.auroc_baseline)
        assert r.p_two_sided == (1 + r.n_extreme) / 101
        assert r.significance == significance(r.p_two_sided)
    assert (table.difference != table.display_difference).any()
    csv = tmp_path / "paired_auroc_comparisons.csv"
    table.to_csv(csv, index=False)
    pd.testing.assert_frame_equal(read_comparisons(csv), table)
    original = csv.read_bytes()
    monkeypatch.setattr(sys, "argv", ["compare_auroc.py", str(tmp_path), "--replot"])
    main()
    assert csv.read_bytes() == original
    assert csv.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    older = table.drop(columns=["display_difference", "significance"])
    older.to_csv(csv, index=False)
    assert read_comparisons(csv).display_difference.tolist() == table.difference.tolist()
    older.loc[0, "ci_low"] = np.nan
    older.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="interval"):
        read_comparisons(csv)


def test_invalid_pairing_fails_before_bootstrap(tmp_path):
    write_inputs(tmp_path)
    f = tmp_path / "gene_predictions.csv"
    df = pd.read_csv(f)
    df.assign(true=1-df.true).to_csv(f, index=False)
    with pytest.raises(ValueError, match="labels disagree"):
        comparisons(tmp_path, 100, 31)
    df.drop(columns="sample_id").to_csv(f, index=False)
    with pytest.raises(ValueError, match="sample_id"):
        comparisons(tmp_path, 100, 31)
    df.loc[0, "sample_id"] = df.loc[1, "sample_id"][:12] + "-02"
    df.to_csv(f, index=False)
    with pytest.raises(ValueError, match="Duplicated patient"):
        comparisons(tmp_path, 100, 31)


def test_identical_predictions_have_no_significance():
    labels = [0, 0, 1, 1]
    scores = [.3, .6, .5, .8]
    result = paired_auc_bootstrap(labels, scores, scores, 100, 21)
    assert result["difference"] == result["ci_low"] == result["ci_high"] == 0
    assert result["p_two_sided"] == 1


def test_bootstrap_matches_direct_pair_counts_including_ties():
    # Independent AUROC reference: count concordances and half-credit ties.
    rng = np.random.default_rng(44)
    scores = rng.integers(0, 10, size=(4, 52))
    a, b = scores[3], scores[0]
    labels = np.repeat([0, 1], [14, 38])
    n = 1000
    result = paired_auc_bootstrap(labels, a / 10, b / 10, n, 123)

    def difference_units(negative, positive):
        def units(values):
            pairs = values[positive, None] - values[negative]
            return 2 * (pairs > 0).sum() + (pairs == 0).sum()
        return units(a) - units(b)

    neg, pos = np.arange(14), np.arange(14, 52)
    observed = difference_units(neg, pos)
    rng = np.random.default_rng(123)
    draws = np.array([difference_units(rng.choice(neg, 14), rng.choice(pos, 38))
                      for _ in range(n)])
    assert np.any(np.abs(draws - observed) == abs(observed))
    extremes = np.count_nonzero(np.abs(draws - observed) >= abs(observed))
    assert result["n_extreme"] == extremes
    assert result["p_two_sided"] == (1 + extremes) / (1 + n)
    assert result["difference"] == pytest.approx(observed / (2 * 14 * 38))
    np.testing.assert_allclose([result["ci_low"], result["ci_high"]],
                               np.percentile(draws, [2.5, 97.5]) / (2 * 14 * 38))
