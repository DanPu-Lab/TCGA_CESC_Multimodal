"""Compare fusion and unimodal AUROCs on the same patients (Figure 2f)."""
import argparse
from decimal import Decimal
from math import isfinite
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.data import patient_ids
from pipeline.metrics import align_prediction_tables, paired_auc_bootstrap


NAMES = {"image": "CIS-AtN", "gene": "CIS-GnE",
         "late_fusion": "CIS-LDF", "early_fusion": "CIS-EFF"}
PAIRS = [(m, b) for m in ("late_fusion", "early_fusion") for b in ("image", "gene")]


def display_difference(model_auc, baseline_auc):
    """Subtract the four-decimal table entries for display only."""
    return float(Decimal(f"{model_auc:.4f}") - Decimal(f"{baseline_auc:.4f}"))


def significance(p):
    if not 0 <= p <= 1:
        raise ValueError("Expected a two-sided P value between zero and one")
    return "*" * sum(p < cutoff for cutoff in (.05, .01, .001)) or "ns"


def load_predictions(directory):
    frames = {}
    for name in NAMES:
        path = directory / f"{name}_predictions.csv"
        frame = pd.read_csv(path, dtype={"sample_id": str}, float_precision="round_trip")
        if "sample_id" not in frame:
            raise ValueError(f"{path.name} requires sample_id for patient pairing")
        frame["sample_id"] = patient_ids(frame.sample_id)
        # Use a common order so each seed draws the same patients for every contrast.
        frames[name] = frame.sort_values("sample_id").reset_index(drop=True)
    return frames


def comparisons(directory, n_resamples, seed):
    frames = load_predictions(directory)
    paired = {(m, b): align_prediction_tables(frames[m], frames[b]) for m, b in PAIRS}
    rows = []
    for (model, baseline), arrays in paired.items():
        stats = paired_auc_bootstrap(*arrays, n_resamples=n_resamples, seed=seed)
        shown = display_difference(stats["auroc_model"], stats["auroc_baseline"])
        rows.append({"model": model, "baseline": baseline, **stats,
                     "display_difference": shown,
                     "significance": significance(stats["p_two_sided"])})
    table = pd.DataFrame(rows)
    table["multiplicity"] = "four predeclared comparisons; unadjusted P values"
    return table


def read_comparisons(csv):
    """Read an archived export without substituting a new test or significance label."""
    table = pd.read_csv(csv, float_precision="round_trip")
    required = {"model", "baseline", "difference", "ci_low", "ci_high", "p_two_sided"}
    if not required.issubset(table) or list(zip(table.model, table.baseline)) != PAIRS:
        raise ValueError("Expected four ordered AUROC contrasts, intervals and two-sided P values")
    if "display_difference" not in table:
        # Older comparison exports contain only unrounded differences.
        table["display_difference"] = table["difference"]
    for row in table.itertuples():
        values = (row.difference, row.display_difference, row.ci_low, row.ci_high)
        if not all(isfinite(x) and -1 <= x <= 1 for x in values) or row.ci_low > row.ci_high:
            raise ValueError("Invalid AUROC difference or confidence interval")
        if abs(row.difference - row.display_difference) > .0001000001:
            raise ValueError("Displayed difference exceeds the four-decimal rounding tolerance")
    table["significance"] = table.p_two_sided.map(significance)
    return table


def plot_comparisons(table, output):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    labels = []
    for i, row in enumerate(table.itertuples()):
        delta = row.display_difference
        ax.bar(i, delta, width=.64, color="#57665C")
        ax.vlines(i, row.ci_low, row.ci_high, color="black")
        ax.hlines([row.ci_low, row.ci_high], i-.06, i+.06, color="black")
        ax.annotate(row.significance, (i, max(row.ci_high, delta, 0)),
                    xytext=(0, 4), textcoords="offset points", ha="center")
        labels.append(f"{delta:.4f}\n{NAMES[row.model]} vs {NAMES[row.baseline]}")
    ax.axhline(0, color="black", linewidth=1)
    ax.margins(y=.18)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylabel("AUROC difference (95% CI)")
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_directory", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--plot", action="store_true", help="Also save the comparison plot")
    parser.add_argument("--replot", action="store_true",
                        help="Render the saved paired_auroc_comparisons.csv without rerunning inference")
    args = parser.parse_args()
    csv = args.prediction_directory / "paired_auroc_comparisons.csv"
    if args.replot:
        table = read_comparisons(csv)
    else:
        table = comparisons(args.prediction_directory, args.bootstrap, args.seed)
        table.to_csv(csv, index=False)
    if args.plot or args.replot:
        plot_comparisons(table, csv.with_suffix(".pdf"))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
