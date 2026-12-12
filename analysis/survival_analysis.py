"""Overall-survival associations of reference C1/C2 annotations, not model predictions."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import config
from pipeline.data import read_labels
from analysis.clinical_data import align_patients, read_clinical


YEARS = (1, 3, 5)


def bootstrap_survival(groups, resamples, seed):
    """Resample patients within subtype for C2 minus C1 survival differences."""
    if resamples < 1:
        raise ValueError("The number of bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)
    times = np.asarray(YEARS) * 365.25
    draws = np.full((resamples, len(times)), np.nan)
    for i in range(resamples):
        probabilities = []
        for group in groups:
            sample = group.iloc[rng.integers(len(group), size=len(group))]
            km = KaplanMeierFitter().fit(sample["OS.time"], sample.OS)
            estimate = np.asarray(km.predict(times), dtype=float).copy()
            estimate[times > sample["OS.time"].max()] = np.nan
            probabilities.append(estimate)
        draws[i] = probabilities[1] - probabilities[0]
    return pd.DataFrame(draws, columns=[f"delta_{year}yr" for year in YEARS])


def survival_rows(table, labels):
    if not {"OS.time", "OS"} <= set(table) and {"OS_STATUS", "OS_MONTHS"} <= set(table):
        status = table.OS_STATUS.astype("string").str.strip().str.upper()
        table = table.assign(**{
            "OS": status.map({"0:LIVING": 0, "1:DECEASED": 1, "0": 0, "1": 1}),
            "OS.time": pd.to_numeric(table.OS_MONTHS, errors="coerce") * (365.25 / 12),
        })
    if not {"sample_id", "OS.time", "OS"} <= set(table):
        raise ValueError("Require OS.time (days) and OS (0/1), or OS_MONTHS and OS_STATUS")
    table = align_patients(table, labels)
    for column in ["OS.time", "OS"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    valid = np.isfinite(table["OS.time"]) & (table["OS.time"] > 0) & table.OS.isin([0, 1])
    return table.loc[valid].copy(), table.loc[~valid].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survival", help="CSV: sample_id,OS.time (days),OS (0/1); one row per patient")
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    included, excluded = survival_rows(read_clinical(args.survival), read_labels(args.data_dir))
    groups = [included.loc[included.label == label] for label in [0, 1]]
    if any(g.empty for g in groups):
        raise ValueError("Both reference subtypes are required")
    logrank = logrank_test(groups[0]["OS.time"], groups[1]["OS.time"], groups[0].OS, groups[1].OS)
    cox = CoxPHFitter().fit(included[["OS.time", "OS", "label"]], duration_col="OS.time", event_col="OS")
    lower, upper = np.exp(cox.confidence_intervals_.loc["label"])
    result = {"n": len(included), "C1": len(groups[0]), "C2": len(groups[1]),
              "logrank_p_two_sided": float(logrank.p_value),
              "HR_C2_vs_C1": float(cox.hazard_ratios_["label"]),
              "HR_ci_low": float(lower), "HR_ci_high": float(upper),
              "label_source": "pre_existing_reference_subtypes", "time_unit": "days"}
    args.output.mkdir(parents=True, exist_ok=False)
    for label, group in enumerate(groups):
        km = KaplanMeierFitter().fit(group["OS.time"]/365.25, group.OS, label=f"C{label+1}")
        for year in YEARS:
            supported = group["OS.time"].max() >= year * 365.25
            result[f"C{label+1}_{year}yr_probability"] = float(km.predict(year)) if supported else None
        km.survival_function_.to_csv(args.output / f"C{label+1}_kaplan_meier.csv")
        km.confidence_interval_.to_csv(args.output / f"C{label+1}_survival_ci.csv")
        km.event_table.to_csv(args.output / f"C{label+1}_event_table.csv")
    draws = bootstrap_survival(groups, args.bootstrap, args.seed)
    draws.to_csv(args.output / "bootstrap_survival_differences.csv", index=False)
    result["bootstrap"] = {"resamples": args.bootstrap, "seed": args.seed,
                           "contrast": "C2 minus C1 survival probability"}
    for year in YEARS:
        first, second = (result[f"C{i}_{year}yr_probability"] for i in (1, 2))
        valid = draws[f"delta_{year}yr"].dropna()
        result["bootstrap"][f"{year}yr"] = {
            "difference": None if first is None or second is None else second - first,
            "valid_draws": len(valid),
            "percentile_ci_95": valid.quantile([.025, .975]).tolist() if len(valid) >= 2 else None,
        }
    included.to_csv(args.output / "included_survival_patients.csv", index=False)
    excluded.to_csv(args.output / "excluded_survival_patients.csv", index=False)
    (args.output / "survival_statistics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
