"""Baseline characteristics of the matched survival cohort (Table S2)."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

import config
from analysis.clinical_data import read_clinical
from analysis.survival_analysis import survival_rows
from pipeline.data import read_labels


HISTOLOGY = {
    "squamous": "Squamous", "squamous cell carcinoma": "Squamous",
    "cervical squamous cell carcinoma": "Squamous",
    "non-squamous": "Non-squamous", "non-squamous carcinoma": "Non-squamous",
    "adenocarcinoma": "Non-squamous", "endocervical adenocarcinoma": "Non-squamous",
    "adenosquamous carcinoma": "Non-squamous",
}
STAGE = {key: f"Stage {stage}" for stage in ("I", "II", "III", "IV")
         for key in (stage.lower(), f"stage {stage.lower()}")}
RADIATION = {"yes": "Yes", "no": "No"}


def summarise(cohort):
    total = cohort.label.value_counts().reindex([0, 1], fill_value=0)
    if (total == 0).any():
        raise ValueError("Both reference subtypes are required")
    rows = []
    age = pd.to_numeric(cohort.age, errors="coerce")
    ages = [age[cohort.label == i].dropna() for i in (0, 1)]
    if not all(len(x) and np.isfinite(x).all() for x in ages):
        raise ValueError("Require finite age observations for both subtypes")
    p = mannwhitneyu(*ages, alternative="two-sided").pvalue
    row = {"feature": "age", "category": "median (IQR)", "test": "Mann-Whitney U", "p": p}
    for i, values in enumerate(ages, 1):
        lo, med, hi = values.quantile([.25, .5, .75])
        row[f"C{i}"] = f"{med:.1f} ({lo:.1f}-{hi:.1f})"
        row[f"C{i}_n"] = len(values)
    rows.append(row)

    for field, mapping in (("histology", HISTOLOGY), ("stage", STAGE), ("radiation", RADIATION)):
        raw = cohort[field].astype("string").str.strip().str.lower()
        raw = raw.mask(raw.isin(["", "unknown", "not available", "not reported"]))
        if (raw.notna() & ~raw.isin(mapping)).any():
            raise ValueError(f"Review unmapped {field} categories before analysis")
        categories = raw.map(mapping).fillna("Unknown")
        counts = pd.crosstab(cohort.label, categories).reindex([0, 1], fill_value=0)
        known = counts.drop(columns="Unknown", errors="ignore")
        yates = field == "radiation"
        p = None
        if known.shape[1] > 1 and (known.sum(axis=1) > 0).all():
            p = chi2_contingency(known.to_numpy(), correction=yates).pvalue
        for category in [*dict.fromkeys(mapping.values()), "Unknown"]:
            if category not in counts:
                continue
            row = {"feature": field, "category": category,
                   "test": "Chi-square with Yates correction" if yates else "Pearson chi-square",
                   "p": p if category != "Unknown" else None}
            for label in (0, 1):
                n = counts.at[label, category]
                row[f"C{label+1}_n"] = n
                row[f"C{label+1}"] = f"{n} ({100 * n / total[label]:.1f}%)"
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clinical", help="Patient-level CSV with survival and baseline attributes")
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = read_clinical(args.clinical)
    if not {"age", "histology", "stage", "radiation"} <= set(records):
        parser.error("Include age, histology, stage and radiation in the survival input")
    cohort, _ = survival_rows(records, read_labels(args.data_dir))
    results = summarise(cohort)
    args.output.mkdir(parents=True, exist_ok=False)
    results.to_csv(args.output / "baseline_characteristics.csv", index=False)


if __name__ == "__main__":
    main()
