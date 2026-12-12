import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from analysis.baseline_characteristics import summarise
from analysis.clinical_data import read_clinical
from analysis.survival_analysis import bootstrap_survival, survival_rows
from analysis.treatment_analysis import response_table


def test_repeated_patient_and_aliquot_are_not_independent_outcomes(tmp_path):
    source = tmp_path / "timeline.txt"
    source.write_text("PATIENT_ID\tMEASURE_OF_RESPONSE\n"
                      "TCGA-XX-0001\tSD\ntcga-xx-0001-01A\tSD\nTCGA-XX-0002\tCR\n")
    records = read_clinical(source).rename(columns={"MEASURE_OF_RESPONSE": "response"})
    labels = pd.Series([0, 1], index=["TCGA-XX-0001", "TCGA-XX-0002"])
    with pytest.raises(ValueError, match="per patient"):
        response_table(records, labels)
    counts, _ = response_table(records.iloc[1:], labels)
    assert counts.loc[0, "SD"] == counts.loc[1, "CR"] == 1


def test_survival_bootstrap_resamples_within_subtype():
    table = pd.DataFrame({"sample_id": list("abcdef"), "OS.time": [2, 2400, 80, 2300, 0, 17],
                          "OS": [1, 0, 1, 0, 0, 2]})
    labels = pd.Series([0, 0, 1, 1, 1, 0], index=list("abcdef"))
    included, dropped = survival_rows(table, labels)
    assert dropped.sample_id.tolist() == ["e", "f"]
    groups = [included[included.label == i] for i in (0, 1)]
    result = bootstrap_survival(groups, 12, 123)
    pd.testing.assert_frame_equal(result, bootstrap_survival(groups, 12, 123))
    assert result.shape == (12, 3)
    assert result.isna().any().any()
    assert result.dropna().abs().max().max() <= 1


def test_portal_survival_units_status_and_invalid_records():
    labels = pd.Series([0, 1, 1, 0], index=list("abcd"))
    table = pd.DataFrame({"sample_id": list("abcd"), "OS_MONTHS": [12, 60, 0, 18],
                          "OS_STATUS": ["0:LIVING", "1:DECEASED", "0:LIVING", "Unknown"]})
    kept, dropped = survival_rows(table, labels)
    assert kept.OS.tolist() == [0, 1]
    np.testing.assert_allclose(kept["OS.time"], [365.25, 5 * 365.25])
    assert dropped.sample_id.tolist() == ["c", "d"]


def test_baseline_excludes_missing_and_only_corrects_radiation():
    cohort = pd.DataFrame({
        "label": [0]*5 + [1]*5, "age": np.arange(40, 50),
        "stage": ["I", "II", "II", "III", None] * 2,
        "histology": ["squamous"]*3 + ["adenocarcinoma", "adenosquamous carcinoma"]
                     + ["squamous"] + ["adenocarcinoma"]*4,
        "radiation": ["Yes"]*3 + ["No", "Unknown", "Yes"] + ["No"]*4,
    })
    summary = summarise(cohort).set_index(["feature", "category"])
    table = [[3, 1], [1, 4]]
    assert summary.at[("radiation", "Yes"), "p"] == pytest.approx(
        chi2_contingency(table, correction=True).pvalue)
    assert summary.at[("histology", "Squamous"), "p"] == pytest.approx(
        chi2_contingency([[3, 2], [1, 4]], correction=False).pvalue)
    assert summary.at[("radiation", "Unknown"), "C1_n"] == 1
    assert summary.at[("age", "median (IQR)"), "C2"] == "47.0 (46.0-48.0)"
    with pytest.raises(ValueError, match="unmapped"):
        summarise(cohort.assign(radiation="Yes|No"))
