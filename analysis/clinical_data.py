"""Patient-level joins for the clinical analyses."""
from pathlib import Path
import pandas as pd
from pipeline.data import patient_ids


def read_clinical(path):
    sep = "," if Path(path).suffix.lower() == ".csv" else "\t"
    frame = pd.read_csv(path, sep=sep, comment="#", dtype=str)
    if "sample_id" not in frame:
        frame = frame.rename(columns={"PATIENT_ID": "sample_id", "sample": "sample_id"})
    if list(frame).count("sample_id") != 1:
        raise ValueError("Expected one patient identifier column")
    return frame


def align_patients(records, labels):
    records = records.copy()
    records["sample_id"] = patient_ids(records.sample_id)
    labels = labels.copy()
    labels.index = pd.Index(patient_ids(labels.index), name="sample_id")
    if not labels.isin([0, 1]).all():
        raise ValueError("Require C1/C2 reference labels")
    joined = records.drop(columns=["label"], errors="ignore").merge(
        labels.rename("label"), left_on="sample_id", right_index=True, validate="one_to_one")
    if joined.empty:
        raise ValueError("No matched clinical and reference identifiers")
    return joined
