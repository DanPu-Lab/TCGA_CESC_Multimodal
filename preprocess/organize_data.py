"""Validate a curated patient manifest; never infer labels from missing suffixes."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import pandas as pd
import config
from pipeline.data import patient_ids


def extract_label(folder_name):
    if folder_name.endswith("-C1"):
        return 0
    if folder_name.endswith("-C2"):
        return 1
    raise ValueError(f"No explicit C1/C2 annotation: {folder_name}")


def reference_labels(frame, source):
    """Match eligible TCGA participants to the Xena immune annotation table."""
    annotations = pd.read_csv(source, sep="\t", dtype=str)
    field = "Subtype_Immune_Model_Based"
    if not {"sample", field} <= set(annotations):
        raise ValueError("Expected Xena columns sample and Subtype_Immune_Model_Based")
    participant = patient_ids(frame.sample_id)
    keys = annotations["sample"].str.strip().str.upper().str.extract(
        r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-|$)", expand=False)
    subtype = annotations[field].str.strip().str.extract(
        r"(?:^|\(Immune )(C[1-6])\)?$", expand=False)
    calls = pd.DataFrame({"id": keys, "subtype": subtype})
    calls = calls.loc[keys.isin(participant)].drop_duplicates()
    if calls.id.duplicated().any():
        raise ValueError("Conflicting immune annotations for a TCGA participant")
    labels = participant.map(calls.set_index("id").subtype).map({"C1": 0, "C2": 1})
    if labels.isna().any():
        raise ValueError("Every selected participant must have a matched C1 or C2 annotation")
    if "label" in frame and not frame.label.eq(labels).all():
        raise ValueError("Patient manifest and Xena immune labels disagree")
    return labels.astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                        help="CSV: sample_id,label,rna_path,wsi_path; one selected primary diagnostic WSI per patient")
    parser.add_argument("--xena", help="Optional Xena immune subtype TSV to assign or verify labels")
    args = parser.parse_args()
    frame = pd.read_csv(args.manifest, dtype={"sample_id": str})
    if args.xena and "sample_id" in frame:
        frame["label"] = reference_labels(frame, args.xena)
    if not {"sample_id", "label", "rna_path", "wsi_path"} <= set(frame):
        raise ValueError("Required columns: sample_id,label,rna_path,wsi_path")
    patient_ids(frame.sample_id)
    if not frame.label.isin([0, 1]).all():
        raise ValueError("Reference labels must be C1=0, C2=1")
    for column in ["rna_path", "wsi_path"]:
        if not all(Path(path).is_file() for path in frame[column]):
            raise ValueError(f"Missing files in {column}")
    out = Path(config.DATA_DIR) / "labels/all_labels.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    frame[["sample_id", "label"]].to_csv(out, index=False)


if __name__ == "__main__":
    main()
