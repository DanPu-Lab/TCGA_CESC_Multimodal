# Cervical cancer immune subtype prediction with histopathology and transcriptomics

Public implementation accompanying **Interpretable multimodal deep learning integrates histopathology and transcriptomics for immune subtype prediction in cervical cancer**.

CIS-AtN uses histopathology and CIS-GnE uses RNA expression. CIS-EFF combines their feature representations and CIS-LDF combines class probabilities. All four models predict C1 and C2 immune states. TCGA labels come from published immune annotations. CGCI labels are transcriptome-derived classifier assignments. Clinical analyses use the TCGA reference labels.

To reproduce the study estimates, use the original patient manifests, split assignments, ordered genes, training settings, frozen weights and corresponding training scalers. These study inputs are held separately. The commands below run the workflow on locally supplied data.

## Installation

Use Python 3.11 or 3.12 with the PyTorch and TorchVision builds for your device. Run these commands from the repository root.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

OpenSlide requires its native library. The tests use synthetic data and run without SVS files or pretrained weight downloads.

## Paths and patient manifests

Default paths are `data/raw`, `data/processed`, and `result`. Override `CESC_RAW_DATA_DIR`, `CESC_DATA_DIR`, `CESC_RESULT_DIR`, `CESC_DEVICE`, `CESC_BATCH_SIZE` and `CESC_NUM_WORKERS` as needed.

Prepare `tcga_manifest.csv` with one row per participant and columns `sample_id,label,rna_path,wsi_path`. Use an eligible primary diagnostic slide and the matching RNA profile. Set C1 to 0 and C2 to 1. To assign or cross-check labels, pass `--xena Subtype_Immune_Model_Based.txt` to `organize_data.py`. The Xena input requires `sample` and `Subtype_Immune_Model_Based`. The script matches TCGA participant barcodes and rejects ambiguous or non-C1/C2 assignments. Patient identifiers must remain consistent across the manifest, expression matrix and split files.

```text
data/processed/
  labels/all_labels.csv                 # sample_id,label
  merged_genes.h5ad                      # unstandardised log1p(TPM), patients x ordered genes
  svs/<sample_id>_patches.h5              # gamma-corrected RGB patches and coordinates
  splits/train_ids.csv                   # original outer training patients
  splits/test_ids.csv                    # original held-out patients
```

```bash
python preprocess/organize_data.py --manifest tcga_manifest.csv
python preprocess/process_tsv.py --manifest tcga_manifest.csv
python preprocess/process_svs.py --manifest tcga_manifest.csv --cohort tcga
```

Use GDC TPM tables annotated with GENCODE release 36. The RNA pipeline sums duplicate protein-coding entries by gene symbol and applies log1p to the common genes without an abundance filter. It checks for 19,914 genes by default. Each fold estimates gene-wise means and scales on its training patients. Final fitting uses the full outer training partition. Evaluation applies the corresponding frozen scaler after aligning gene order.

WSI processing uses HSV tissue segmentation, morphological opening and closing, adaptive stride, 224 × 224 patches, gamma correction (0.9) and ImageNet normalisation. TCGA target magnifications of 20×, 10× and 5× use slide objective power and native downsampling. Supply verified metadata with `--objective-power` if needed. The tissue threshold falls from 10% to 5% if the initial pass yields fewer than 100 patches.

CGCI screening visits pyramid levels 1, 0 and 2 in that order and checks the cumulative yield between levels. The first 100 accepted patches at each level require more than 10% tissue and subsequent patches require more than 5%. Patches with mean RGB intensity above 230 are excluded.

## Patient-level splitting and CV

Use the two split commands to create a new stratified split. For an existing study split, provide its patient ID files directly.

```bash
python preprocess/split_dataset.py
python cv/split_cv_folds.py
python cv/train_cv_image.py
python cv/train_cv_gene.py
python cv/train_cv_early_fusion.py
python cv/train_cv_late_fusion.py
```

The outer split uses 80% training and 20% held-out patients (seed 42). Five stratified folds use only the training partition. ResNet-50 starts from ImageNet weights. Each visual encoder fine-tunes the last 20 backbone parameter tensors. Augmentation is confined to training.

All four models, including CIS-EFF and CIS-LDF, train for up to 50 epochs per cross-validation fold by default. Each fold saves the checkpoint with the highest validation AUROC and stops after 10 epochs without improvement.

Adam starts at 1e-4 with weight decay 1e-5. The cosine scheduler steps once per epoch with `eta_min=1e-6` and `T_max=50` for unimodal models or `T_max=30` for fusion models. Inverse-frequency class weights use each training partition. The gradient norm limit is 1.0.

## Final fitting and held-out evaluation

The final fit reinitialises each model and trains it on the full outer training partition. The default budget for a new run is the median of its five best validation epochs. To use a predetermined budget, pass `--epochs` followed by an integer to the corresponding training command. The held-out cohort plays no role in epoch selection.

```bash
python train/train_image.py
python train/train_gene.py
python train/train_early_fusion.py
python train/train_late_fusion.py
python eval.py --output result/heldout_evaluation
python analysis/compare_auroc.py result/heldout_evaluation --plot
```

Each checkpoint records its training and evaluation IDs. Models with RNA inputs require the corresponding scaler and ordered genes. For separately saved weights, `python import_legacy_checkpoint.py --help` lists the required inputs. Evaluation exports C2 probabilities, classification metrics and confusion counts. CIS-LDF already returns probabilities.

AUROC comparisons resample paired patients within each reference class (1,000 replicates by default). The output includes percentile 95% confidence intervals and two-sided, centred bootstrap P values with an add-one correction. The four comparisons are unadjusted.

## External CGCI evaluation

Infer the external reference labels separately using CRI-iAtlas `ImmuneSubtypeClassifier` 0.2.6 with `immune_optimized_99_pairs.rds`. Export the prediction table as CSV with `sample_id` or `SampleIDs`, `BestCall` and the six score columns `1` through `6`. Provide a paired cervical cancer manifest with `sample_id,rna_path,wsi_path`. The primary analysis retains C1/C2 calls that agree with the highest normalised score, without a score threshold. The audit records both exclusion reasons and their overlap.

```bash
python external/prepare_cohort.py --manifest cgci_paired_manifest.csv --classifier-output cgci_classifier_output.csv --output cgci_processed --expected-count 119
python preprocess/process_tsv.py --manifest cgci_processed/paired_manifest.csv --scaler result/gene_model/best_model.scaler.npz --output cgci_processed/merged_genes.h5ad
python preprocess/process_svs.py --manifest cgci_processed/paired_manifest.csv --cohort cgci --output-dir cgci_processed/svs
python eval.py --cohort cgci --data-dir cgci_processed --checkpoint-root result --output result/cgci_evaluation
```

The external cohort uses frozen TCGA models, gene order and training scalers. The three models with image inputs share one bag of 50 patches per patient, sampled without replacement using a SHA-256-derived patient seed and global seed 42. Evaluation assigns the class with the higher predicted probability and treats C2 as positive.

## Attribution and exploratory enrichment

```bash
python analysis/shap_analysis.py --output result/analysis/shap
python analysis/gradcam_analysis.py --output result/analysis/gradcam
python analysis/enrichment_analysis.py result/analysis/shap/feature_importance_nonzero.csv --output result/analysis/enrichment
```

Kernel SHAP explains CIS-GnE using 20 training background samples, 30 evaluations per explanation and seed 123. Both full and nonzero gene rankings are saved. Use the same input ranking table throughout, as its mean defines the third gene list. Enrichment uses the top 200, top 150 and above-mean genes. Lists with fewer than 20 genes are skipped. Local KEGG 2021, Reactome 2022 and GO Biological Process 2023 gene sets define their own backgrounds. Benjamini–Hochberg adjustment applies within each list and database. Pooled terms are exploratory.

Grad-CAM uses layer 4 of CIS-AtN, normalisation at the 5th and 95th percentiles and a 40% overlay. The default colour map is viridis. Use `--colormap jet` for the rainbow display. The script samples four correctly classified patients per subtype with adequate tissue, saves maps for the full bag and displays the patch with the most tissue. The display threshold is configurable via `--min-tissue` (default 0.05).

## Clinical analyses

```bash
python analysis/baseline_characteristics.py patient_clinical.csv --output result/analysis/baseline
python analysis/survival_analysis.py patient_clinical.csv --output result/analysis/survival
python analysis/treatment_analysis.py patient_responses.csv --output result/analysis/treatment
```

Supply one curated row per patient as CSV or tab-separated text. Accepted identifier columns are `sample_id`, `PATIENT_ID` or `sample`. TCGA aliquots and slides are matched by participant barcode. Repeated participants require endpoint review before analysis.

- Survival accepts `OS.time` in days and `OS` coded 0 for censored or 1 for death. The cBioPortal pair `OS_MONTHS,OS_STATUS` is also supported. The analysis exports Kaplan–Meier estimates, two-sided log-rank and univariable Cox results. Within-subtype patient resampling estimates uncertainty in the C2 minus C1 survival probability difference at 1, 3 and 5 years.
- Baseline summaries use the same survival cohort and require curated `age`, `histology` (squamous or non-squamous), `stage` (I to IV) and `radiation` (yes or no). Age uses the Mann–Whitney U test. Categorical comparisons exclude missing values and apply Yates’ correction to radiation status.
- Treatment response uses `response` or `MEASURE_OF_RESPONSE` for explicit complete response, partial response or stable disease. The script records unmapped outcomes, checks for progressive disease and rejects duplicate patients. Treatment intent alone cannot establish response. Outputs include the contingency table, overall and objective response tests, and C2 versus C1 odds ratios with a 0.5 correction for zero cells.

## References and data access

- GDC: https://portal.gdc.cancer.gov/
- TCGA immune annotations: https://xenabrowser.net/
- Official reference classifier: https://github.com/CRI-iAtlas/ImmuneSubtypeClassifier
- Clinical source: https://www.cbioportal.org/

Keep access-controlled data, identifiers not cleared for public sharing, raw slides, expression matrices, weights and credentials outside Git. Share original reproducibility artifacts only under their applicable data-use permissions.
