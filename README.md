# DIP Dual-View Markerless Gait Measurement: Reproducible Analysis Code

This repository contains the subject-level, leakage-free analysis code accompanying the following manuscript, submitted to *Parkinsonism & Related Disorders*:

> **Seeing What Patients Do Not Report: Markerless Video Gait Analysis Captures Clinician-Rated Severity of Antipsychotic-Induced Parkinsonism**

The study compares dual-view markerless video gait measures with clinician-rated Extrapyramidal Symptom Rating Scale (ESRS) severity and self-reported Glasgow Antipsychotic Side-effect Scale (GASS) scores. This release provides the feature extraction, cross-validation, normative modeling, ESRS severity association, GASS and DIEPSS subscale association, and robustness code.

## Repository Structure

- `src/`: Feature extraction modules from 2D MediaPipe and OpenPose Body25 pose sequences (`gait_features.py`, `gait_features_body25.py`, `enbloc_turn_features.py`, `symmetry_features.py`, `turn_detect.py`, `dual_view_fuse.py`).
- `pipeline/`: Leak-free nested cross-validation pipeline (`02_run_leakfree_pipeline.py`, `03_literature_analyses.py`, `04_make_figures.py`, `05_qc_confound_extras.py`, `06_gass_items_and_subsets.py`, `07_gait_subscales.py`, `08_setting_followup.py`).
- `robustness/`: Robustness, measurement reliability, pose-backend comparison, parsimonious interpretable modeling, statistical reinforcement, and figure generation (`01_standardized_recording.py`, `02_measurement_reliability.py`, `03_openpose_robustness.py`, `04_parsimonious_and_stats.py`, `05_esrs_severity.py`, `06_make_figures.py`).

## Privacy

No patient videos, clinical spreadsheets, or personal identifiers are included in this release. The analysis tables use de-identified subject identifiers (`study_uid`). Do not commit participant data or generated results to this repository.

## Environment Setup

Python 3.11 or later is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the Leak-Free & Robustness Pipelines

By default, the `pipeline/` and `robustness/` scripts read data from and write results to the repository root. Set the `DIP_GAIT_ROOT` environment variable to use a different root directory containing `data/` and `results/`. Relative command-line defaults in `src/` are resolved from the current working directory.

```bash
export DIP_GAIT_ROOT="/path/to/project"
```

Place the de-identified inputs under that root:

- `results/leakfree_2026-12/`: `cohort_locked_111.csv`, `features_per_video_111.csv`, `gei_video_embeddings_216x432.npy`, `dedup_kept_indices.json`, and `recording_setting_subject_level_deid.csv`. The per-video tables contain the 216 distinct videos after removal of duplicate source files.
- `data/pose_full/` and `data/pose_openpose/`: de-identified MediaPipe and OpenPose pose arrays. Additional inputs used by individual scripts include `data/pose_full/pose_qc.json`, `data/processed/patients_all_indicators.csv`, `data/features/gait_features_openpose_per_video.csv`, and `data/multimodal_private/esrs_severity_deid.csv`.
- Additional private inputs for the ESRS and subscale analyses (authorized researchers only): `data/clinical.xlsx`, `data/multimodal_private/lists/list_3.xlsx`.
- Additional intermediate inputs: `results/leakfree_2026-12/gass_decoded_audit.csv`, `results/leakfree_2026-12/medication/per_subject_spatiotemporal_111.csv`, and `results/leakfree_2026-12/gait_subscales/item_selection.md`, a record of the selected scale items. The subscale script checks that this record exists and prints its hash; its contents do not affect the calculations.

Run the following commands from the repository root:

```bash
# 1. Leak-free nested LOSO + 10x5-fold CV, ablations, and confound controls
python3 pipeline/02_run_leakfree_pipeline.py
python3 pipeline/03_literature_analyses.py
python3 pipeline/05_qc_confound_extras.py
python3 pipeline/06_gass_items_and_subsets.py
# GASS and DIEPSS gait-related subscale associations
python3 pipeline/07_gait_subscales.py
python3 pipeline/08_setting_followup.py
python3 pipeline/04_make_figures.py

# 2. Robustness & optimization analyses
python3 robustness/01_standardized_recording.py
python3 robustness/02_measurement_reliability.py
python3 robustness/03_openpose_robustness.py
python3 robustness/04_parsimonious_and_stats.py
# ESRS severity associations; privately links clinical records and writes the de-identified ESRS table
python3 robustness/05_esrs_severity.py
python3 robustness/06_make_figures.py
```

Some recording-quality checks read the original videos with FFmpeg (`ffmpeg` and `ffprobe`), which may only be used by authorized researchers.

## Data Availability

De-identified data are available from the corresponding author on reasonable request, subject to approval under IRB 20-010, Chia-Nan Psychiatric Center. Raw walking videos cannot be shared because they contain identifiable patient imagery.

## License

MIT License (see `LICENSE`).
