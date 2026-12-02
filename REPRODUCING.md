# Reproducing the nucleus segmentation experiments

Run the commands from the repository root with the Python environment from the [README](README.md) active. The examples below write new experiments and scores under `runs/`. The reference reports, weights and scores are in `research/` and `results/`.

## Environment and datasets

The reference runs used Python 3.12.10, PyTorch 2.8.0 and an NVIDIA GeForce RTX 3050 Laptop GPU. For the reference CUDA build on Windows or Linux, install the following into a fresh virtual environment. The CPU quick start supports inference and tests. The matched external refits use CUDA.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -c configs/constraints.txt -e ".[test,report]"
python -m pytest -q
```

Prepare only BBBC039 for the original study. For both external evaluations, run all three commands in order. Bilkent preparation uses the two prior cohorts to check cross-dataset overlap. Each downloader checks the original archive hashes. With verified archives already in each data directory, the preparation commands accept `--offline`. [Reference package versions](configs/constraints.txt) · [PyTorch installation options](https://pytorch.org/get-started/previous-versions/)

```sh
python -m nuclei prepare
python -m nuclei.kromp_data
python -m nuclei.fresh_data --out runs/replay/bilkent/cohort
```

| Directory | Prepared data |
|---|---|
| `data/bbbc039/` | 200 U2OS fluorescence fields and decoded instance labels. The official split contains 100 training, 50 validation and 50 test fields. |
| `data/kromp/` | 79 full-field images with their released TIFF masks and SVG annotations. The external comparison uses the source-checked identities on the 37 official test fields. |
| `data/fresh/` | Extended Bilkent release. The external comparison uses all 36 official test fields, 11 Huh7 and 25 HepG2. |

## Replay Bilkent from the released models

The model manifest verifies three adapted fits and their three matched boundary-GAN comparators. The scoring command writes one row per model, repeat and field, as well as outcomes for each touching reference pair. The checker reconstructs the reported estimates and replays selected fields directly. [Frozen models](results/weak_study/frozen.json) · [Original decision](results/fresh_comparison/decision.json)

```sh
python -m nuclei.fresh_eval --device cuda --cohort runs/replay/bilkent/cohort --out runs/replay/bilkent/scores
python -m nuclei.weak_source_fidelity --out runs/replay/bilkent/source_fidelity
python -m nuclei.weak_diagnostics --scores runs/replay/bilkent/scores --out runs/replay/bilkent/diagnostics
python -m nuclei.fresh_figure --scores runs/replay/bilkent/scores --out runs/replay/bilkent/effects.png
python -m nuclei.check_weak_results --scored runs/replay/bilkent/scores --output runs/replay/bilkent
```

Draw comparisons from `paired.csv` for equal-line estimates, `groups.csv` for line-specific results and `transition_totals.csv` for the fate of individual pairs. The two-line bootstrap and the within-line field bootstrap answer different uncertainty questions. The report explains both. [Bilkent report](research/weak_transfer_report.md)

## Replay Kromp from the released models

Each schedule includes the binary GAN (B), boundary GAN (C), contour-sharpening control (S) and full-strength matching renderer (M). The long schedule was primary. It used 800 renderer updates and 1,000 segmenter updates. The compact sensitivity run used 160 and 200. The evaluation uses the held-out Kromp images after checkpoint selection on BBBC039. [Long freeze manifest](results/contrast_study_long/frozen.json) · [Compact freeze manifest](results/contrast_study/frozen.json)

For a checkout prepared before the identity correction, run `python -m nuclei.kromp_data --offline` against the cached archive first. Preparation preserves the original masks in `groundtruth/` and the corresponding source annotations in `groundtruth_svgs/`. The manifest points to a separate TIFF in `instances/` for each field with a changed partition. The field audit counts affected pixels, and the object audit records each SVG element’s native overlap, assigned ID and inferred area. [Audit method and checksums](results/kromp_comparison/cohort/identity_audit.json) · [Field audit](results/kromp_comparison/cohort/audit_fields.csv) · [Object mapping](results/kromp_comparison/cohort/audit_objects.csv)

```sh
python -m nuclei.cohort_overlap --out runs/replay/kromp/cohort
python -m nuclei.kromp_eval --study results/contrast_study_long --out runs/replay/kromp/long --device cuda
python -m nuclei.kromp_eval --study results/contrast_study --out runs/replay/kromp/compact --device cuda
python -m nuclei.contrast_fidelity --out runs/replay/kromp/fidelity
python -m nuclei.kromp_transitions --scores runs/replay/kromp/long --out runs/replay/kromp/transitions --device cuda
python -m nuclei.kromp_figures --root runs/replay/kromp
python -m nuclei.kromp_identity_figure --out runs/replay/kromp/figures/wilms_identity.png
python -m nuclei.kromp_identity_sensitivity --scores runs/replay/kromp/long --cohort runs/replay/kromp/cohort --out runs/replay/kromp/identity_sensitivity.csv
python -m nuclei.check_kromp_results --output runs/replay/kromp
```

## Use and replay the scale-aware decoder

To segment a new grayscale image on CPU, use the selected calibration with a matching C checkpoint. The resulting TIFF contains one ID per predicted nucleus. [Outcome report](research/contact_refinement_report.md)

```sh
python -m nuclei predict results/contrast_study_long/n10/r1/C/segmenter.pt path/to/field.tif --refinement results/contact_refinement/calibration.json --out runs/refined --device cpu
```

Prepare the three earlier datasets first. The following commands prepare the official Aitslab test split, repeat development on the Bilkent training partition, freeze the inputs, and score both the new acquisition and the previously evaluated Bilkent split. The audits independently reconstruct the paired estimates. The example-figure script reads the reproduced freeze, calibration and pair tables in the same output directory.

```sh
python -m nuclei.refinement_data --out runs/refinement/cohort
python -m nuclei.calibrate_refinement --out runs/refinement --device cuda
python -m nuclei.refinement_eval freeze --out runs/refinement --calibration runs/refinement/calibration.json --external-cohort runs/refinement/cohort
python -m nuclei.refinement_eval evaluate --out runs/refinement --calibration runs/refinement/calibration.json --external-cohort runs/refinement/cohort
python -m nuclei.check_refinement_eval --scores runs/refinement/external --freeze runs/refinement/freeze.json
python -m nuclei.check_refinement_eval --scores runs/refinement/bilkent --freeze runs/refinement/freeze.json
python -m nuclei.refinement_figure --root runs/refinement
```

The matched threshold control tunes the existing decoder on the same development fields. The Kromp stress test uses the frozen new decoder and the corrected Kromp reference. A separate experiment refits the segmenters with texture and scale variation in the generated images and evaluates them using the original decoder.

```sh
python -m nuclei.threshold_control calibrate --refinement runs/refinement --out runs/refinement/threshold_control
python -m nuclei.threshold_control evaluate --refinement runs/refinement --out runs/refinement/threshold_control
python -m nuclei.refinement_kromp freeze --primary runs/refinement --out runs/refinement/kromp
python -m nuclei.refinement_kromp evaluate --primary runs/refinement --out runs/refinement/kromp
python -m nuclei.texture_scale --out runs/texture_scale
python -m nuclei.texture_scale_eval --study runs/texture_scale --out runs/texture_scale/scores --external-cohort runs/refinement/cohort
```

## Replay the two BBBC038 test stages

Start with the four prior datasets prepared as above, including Aitslab. Use the published calibration and the CUDA environment used for the original frozen comparison. From the repository root, the following commands rebuild the paper's source-project assignments from Broad's files, check for repeated images and crops, lock both analysis rosters, and score the two official test stages. The OpenCV dependency is used for the crop audit. The commands use the BBBC038 reference output paths so fresh checkouts can also verify the existing locks.

```sh
python -m pip install opencv-python-headless==4.11.0.86
python -m research.bbbc038_provenance
python -m research.bbbc038_crop_audit
python -m research.evaluate_bbbc038 freeze --stage stage1
python -m research.evaluate_bbbc038 freeze --stage stage2
python -m research.analyze_bbbc038 freeze --stage stage1
python -m research.analyze_bbbc038 freeze --stage stage2
python -m research.evaluate_bbbc038 evaluate --stage stage1
python -m research.evaluate_bbbc038 evaluate --stage stage2
python -m research.analyze_bbbc038 analyze --stage stage1
python -m research.analyze_bbbc038 analyze --stage stage2
python -m research.bbbc038_source_sensitivity
python -m research.bbbc038_figure
```

The original archives and the original instance annotations remain in `data/external/bbbc038/archives/`. Extracted images and decoded label masks are stored separately. Per-stage analysis tables preserve the adjudicated cohort, individual project estimates, decisions, and the outcomes of originally merged pairs. [Protocol](research/bbbc038_protocol.md) · [Source audit](results/bbbc038_provenance/) · [Paired comparisons](results/contact_refinement/bbbc038/analysis/)

## Refit the models

The BBBC039 experiment compares conventional augmentation, binary and boundary-conditioned GANs, and a reconstruction-only control. The pilot uses 5, 10, 25 and 50 labelled training fields. The main comparisons use 10 and 25 training fields across three repeats. A shared set of 50 additional validation fields selects checkpoints. [Configuration](configs/study.json) · [BBBC039 report](results/bbbc039/report/report.md) · [Synthetic-image review](results/bbbc039/generation_review.md)

```sh
python -m nuclei run --out runs/reproduction/bbbc039
```

For the original BBBC039 hardware allocation, use the following sequence in a fresh output directory. Completed fits are reused. The evaluation verifies and freezes the model matrix before scoring the test split.

```sh
python -m nuclei pilot --device cpu --out runs/reference/bbbc039
python -m nuclei train --repeat 1 --device cpu --out runs/reference/bbbc039
python -m nuclei run --device cuda --out runs/reference/bbbc039
```

For the two transfer studies, the following commands reuse the original ten-field selections and matched seeds. The last command defaults to the released long-schedule boundary comparator.

```sh
python -m nuclei.contrast_training --schedule long --out runs/refit/long
python -m nuclei.contrast_training --schedule compact --out runs/refit/compact
python -m nuclei.weak_training --out runs/refit/weak
```

To evaluate new fits, pass their path as `--study` and use a fresh `--out`. The earlier fixed-foreground experiment has separate replay commands and a crossed-backend diagnostic. [Contact experiment](research/contact_study.md)

## Rebuild the PDF reports

These commands typeset the checked-in Markdown and figures. They use the optional `report` dependencies installed above and write their PDFs under `runs/`.

```sh
python research/build_kromp_pdf.py --out runs/reports/kromp.pdf
python research/build_kromp_pdf.py --source research/weak_transfer_report.md --out runs/reports/bilkent.pdf --title "Weaker nuclear contact contrast on Bilkent" --footer "BBBC039 training / Bilkent external validation"
```
