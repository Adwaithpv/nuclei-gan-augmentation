# Boundary-conditioned GAN augmentation for nucleus segmentation

This repository tests whether rendering extra fluorescence images from known nucleus layouts improves the counts and outlines produced by a separate segmentation model. The study uses BBBC039v1, a Hoechst-stained U2OS screen with 200 annotated fields. The primary outcomes are instance F1 at IoU 0.50 and absolute count error on complete real test fields. [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)

**The binary-mask GAN achieved the highest mean instance F1 at both budgets.** With 25 training fields it reached 0.834 F1 and a count error of 16.81 nuclei per test field. Conventional augmentation reached 0.820 and 18.77, and the boundary-conditioned GAN reached 0.821 and 17.51. With 10 training fields, the reconstruction-only renderer produced the lowest mean count error (17.33). These results average three repeats under the compact training schedule below. [Full report and figures](results/bbbc039/report/report.md)

The [contact experiment](research/contact_study.md) tests what the renderers learned about two touching nuclei. It measures how removing one labelled interface changes fluorescence while keeping the foreground and all other instance identities fixed. The report includes paired results, comparisons with real fluorescence, and a proposed independent confirmation study.

## Weaker contact contrast on a fresh Bilkent test set

The [Bilkent report](research/weak_transfer_report.pdf) tests whether reducing the synthetic contact-contrast target to 28% of its U2OS value improves segmentation against the frozen boundary GAN. The [prospective protocol](research/weak_transfer_protocol.md) requires simultaneous improvements in merge rate and two-nucleus recovery, with a zero-point margin for extra isolated-nucleus splits. Kromp informed the target. Both methods were frozen before evaluation on the 36 Bilkent test fields.

The adapted renderer improved mean absolute contact-intensity error from 0.0983 to 0.0573 on fresh images. Its segmenter reduced isolated splits from 6.48% to 1.72%, increased merges from 93.26% to 95.42%, and reduced correct recovery of both nuclei from 3.19% to 1.04%. The three-part criterion failed.

The [field and fit table](results/fresh_comparison/fields.csv) and [paired effects](results/fresh_comparison/paired.csv) reproduce the estimates. [Pairs](results/fresh_comparison/pairs.csv) records the fate of each touching pair under both models. The repository includes the [frozen adapted models](results/weak_study/frozen.json) and the [independent check](results/weak_transfer/audit.json). To reproduce from these weights, use the environment documented below, run the commands from the repository root and keep the downloaded Bilkent images under `data/fresh`. The original archive is available from the authors for research purposes. [Bilkent dataset](https://www.cs.bilkent.edu.tr/~gunduz/downloads/NucleusSegData/)

```powershell
python -m nuclei prepare
python -m nuclei.kromp_data
python -m nuclei.fresh_data
python -m nuclei.fresh_eval --device cuda
python -m nuclei.weak_source_fidelity
python -m nuclei.weak_diagnostics
python -m nuclei.fresh_figure
python -m nuclei.check_weak_results
```

To refit the three adapted renderers and downstream segmenters from scratch, use `python -m nuclei.weak_training --out runs/weak_reproduction` on CUDA. Pass that path with `--study` when evaluating the new fits. To typeset the report, install the optional report dependencies and run `python research/build_kromp_pdf.py --source research/weak_transfer_report.md --out research/weak_transfer_report.pdf --title "Weaker nuclear contact contrast on Bilkent" --footer "BBBC039 training / Bilkent external validation"`.

## External test of contrast matching on Kromp

The [external-validation manuscript](research/kromp_manuscript.pdf) tests whether matching the observed signed fluorescence contrast at a touching pair reduces merges on independent images. Four matched synthetic-augmentation arms were trained entirely on BBBC039. Each schedule has three ten-field repeats per arm. The primary schedule uses 800 generator updates and 1,000 segmenter updates. The compact sensitivity run uses 160 and 200 updates. The [versioned analysis plan](research/kromp_protocol.md) defines the endpoints, weighting and comparisons. The [primary paired results](results/kromp_comparison/long/paired.csv) and [field-level counts](results/kromp_comparison/long/fields.csv) expose the denominators and uncertainty.

On Kromp, contrast matching merged 77.73% of touching pairs versus 80.02% for the boundary GAN. The −2.29 percentage-point difference had a nominal 95% interval of −4.69 to +0.16. Matching showed fewer merges than the binary GAN and sharpening control in the adjusted primary-schedule comparisons. Correct separation rose to 2.00% from 1.20% for the boundary GAN, while isolated-nucleus splitting rose to 20.45% from 14.73%. These are group-weighted rates from 1,307 eligible reference pairs and 2,780 isolated nuclei. Under the compact schedule the matching–boundary merge difference was −0.09 points, and the direction of the count-error difference reversed.

To reproduce the external scores from the checked-in weights, activate the environment described below and run these commands from the repository root. The reference evaluation used CUDA and preserves native field resolution. The `--offline` flag on either preparation command uses previously downloaded archives.

```powershell
python -m nuclei prepare
python -m nuclei.kromp_data
python -m nuclei.cohort_overlap
python -m nuclei.kromp_eval --study results/contrast_study_long --out results/kromp_comparison/long --device cuda
python -m nuclei.kromp_eval --study results/contrast_study --out results/kromp_comparison/compact --device cuda
python -m nuclei.contrast_fidelity
python -m nuclei.kromp_transitions
python -m nuclei.kromp_figures
python -m nuclei.check_kromp_results
```

To repeat training from scratch on CUDA, use fresh output directories. Each command fits four generators and four segmenters on each of three matched subsets. For new evaluations, pass those directories as `--study` and write the results under a new `--out` path. The release includes [compact](results/contrast_study/frozen.json) and [long](results/contrast_study_long/frozen.json) SHA-256 manifests. Supplementary scripts list input and output options with `--help`.

```powershell
python -m nuclei.contrast_training --schedule long --out runs/kromp_reproduction/long
python -m nuclei.contrast_training --schedule compact --out runs/kromp_reproduction/compact
```

The [manuscript source](research/kromp_manuscript.md) includes all figure links. To rebuild the PDF, install the optional report dependencies with `python -m pip install -e ".[report]"` and run `python research/build_kromp_pdf.py`. The [cohort manifest](results/kromp_comparison/cohort/manifest.csv) records the official splits, preparation metadata, relative source paths and per-TIFF hashes. The [verification report](results/kromp_comparison/audit.json) covers both score tables, frozen fits, source-file checks and a separate pixel-level merge count.

## Run the study

From the repository root in PowerShell, create an environment using Python 3.12. The recorded experiment used Python 3.12.10.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -m pip install -c configs/constraints.txt -e ".[test]"
.\.venv\Scripts\python -m nuclei prepare
.\.venv\Scripts\python -m nuclei run --out runs/reproduction
```

For CPU training, use the PyTorch wheel index ending in `/cpu`. On Linux, use `.venv/bin/python` as the interpreter. `run` selects CUDA when available and supports `--device cpu` or `--device cuda`. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

The default data root is `data/bbbc039`. Preparation verifies the three archive checksums and the published split list, preserves the 16-bit TIFFs, decodes the annotations into integer instance masks, and produces a training overlay for inspection. For offline preparation, place `images.zip`, `masks.zip` and `metadata.zip` under `data/bbbc039/archives` and use `prepare --offline`. Pixels of the same encoded color get one ID per 8-connected component. [Official annotation decoder](https://gist.github.com/jccaicedo/15e811722fca51e3ae90e8b43057f075)

The stages also run individually. These commands use the prepared data and the checked-in study configuration.

```powershell
python -m nuclei pilot --out runs/reproduction
python -m nuclei train --out runs/reproduction --budget 10 --repeat 1
python -m nuclei train --out runs/reproduction
python -m nuclei evaluate --out runs/reproduction
python -m nuclei report --out runs/reproduction
python -m pytest -q
```

Use the virtual environment's interpreter for each command. Each completed training run is reusable. An interrupted training run restarts from its seed. A new configuration uses its own output directory. `evaluate` verifies the complete main matrix and records checkpoint hashes before opening held-out images for scoring.

To match the reference hardware allocation, execute `pilot --device cpu`, then `train --repeat 1 --device cpu`, then `run --device cuda` with the same `--out` directory on each command. The reference GPU was an NVIDIA GeForce RTX 3050 Laptop GPU. All arms within each repeat used the same backend.

## Design and controls

| Arm | Renderer input | Renderer training loss | Downstream crop mixture |
|---|---|---|---|
| A · Conventional | — | — | 100% real |
| B · Binary GAN | Foreground, zero, zero | Adversarial + L1 | 50% real, 50% rendered |
| C · Boundary GAN | Foreground, instance boundary, per-instance distance | Adversarial + L1 | 50% real, 50% rendered |
| D · Reconstruction | Same as C | L1 | 50% real, 50% rendered |

* **Data access.** The official split has 100 training, 50 validation and 50 test fields. The pilot evaluates the conventional model at 5, 10, 25 and 50 training fields. The formal matrix has three repeats of A/B/C at 10 and 25 fields, plus three repeats of D at 10 fields. The 50 labelled validation fields are additional development data.
* **Paired sampling.** Each repeat uses a seeded permutation of training fields and shares its prefixes across budgets. Renderer training, transformed layouts and downstream real examples all use that arm's permitted fields. The downstream networks share their initialization, source-field draws, spatial transforms and intensity draws within each matched comparison.
* **Image preprocessing.** Each full field is normalized between its 1st and 99.8th intensity percentiles. Aligned crops use rotations, reflections and modest scaling with nearest-neighbor label interpolation. Boundaries and normalized distances are recomputed from the transformed IDs. The binary arm keeps the same generator parameter count as the rich-input arm.
* **Training.** The generator is a 2D U-Net. Its conditional PatchGAN discriminator receives the mask channels and an image. The renderer freezes before segmenter training. The compact schedule uses 256 × 256 crops, width 8, batch size 2, 160 renderer updates and 200 segmentation updates per run. Validation selects the segmenter by pooled instance F1 at updates 100 and 200. Values and seeds are in [the study configuration](configs/study.json). [pix2pix](https://arxiv.org/abs/1611.07004)
* **Instance analysis.** The segmenter predicts foreground and inner boundaries. Fixed watershed postprocessing assigns instance IDs across the complete field. One-to-one matching uses inclusive IoU thresholds of 0.50 and 0.75. The report includes merges, splits, matched-object area error with recall, density-stratified results, pixel overlap and computation time. Paired bootstrap comparisons resample whole fields while keeping each field aligned across methods and repeats.

## Outputs

The reference experiment directory is `results/bbbc039`. It contains the locked configuration, selected field IDs, seeds, environment and training history, weights, evaluation records and freeze manifest. All 21 main segmenters and 15 main renderers accompany the contact experiment. The saved figure examples allow the original study report to be rebuilt. Pilot weights, additional examples and the downloaded dataset are local generated files excluded from Git. The reproduction command above creates a new set of weights.

The [study report](results/bbbc039/report/report.md) includes the held-out results, paired uncertainty estimates and three figures. The [summary table](results/bbbc039/report/results.csv) gives estimates by arm and budget. The [paired table](results/bbbc039/report/paired.csv) gives the change between methods. The report also links results for individual fields, repeats and density groups.

## Render a nucleus layout

```powershell
python -m nuclei render results/bbbc039/main/n10/r1/C/renderer.pt path/to/instance_mask.png --out predictions/rendered.tif
```

The input is a 2D integer label map with zero background and one ID per nucleus, as in `data/bbbc039/instances`. The output is a synthetic TIFF with the normalized intensity scale encoded from 0 to 65535. The conditioning image supplies the intended labels. The [review of generated training crops](results/bbbc039/generation_review.md) illustrates where the renderer loses texture or separation.

## Measure a microscopy field

```powershell
python -m nuclei predict results/bbbc039/main/n25/r1/B/segmenter.pt path/to/field.tif --out predictions/field
```

Use a single 2D grayscale field. The command prints the nucleus count and writes a labelled TIFF and one CSV row per nucleus, including area in pixels, centroid, perimeter and eccentricity. The command reads the model width and watershed settings from the checkpoint. Physical distances and areas require a separate pixel-size calibration.
