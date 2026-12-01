# Boundary-conditioned GAN augmentation for nucleus segmentation

This repository tests whether rendering extra fluorescence images from known nucleus layouts improves the counts and outlines produced by a separate segmentation model. The study uses BBBC039v1, a Hoechst-stained U2OS screen with 200 annotated fields. The primary outcomes are instance F1 at IoU 0.50 and absolute count error on complete real test fields. [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)

**The binary-mask GAN achieved the highest mean instance F1 at both budgets.** With 25 training fields it reached 0.834 F1 and a count error of 16.81 nuclei per test field. Conventional augmentation reached 0.820 and 18.77, and the boundary-conditioned GAN reached 0.821 and 17.51. With 10 training fields, the reconstruction-only renderer produced the lowest mean count error (17.33). These results average three repeats under the compact training schedule below. [Full report and figures](results/bbbc039/report/report.md)

The [contact experiment](research/contact_study.md) tests what the renderers learned about two touching nuclei. It measures how removing one labelled interface changes fluorescence while keeping the foreground and all other instance identities fixed. The report includes paired results, comparisons with real fluorescence, and a proposed independent confirmation study.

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
