# Separating touching nuclei in fluorescence microscopy

When two nuclei touch, a segmentation model can label them as one. This project tests whether a change to the final segmentation step can separate them while preserving each nucleus. On both official BBBC038 test stages, the **scale-aware watershed decoder** recovered both nuclei more often, merged fewer pairs, and reduced the average rate of false splits.

The baseline and new decoder used the **same three frozen U-Nets**, trained on BBBC039 with synthetic images from a boundary-conditioned GAN. The original watershed starts a region in each connected area of predicted nuclear interior. The new decoder estimates nucleus size from the image and uses fluorescence intensity and shape to place separate starting points for touching nuclei. Its settings were chosen on Bilkent training images and frozen before BBBC038 evaluation. [Decoder implementation](nuclei/contact_refinement.py) · [Evaluation protocol](research/bbbc038_protocol.md)

## Results on BBBC038

| Outcome | Stage 1 · original | Stage 1 · new | Stage 2 · original | Stage 2 · new |
|---|---:|---:|---:|---:|
| Touching pairs merged into one | 84.77% | **55.14%** | 73.47% | **49.04%** |
| Both touching nuclei correctly recovered | 5.17% | **22.97%** | 12.54% | **36.88%** |
| Isolated nuclei incorrectly split | 1.81% | **1.38%** | 15.58% | **12.08%** |

Stage 1 covered 49 verified fluorescence images from 9 source projects, with 1,050 touching pairs and 915 isolated nuclei. Stage 2 covered 68 images from 12 projects, with 319 pairs and 683 isolated nuclei. Rates give equal weight to eligible source projects. Correct recovery requires two distinct predictions, each overlapping its own reference nucleus at an intersection-over-union of at least 0.50. Across the three fits, about half the avoided merges became two correct matches. [Full report and 95% intervals](research/bbbc038_report.md) · [Stage 1 estimates](results/contact_refinement/bbbc038/analysis/stage1/effects.csv) · [Stage 2 estimates](results/contact_refinement/bbbc038/analysis/stage2/effects.csv)

![Changes in merges, correct pair recovery and isolated splits across BBBC038 source projects, with 95% intervals](results/contact_refinement/bbbc038/effects.png)

**How far does this carry?** Both stages passed the prespecified three-part test when analyzed by source project. The stage 1 split reduction was small, and its interval crossed zero when resampling individual images. On the 10 stage 2 projects absent from stage 1, correct recovery still rose by 20.92 percentage points (95% interval +1.62 to +40.63). Merges fell by an estimated 19.32 points, with an interval from −41.21 to +3.73. A merge reduction on those entirely new projects remains uncertain. [Sensitivity analyses](results/contact_refinement/bbbc038/analysis/stage2/analysis.json) · [Individual project results](results/contact_refinement/bbbc038/analysis/stage2/source_projects.csv)

**Which images counted?** We reconstructed the fluorescence cohorts from Broad's source-project metadata and original annotations. Twelve stage 1 crops could also be matched to their original BBBC018 microscope images. Image and crop searches found no matches to the four earlier study datasets. Sixteen stage 2 images with a source annotation-count discrepancy were evaluated separately. [Field-level provenance](results/bbbc038_provenance/fields.csv) · [Stage 2 audit](results/bbbc038_provenance/stage2/) · [Crop matching](results/bbbc038_provenance/crop_audit.json)

## Run the decoder on an image

Clone the repository and create a Python 3.12 virtual environment.

```sh
git clone https://github.com/Adwaithpv/nuclei-gan-augmentation.git
cd nuclei-gan-augmentation
```

| Platform | Create environment | Activate |
|---|---|---|
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Linux or macOS | `python3.12 -m venv .venv` | `source .venv/bin/activate` |

For CPU inference on Windows or Linux, install the CPU build of PyTorch first. On macOS, use `python -m pip install torch==2.8.0` for the first command.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c configs/constraints.txt -e ".[test]"
```

Replace `path/to/field.tif` with a 2D grayscale fluorescence image. This command uses one of the released checkpoints and its matching calibration. It writes `instances.tif`, with one integer label per predicted nucleus, and `measurements.csv`, with areas, centroids and shape measurements.

```sh
python -m nuclei predict results/contrast_study_long/n10/r1/C/segmenter.pt path/to/field.tif --refinement results/contact_refinement/calibration.json --out runs/refined --device cpu
```

To compare against the original watershed on the same image, omit `--refinement results/contact_refinement/calibration.json` and use a separate output directory. To generate a synthetic fluorescence image, use an integer mask with one ID per nucleus and zero for background.

```sh
python -m nuclei render results/weak_study/n10/r1/W/renderer.pt path/to/instances.tif --out runs/rendered.tif --device cpu
```

## Earlier experiments

| Experiment | Finding |
|---|---|
| BBBC039 augmentation | With 25 labeled training fields, instance F1 was 0.834 for the binary-mask GAN, 0.821 for the boundary GAN and 0.820 for conventional augmentation. [Learning curves and results](results/bbbc039/report/report.md) |
| Rendering nuclear boundaries | Weakening synthetic contact contrast improved whole-field F1 on Bilkent from 0.397 to 0.494, while correct recovery of touching pairs fell from 3.19% to 1.04%. This motivated scoring the fate of each pair. [Renderer study](research/weak_transfer_report.md) · [Controlled edits to touching masks](research/contact_study.md) |
| Decoder development and transfer | After calibration on Bilkent training fields, correct pair recovery rose from 3.19% to 44.12% on the Bilkent test split. All three outcomes improved in the post-hoc Kromp test using corrected instance labels. Aitslab provided nine eligible touching pairs and the joint result was inconclusive. [Decoder study](research/contact_refinement_report.md) · [Matched tuning control](research/contact_threshold_control.md) |
| Kromp annotation audit | Three Kromp test fields reused a TIFF value for separate annotated objects. The source SVGs allowed instance identities to be recovered while preserving the released foreground pixels. [Corrected manuscript](research/kromp_manuscript.md) · [Object-level mapping](results/kromp_comparison/cohort/audit_objects.csv) |

## Reproduce the study

The reproduction guide covers dataset preparation, CUDA setup, frozen-model evaluation, training from scratch and figure generation. The BBBC038 analysis retains per-field scores, the outcome of each touching pair, and the split status of each isolated nucleus for all three fits. Run `python -m pytest -q` for the regression suite. [BBBC038 replay commands](REPRODUCING.md#replay-the-two-bbbc038-test-stages) · [Full reproduction guide](REPRODUCING.md) · [BBBC038 result tables](results/contact_refinement/bbbc038/)

## Data and attribution

- **BBBC039** supplied the Hoechst-stained U2OS training images. **BBBC038** supplied the two external Data Science Bowl test stages. Broad distributes both collections under CC0. [BBBC039](https://bbbc.broadinstitute.org/BBBC039) · [BBBC038](https://bbbc.broadinstitute.org/BBBC038) · [Data Science Bowl paper](https://doi.org/10.1038/s41592-019-0612-7)
- **Bilkent NucleusSegData**, extended edition, supplied the Huh7 and HepG2 fields. The authors provide the images and annotations for research use. [Dataset and terms](https://www.cs.bilkent.edu.tr/~gunduz/downloads/NucleusSegData/) · [Koyuncu et al.](https://doi.org/10.1002/cyto.a.23594)
- **Kromp fluorescence nuclei** supplied full-field images and original TIFF and SVG annotations under CC0. [BioStudies release](https://www.ebi.ac.uk/biostudies/studies/S-BSST265) · [Kromp et al.](https://doi.org/10.1038/s41597-020-00608-w)
- **Aitslab_bioimaging1** supplied an independent U2OS screen with instance annotations. [Dataset and terms](https://doi.org/10.5281/zenodo.6657260)
