# GAN augmentation for nucleus instance segmentation

Can synthetic fluorescence images help a segmenter count two touching nuclei separately? This project trains conditional GANs on annotated U2OS nucleus layouts, uses their images to augment a separate U-Net, and evaluates the resulting segmenters on real microscopy fields. The repository includes trained PyTorch models, prespecified experiments, field- and pair-level results, and independent checks of the external evaluations.

**A new decoder improved all three touching-nucleus outcomes on Bilkent and in a post-hoc Kromp test.** It estimates nucleus size from each image and uses intensity and shape to place watershed markers. On Bilkent, with the same frozen boundary-GAN-trained segmenters, merges fell from 93.26% to 44.42%, correct recovery rose from 3.19% to 44.12%, and isolated splits fell from 6.48% to 0.24%. The decoder was calibrated on Bilkent training labels. On corrected Kromp data it reduced merges by 33.31 percentage points. On the prospectively selected Aitslab cohort only nine touching pairs were eligible, and the joint improvement remained unconfirmed. [New method, controls and test results](research/contact_refinement_report.md)

### Earlier renderer-only result

**On the fresh Bilkent test set, weakening the rendered boundary made its intensity more realistic and reduced false splits. It also increased merges and made correct recovery of touching pairs less frequent.** Whole-field instance F1 improved from 0.397 to 0.494, masking the drop in performance on touching nuclei.

| Bilkent outcome | Boundary GAN | Weaker-contrast renderer |
|---|---:|---:|
| Touching pairs merged | 93.26% | 95.42% |
| Both touching nuclei correctly recovered | 3.19% | 1.04% |
| Isolated nuclei incorrectly split | 6.48% | 1.72% |

The comparison covers 36 held-out fields, 715 touching pairs and 1,010 isolated nuclei. Rates give equal weight to the two cell lines and three matched training repeats. Of 68 boundary-GAN merges avoided by the adapted model across the repeats, just 18 became two correctly recovered nuclei. [Bilkent report (PDF)](research/weak_transfer_report.pdf) · [Paired estimates and intervals](results/fresh_comparison/paired.csv) · [Per-pair outcomes](results/fresh_comparison/pairs.csv)

![Differences in merges, correct recovery and isolated splits for the two Bilkent cell lines](results/weak_transfer/effects.png)

## Experiments

| Study | Comparison and finding | Evidence |
|---|---|---|
| BBBC039 augmentation | With 25 labelled training fields, the binary-mask GAN achieved mean instance F1 of 0.834 on 50 held-out fields. Conventional augmentation reached 0.820 and the boundary GAN reached 0.821. | [Report and learning curves](results/bbbc039/report/report.md) · [Results](results/bbbc039/report/results.csv) |
| Contact rendering | Merging two IDs while holding foreground pixels fixed reveals how a renderer responds to their shared interface. The boundary GAN responded to the edit but produced weaker average contrast than the microscope. | [Contact experiment](research/contact_study.md) · [Measurements](results/contact_audit/contacts.csv) |
| Kromp external validation | With corrected reference identities, the boundary GAN merged 90.66% of touching pairs and matching merged 88.50%. The difference was −2.15 percentage points (95% interval −4.59 to +0.37). Matching increased correct pair recovery by 0.79 points and isolated splits by 6.90 points. | [Corrected manuscript (PDF)](research/kromp_manuscript.pdf) · [Paired results](results/kromp_comparison/long/paired.csv) · [Protocol](research/kromp_protocol.md) |
| Bilkent external validation | The original Kromp estimate informed a target of 28% of the training contrast, fixed before the annotation correction. On 35 measurable Bilkent fields, it reduced mean absolute contrast error from 0.0983 to 0.0573. It failed the joint criterion for merges, recovery and splits. | [Study report](research/weak_transfer_report.md) · [Protocol](research/weak_transfer_protocol.md) · [Audit](results/weak_transfer/audit.json) |

The segmenter predicts foreground and inner boundaries. A fixed watershed assigns instance IDs. A merge means one prediction covers at least half of each of two touching references. Correct pair recovery requires two distinct one-to-one matches, each with intersection-over-union of at least 0.50. These definitions allow a missed nucleus to be distinguished from a successful separation.

The Kromp scores incorporate a retrospective annotation correction. In the Wilms field, 55 positive TIFF values represent 102 visible nuclei. Comparing the TIFFs with their source SVGs also identified collisions in two other test fields. The correction preserves every released foreground pixel. The audit records each source element, its overlap with each TIFF value, and the resulting instance ID. [Field audit](results/kromp_comparison/cohort/audit_fields.csv) · [Object mapping](results/kromp_comparison/cohort/audit_objects.csv) · [Sensitivity to field inclusion](results/kromp_comparison/identity_sensitivity.csv)

## Quick start

Clone the repository and create a Python 3.12 environment. Activate the environment before running the remaining commands.

```sh
git clone https://github.com/Adwaithpv/nuclei-gan-augmentation.git
cd nuclei-gan-augmentation
```

| Platform | Create environment | Activate |
|---|---|---|
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Linux or macOS | `python3.12 -m venv .venv` | `source .venv/bin/activate` |

For CPU inference on Windows or Linux, install the CPU build of PyTorch first. On macOS, install `torch==2.8.0` from the default package index. The reproduction guide includes the CUDA installation used for training.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c configs/constraints.txt -e ".[test]"
python -m nuclei --help
```

### Segment an image with a saved model

Replace `path/to/field.tif` with a 2D grayscale microscopy image. This command runs on CPU with the checked-in binary-GAN-augmented segmenter. It writes a labelled `instances.tif` and a `measurements.csv` with one row per predicted nucleus.

```sh
python -m nuclei predict results/bbbc039/main/n25/r1/B/segmenter.pt path/to/field.tif --out runs/prediction --device cpu
```

To use the scale-aware decoder, pair the calibration with one of the three long-schedule C segmenters. It accepts a new grayscale field without annotations.

```sh
python -m nuclei predict results/contrast_study_long/n10/r1/C/segmenter.pt path/to/field.tif --refinement results/contact_refinement/calibration.json --out runs/refined --device cpu
```

To generate synthetic fluorescence, supply a 2D integer mask with background zero and a distinct positive ID for each nucleus.

```sh
python -m nuclei render results/weak_study/n10/r1/W/renderer.pt path/to/instances.tif --out runs/rendered.tif --device cpu
```

## Reproduce the research

The [reproduction guide](REPRODUCING.md) covers dataset preparation, scoring from frozen weights, training from scratch, figure generation and verification. To run the unit and regression tests, use `python -m pytest -q`.

| Location | Contents |
|---|---|
| [nuclei/](nuclei/) | Data loaders, renderer and segmenter training, instance metrics, inference and audits |
| [configs/](configs/) | Study configuration and reference dependency versions |
| [research/](research/) | Prespecified protocols, manuscripts and report typesetting |
| [results/](results/) | Frozen weights and hashes, training selections, per-field scores, pair outcomes and figures |
| [tests/](tests/) | Regression tests for data handling, model training, metrics and external evaluation |

## Data and attribution

Preparation commands fetch the full datasets from their providers. The repository includes selected BBBC039 examples used to reproduce figures. Source attribution and terms for the microscopy data are listed below.

- **BBBC039v1.** Hoechst-stained U2OS fields from Caicedo and colleagues, distributed under CC0 through the Broad Bioimage Benchmark Collection. [Dataset](https://bbbc.broadinstitute.org/BBBC039) · [Caicedo et al.](https://doi.org/10.1002/cyto.a.23863) · [Ljosa et al.](https://doi.org/10.1038/nmeth.2083)
- **Kromp fluorescence nuclei.** The public collection and its original full-field annotations are distributed under CC0. [BioStudies S-BSST265](https://www.ebi.ac.uk/biostudies/studies/S-BSST265) · [Kromp et al.](https://doi.org/10.1038/s41597-020-00608-w)
- **Bilkent NucleusSegData, extended edition.** The authors provide the fluorescence images and manual annotations for research purposes. We used their official Huh7 and HepG2 test partitions. [Dataset and terms](https://www.cs.bilkent.edu.tr/~gunduz/downloads/NucleusSegData/) · [Arslan et al.](https://doi.org/10.1109/TMI.2013.2255309) · [Koyuncu et al.](https://doi.org/10.1002/cyto.a.23594)
