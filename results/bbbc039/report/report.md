# Boundary-conditioned augmentation for nucleus segmentation

Does rendering an annotated nucleus layout improve segmentation and counting when labelled training fields are scarce? The primary outcomes are pooled instance F1 and mean absolute count error per complete field.

Completed main test evaluations total **21 of 21**. The validation pilot includes **4** completed runs. The study configuration is **BBBC039 limited-label study**.

Compute-limited experiment using a compact U-Net and a fixed training schedule. Interpret differences within this schedule.

Training used 256 × 256 crops, batches of 2 and U-Nets with base width 8. Each segmenter took 200 updates with validation every 100 updates and at the final step. Each renderer took 160 updates with L1 weight 100. The configured replacement fraction was 50% in the rendering arms.

## Methods and controls

BBBC039 contains Hoechst fluorescence fields from a single U2OS screen. Its published partitions separate source fields before cropping. Each budget limits the training fields available to both the renderer and segmenter. Labelled validation fields support checkpoint selection by highest pooled validation instance F1, retaining the earliest tie. [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)

Each arm uses the same downstream foreground-and-boundary U-Net and watershed procedure. Arm A transforms paired real images and masks. B renders the transformed foreground mask. C adds per-instance boundaries and normalized interior distances. D fits the same rich-input renderer with reconstruction loss alone. Within a repeat, the renderer arms substitute frozen-generator output for selected training crops from the same fields. The conditional adversarial objective follows pix2pix. Tasnadi and colleagues previously studied synthetic paired microscopy samples for segmentation. [Isola et al.](https://arxiv.org/abs/1611.07004) · [Tasnadi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10545934/)

Maximum-cardinality one-to-one matches use inclusive IoU thresholds of 0.50 and 0.75. F1 pools detections across fields within each repeat. Both masks empty yields F1 and pixel overlap of one. Area error averages absolute pixel-area differences among matched objects. A merge is one prediction covering at least half of each of two or more reference objects. A split is one reference covering at least half of each of two or more predictions. These diagnostics may overlap with unmatched detections. [Caicedo et al.](https://doi.org/10.1002/cyto.a.23863)

Values average the repeat-level estimates. Brackets give 95% percentile intervals from 1,000 bootstrap draws of entire fields (seed 2026). Each draw uses the same field IDs in every arm and repeat. Intervals describe field sampling conditional on the trained models. Between-repeat sample standard deviations are recorded in the tables when repeats permit.

## Held-out outcomes

| Training fields | Arm | Repeats | Test fields | Instance F1 [95% CI] | Count MAE [95% CI] |
|---:|---|---:|---:|---:|---:|
| 10 | A · Conventional | 3 | 50 | 0.804 [0.779, 0.825] | 19.48 [15.92, 23.71] |
| 10 | B · Binary GAN | 3 | 50 | 0.826 [0.802, 0.845] | 18.33 [15.28, 21.88] |
| 10 | C · Boundary GAN | 3 | 50 | 0.812 [0.786, 0.833] | 19.33 [16.13, 23.08] |
| 10 | D · Reconstruction | 3 | 50 | 0.823 [0.799, 0.842] | 17.33 [14.43, 20.65] |
| 25 | A · Conventional | 3 | 50 | 0.820 [0.797, 0.839] | 18.77 [15.26, 22.91] |
| 25 | B · Binary GAN | 3 | 50 | 0.834 [0.812, 0.852] | 16.81 [13.73, 20.26] |
| 25 | C · Boundary GAN | 3 | 50 | 0.821 [0.799, 0.840] | 17.51 [14.28, 21.29] |

### Paired differences

Each row subtracts the second arm from the first on the same fields and repeats. Higher F1 and lower count MAE favor the first arm.

| Training fields | Contrast | Paired repeats | Δ instance F1 [95% CI] | Δ count MAE [95% CI] |
|---:|---|---:|---:|---:|
| 10 | B-A | 3 | 0.021 [0.013, 0.028] | -1.15 [-2.31, 0.32] |
| 10 | C-A | 3 | 0.008 [-0.002, 0.016] | -0.15 [-1.35, 1.43] |
| 10 | C-B | 3 | -0.013 [-0.018, -0.009] | 0.99 [0.27, 1.85] |
| 10 | C-D | 3 | -0.011 [-0.016, -0.006] | 1.99 [1.17, 2.77] |
| 25 | B-A | 3 | 0.014 [0.009, 0.018] | -1.96 [-2.73, -1.07] |
| 25 | C-A | 3 | 0.001 [-0.002, 0.004] | -1.25 [-1.75, -0.75] |
| 25 | C-B | 3 | -0.013 [-0.016, -0.009] | 0.71 [0.13, 1.25] |

At 10 training fields, boundary-conditioned augmentation changed F1 by **+0.008** and absolute count error by **-0.15 nuclei per field** relative to conventional augmentation.

Adding explicit boundary and distance channels at 10 fields changed F1 by -0.013 and count MAE by +0.99 nuclei per field.

Adding adversarial loss to the boundary-conditioned renderer at 10 fields changed F1 by -0.011 and count MAE by +1.99 nuclei per field.

At 25 training fields, boundary-conditioned augmentation changed F1 by **+0.001** and absolute count error by **-1.25 nuclei per field** relative to conventional augmentation.

Adding explicit boundary and distance channels at 25 fields changed F1 by -0.013 and count MAE by +0.71 nuclei per field.

For the 10-field comparison, merges averaged 14.03 per field in A and 13.19 in C. Splits averaged 0.73 and 0.40, respectively.

For the 25-field comparison, merges averaged 13.23 per field in A and 13.16 in C. Splits averaged 0.48 and 0.75, respectively.

## Training cost and exposure

Wall-clock seconds sum over completed runs. Segmenter time includes checkpoint selection. Crop presentations count samples used to train the segmenter.

| Phase | Arm | Runs | Renderer seconds | Segmenter seconds | Real crops | Rendered crops |
|---|---|---:|---:|---:|---:|---:|
| main | A | 6 | 0.0 | 128.8 | 2400 | 0 |
| main | B | 6 | 55.0 | 133.9 | 1200 | 1200 |
| main | C | 6 | 65.3 | 140.9 | 1200 | 1200 |
| main | D | 3 | 28.6 | 76.5 | 600 | 600 |
| pilot | A | 4 | 0.0 | 157.8 | 1600 | 0 |

Main-study training used repeat 1 on CPU, repeat 2 on NVIDIA GeForce RTX 3050 Laptop GPU, repeat 3 on NVIDIA GeForce RTX 3050 Laptop GPU. The per-run table records the device alongside each timing.

## Figures

![Baseline learning curve](learning_curve.png)

Points show conventional augmentation on real validation fields. Shading and bars give field-bootstrap intervals.

![Generation quality](generation_quality.png)

Rows order saved training crops by intended nucleus count. Row labels give the median visible nucleus area in square pixels. The first panel shows supplied foreground, with gold boundaries and distance shading when available. Cyan marks intended foreground below the generated crop’s Otsu threshold. Pink marks bright pixels outside the intended foreground. Real and rendered fluorescence use the same normalized intensity scale.

![Segmentation failures](segmentation_failures.png)

Registered crops show reference outlines in teal and predictions in orange. Pink identifies the selected missed or split reference, or merged prediction. The missed panel favors the least covered unmatched reference. The split panel magnifies the example with the largest second fragment and marks each qualifying prediction with a pink cross. The crowded example centers on the greatest number of reference centroids within 45 pixels among the saved fields. Error panels illustrate cases and do not estimate their frequency.

## Interpretation limits

Fields share one screen, stain and cell line. Counts and areas describe visible nuclei. Model training, annotation choices and screen-to-screen variability introduce uncertainty beyond the field bootstrap. Synthetic crops inherit their source field and intended label. Agreement of a brightness heuristic with that label provides a visual check only.

The [per-run table](runs.csv) reports detection recall beside matched-object area error. The [density table](density.csv) groups real fields by annotated nuclei per megapixel. Cutoffs use the split's one-third and two-thirds quantiles, keeping equal densities together. The [field table](fields.csv) retains individual measurements. [Summary](results.csv) · [Paired differences](paired.csv) · [Figure examples](figure_examples.csv)

[Visual review of the saved training crops](<../generation_review.md>)
