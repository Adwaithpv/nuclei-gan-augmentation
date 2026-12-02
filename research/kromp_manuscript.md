# Does matching fluorescence contrast at touching nuclei prevent segmentation merges?

External validation of synthetic training images from a low-label fluorescence microscopy study

## Abstract

**Question.** Two annotated nuclei can share a bright interface or a dark valley. Does training an image generator to reproduce the observed intensity difference at these interfaces help a separate segmenter recover both nuclei on another dataset?

**Design.** Four conditional generators trained on identical subsets of ten annotated U2OS fields provided half of the segmentation training crops. We compared a foreground-only GAN, a boundary-conditioned GAN, generic contour sharpening and signed contact-contrast matching. We froze three fitted repeats per arm under each of two training schedules before evaluating the official Kromp test fields. The primary outcome was the change in the fraction of touching pairs merged by the matching arm relative to the boundary GAN.

**Results.** The 37 Kromp fields contained 1,321 eligible touching pairs. Under the primary schedule, the group-weighted merge rate was 88.50% with matching and 90.66% with boundary conditioning. The difference was −2.15 percentage points (95% interval −4.59 to +0.37). Correct recovery of both nuclei changed from 1.32% to 2.11%. Isolated-nucleus splits changed from 12.30% to 19.20%, and mean absolute count error from 54.56 to 63.39 nuclei per field.

**Interpretation.** The corrected primary comparison is compatible with a modest reduction or a small increase in merges versus the boundary GAN. Matching recovered both nuclei slightly more often and increased false splits among isolated nuclei. Only the contrast with contour sharpening excluded zero after adjustment for the three merge comparisons.

## Motivation

The practical unit of error in a crowded field can be a single pair. A predictor may outline most foreground pixels correctly and still count two adjacent nuclei as one. The BBBC039 benchmark established instance-level evaluation in fluorescence microscopy. NuSeT demonstrated that synthetic augmentation and a watershed-based system could improve the separation of touching nuclei. Kromp and colleagues also evaluated synthetic augmentation on complex immunofluorescence preparations. [Caicedo et al.](https://doi.org/10.1002/cyto.a.23863) · [NuSeT](https://doi.org/10.1371/journal.pcbi.1008193) · [Kromp et al. benchmark](https://doi.org/10.1109/TMI.2021.3069558)

Sharp-GAN and Enhanced Sharp-GAN introduced contour regularization in histopathology synthesis. Here the target for a generated interface is the signed contrast measured at that particular contact in its paired fluorescence image. We test whether the generator learns that target, then measure merges and correct separations on real external images. [Sharp-GAN](https://arxiv.org/abs/2110.14709) · [Enhanced Sharp-GAN](https://arxiv.org/abs/2301.10187)

<!-- page -->

## Study design

**Development data.** BBBC039 contains 200 Hoechst-stained U2OS fields with instance annotations. Each repeat used a seeded subset of ten of the 100 published training fields. Fifty additional labelled validation fields supplied checkpoint selection. The same validation set motivated the contrast measure in earlier development work. In that audit, 48 fields had an eligible pair. Mean real flank-minus-seam intensity was 0.133 on the normalized 0–1 scale and four selected contacts had zero or negative contrast. [BBBC039 dataset](https://bbbc.broadinstitute.org/BBBC039) · [Development audit](contact_study.md)

**External data.** We used all 37 official Kromp test fields. The release also contains 42 training fields. We verified source checksums and matched the native image and mask dimensions. Eight test fields came from three single-patient tissue-section categories. For the other 29 we grouped fields by diagnosis and preparation across modalities. A whole-image comparison used pixel hashes and normalized 32 × 32 thumbnails under eight rotations/reflections. No candidate reached the 0.98 correlation threshold or shared an exact hash across 15,800 cross-dataset and 3,081 within-Kromp comparisons. [Dataset description](https://doi.org/10.1038/s41597-020-00608-w) · [Source files](https://www.ebi.ac.uk/biostudies/studies/S-BSST265)

### Renderer interventions

Every generator used a width-8 U-Net, a conditional patch discriminator and a reconstruction term of 100 times the mean absolute image error. Input channels and additional penalties were as follows.

| Renderer | Conditioning | Additional penalty |
|---|---|---|
| B · Binary GAN | Foreground and two zero channels | None |
| C · Boundary GAN | Foreground, instance boundary, normalized interior distance | None |
| S · Contour sharpening | Same three channels as C | Penalize a whole-contour intensity gap below 0.10 |
| M · Contrast matching | Same three channels as C | Match each eligible contact's observed signed gap |

For M, the seam comprises pixels on either side of a shared edge, excluding outer contours and three-object junctions. The flanks lie 3–6 pixels from the seam inside the two nuclei. Each side contributes half the weight. We required at least eight safe shared edges, eight flank pixels on each side, and an eight-pixel crop margin. We compared generated and observed gaps on exactly the same support. S used the entire inner contour and a 3–6 pixel interior band of each eligible complete object. Both penalties used smooth L1 with transition 0.05 and weight 25. We averaged first within eligible crops and then across them.

**Matched training.** All fits used 256 × 256 crops, batch size two, Adam and the same GPU. The renderer learning rate was 0.0006 and the segmentation learning rate was 0.001. One real and one frozen-renderer crop formed each segmentation update. Seeds 3971–3973 fixed initialization, source-field sampling and transforms across arms. The primary schedule used 800 renderer and 1,000 segmentation updates. The compact sensitivity run used 160 and 200. We selected the segmenter with the higher pooled BBBC039 validation instance F1 at the midpoint or end of each run. Mean selected primary validation F1 was 0.836 (B), 0.816 (C), 0.839 (S) and 0.826 (M).

<!-- page -->

## Correction to the Kromp reference identities

The first public analysis used one nucleus per positive TIFF value. The Wilms test field, `otherspecimen_3`, contains 55 such values. In 47 cases the value labels two distinct nuclei. Comparing the native TIFF foreground with the authors’ SVG outlines establishes 102 visible identities in the field, consistent with the 102 nuclei in the published dataset description. The two zooms below show one confirmed collision. [Dataset description](https://pmc.ncbi.nlm.nih.gov/articles/PMC7419523/) · [First public analysis](https://github.com/Adwaithpv/nuclei-gan-augmentation/tree/53890baa1e532de82b52efc813dda05eaa9db779/results/kromp_comparison)

![Two distinct nuclei on the original Wilms fluorescence image carry the same released TIFF value. Colored boxes locate the two zooms, whose contours follow the decoded visible masks.](../results/kromp_comparison/figures/wilms_identity.png)

We compared the source annotation layer and the released mask in every field. Two further test fields contain connected TIFF regions spanning more than one source object. In these fields, the TIFF and vector outlines also disagree at some pixels. We kept the TIFF foreground fixed. Within a reused value, the visible source geometry determined ownership where the two formats agreed. Remaining pixels were assigned to the nearest supported object of that value, with ties resolved by SVG order. A sensitivity analysis drops these two fields. SVG shapes with no released foreground contribute no scored nucleus.

| Test field | Positive TIFF values | Decoded visible identities |
|---|---:|---:|
| Wilms tissue, `otherspecimen_3` | 55 | 102 |
| HaCaT cytospin, `normal_40` | 71 | 74 |
| Neuroblastoma cell-line cytospin, `otherspecimen_1` | 265 | 269 |

In `Ganglioneuroblastoma_8`, SVG polygon 158 owns all three islands of TIFF value 88. Its 12 visible pixels count as one nucleus. Across the 79 fields, 76 retained their partitions. All 25,856,656 foreground pixels were preserved, with 443 pixels assigned by nearest source support in `normal_40` and 135 in `otherspecimen_1`. [Per-field audit](../results/kromp_comparison/cohort/audit_fields.csv) · [Object mapping](../results/kromp_comparison/cohort/audit_objects.csv)

The correction matters for the merge definition. When two distant objects share a reference ID, the denominator for 50% coverage includes both objects. In Wilms, the original long-schedule merge estimate was 8.70% for both renderers. After correction it was 94.05% for the boundary GAN and 95.24% for matching. Wilms carries one eighth of the primary weight, which explains most of the increase in both overall merge estimates.

<!-- page -->

## External merge rates

**Endpoint.** We enumerated all distinct reference pairs sharing at least one horizontal or vertical edge, omitting any pair in which either reference nucleus touched the image border. A merge required one predicted instance to cover at least half the area of each reference nucleus. A correct separation required two globally distinct one-to-one matches at intersection-over-union (IoU) of at least 0.50. A pair could escape a merge even if neither nucleus was detected. All segmenters used identical per-field intensity normalization, foreground and boundary thresholds of 0.5, and fixed watershed postprocessing.

**Estimation.** We averaged field rates within each specimen or diagnosis/preparation group, then gave eligible groups and fitted repeats equal weight. Intervals are percentiles from 10,000 paired group resamples (seed 2713), conditional on these fits. For three long-schedule merge contrasts we also report 98.33% marginal intervals, a Bonferroni familywise adjustment. Fields without eligible pairs contribute to whole-field metrics. Raw numerators, denominators, alternate weightings and per-repeat values accompany this report. [Analysis plan locked before external predictions](kromp_protocol.md)

The 37 fields contained 5,140 visible reference identities, including 4,642 clear of the image border. Of the 37 fields, 32 contributed 1,321 eligible touching pairs across eight groups. Neuroblastoma cell-line cytospins contributed 721 pairs, over half of the pooled denominator. Each of the eight groups contributes equally to the primary estimate.

| Primary comparison | Difference in merges (points) | 95% interval | Adjusted 98.33% interval |
|---|---:|---:|---:|
| Matching minus boundary | −2.15 | −4.59 to +0.37 | −5.10 to +0.84 |
| Matching minus binary | −1.49 | −2.90 to −0.0005 | −3.25 to +0.37 |
| Matching minus sharpening | −3.05 | −4.95 to −1.71 | −5.55 to −1.53 |

The three primary-schedule M-minus-C repeat differences were −2.53, −4.68 and +0.75 points. Six of eight groups had fewer merges with matching and two had more. Omitting one group at a time yielded mean effects ranging from −2.99 to −1.44 points. Weighting fields equally gave −2.79 points and pooling all eligible pairs gave −3.81 points.

![Figure 1. Change in the merge rate from each comparator to contrast matching, in percentage points. The long schedule is primary.](../results/kromp_comparison/figures/merge_effects.png)

**Training-length sensitivity.** Compact merge rates were 91.27% (M), 91.65% (C), 93.26% (B) and 92.60% (S). The compact M-minus-C effect was −0.38 points (95% interval −2.14 to +1.38). Differences versus binary and sharpening were −1.99 (−3.72 to −0.49) and −1.33 (−2.63 to −0.19) points. Against C, compact count MAE changed by −36.68 (−46.89 to −26.29) nuclei per field and instance F1 by +0.030 (+0.006 to +0.052).

<!-- page -->

## What changed at an individual contact?

Across 3,963 pair-by-fit observations (1,321 pairs × three repeats), both models merged 3,075 and both avoided a merge on 483. Matching avoided 278 merges made by the boundary GAN and introduced 127 merges on pairs the boundary GAN had left unmerged. Of the 278 avoided merges, **95 (34.2%) recovered both reference nuclei**, 130 recovered one, and 53 recovered neither. The boundary GAN had correctly separated 34 of the 127 newly merged pairs. A reference pair contributes once per fitted repeat.

![Figure 2. Real Kromp image crops with the two reference outlines in gold and teal. Pink outlines show predicted instances intersecting the pair. Each row is the first disagreement in its direction for repeat 1, in field and label order. These examples illustrate outcomes.](../results/kromp_comparison/transitions/disagreements.png)

| Primary renderer | Pairs merged (%) | Both matched (%) | Isolated nuclei split (%) | Count MAE per field | Instance F1 |
|---|---:|---:|---:|---:|---:|
| Binary GAN | 89.99 | 1.39 | 9.36 | 57.12 | 0.420 |
| Boundary GAN | 90.66 | 1.32 | 12.30 | 54.56 | 0.394 |
| Contour sharpening | 91.55 | 0.99 | 9.75 | 50.82 | 0.418 |
| Contrast matching | 88.50 | 2.11 | 19.20 | 63.39 | 0.379 |

These are equal-group estimates. Among 2,808 fully visible isolated references, a split required two predicted pieces each at least half contained within the nucleus. Relative to C, M changed correct pair recovery by +0.79 (+0.18 to +1.53) points, isolated splits by +6.90 (+2.10 to +14.09) points and count MAE by +8.83 (−6.78 to +27.64) nuclei. Instance F1 changed by −0.014 (−0.047 to +0.014). With annotation-derived foreground and boundaries, the same watershed merged 0.11% of pairs and correctly separated 99.79%.

<!-- page -->

## Did the renderer learn the intensity target?

For one contact per eligible field, we rendered the original mask and an edit that gave both nuclei one ID while preserving the foreground. We measured the intact gap error against microscopy and the change after editing. A seeded hash selected among pairs with sufficiently long interfaces.

The correction admitted Wilms and changed the selected pair in `normal_40` and `otherspecimen_1`. Mean real Kromp contrast rose from 0.0370 (27 fields) to 0.0417 (28 of 37 fields, seven groups). U2OS averaged 0.133 across 48 of 50 validation fields. Nine Kromp and four U2OS contacts had zero or negative contrast.

| Primary renderer | U2OS rendered gap | U2OS absolute gap error | Kromp rendered gap | Kromp absolute gap error |
|---|---:|---:|---:|---:|
| Binary GAN | −0.002 | 0.140 | 0.002 | 0.060 |
| Boundary GAN | 0.075 | 0.099 | 0.100 | 0.090 |
| Contour sharpening | 0.154 | 0.086 | 0.158 | 0.134 |
| Contrast matching | 0.161 | 0.079 | 0.126 | 0.113 |

Entries are means over selected fields and three fitted repeats, in normalized intensity units. Matching changed absolute gap error relative to the boundary GAN by −0.0202 (−0.0378 to −0.0019) on source validation. On Kromp the equal-field difference was +0.0233. Weighting the 7 represented groups equally gave +0.0041 (−0.0201 to +0.0309). Intervals are nominal paired 95% intervals. The binary generator returned pixel-identical images for every ID edit.

![Figure 3. In this Kromp cryosection the microscope shows gradual intensity variation across the annotated interface. Sharpening and matching draw a darker seam between flatter interiors. Gold marks the seam and teal the flanks. The example uses the first eligible field by ID, repeat 1 and a common grayscale.](../results/kromp_comparison/fidelity/kromp_example.png)

Matching incurred a positive penalty on 679–740 of 800 updates per long fit. Sharpening did so on 94–556. Mean unweighted penalties were 0.0532 and 0.00060, respectively. The two penalties thus had different effective strengths despite sharing a coefficient.

<!-- page -->

## Interpretation and scope

Matching improved source rendering fidelity. In the original release, the adjusted merge intervals excluded zero against binary conditioning and contour sharpening. Only the sharpening comparison retained that result. Against boundary conditioning, correct recovery rose, false splits increased, and the merge interval includes zero. The binary generator had the lowest external contrast error but merged more pairs than matching.

The original M-minus-C merge estimate was −2.29 points (−4.69 to +0.16). Excluding the two fields with inferred pixel assignments gives −1.98 (−4.33 to +0.44). Excluding Wilms as well gives −2.44 (−4.91 to +0.23). [Field-exclusion sensitivity](../results/kromp_comparison/identity_sensitivity.csv)

The matching renderer exaggerated average seam depth on Kromp. Whether those darker seams led the downstream segmenter to split more isolated nuclei remains an open question.

![Figure 4. Source-group and repeat-specific effects of matching versus boundary conditioning. The group labels describe the available specimen or acquisition metadata.](../results/kromp_comparison/figures/group_effects.png)

**Generalization.** This experiment transfers from one cell line and staining protocol to one public external collection. Several source groups contain few fields. Diagnosis/preparation labels can pool different donors or obscure correlation between fields. The intervals describe variation among the available groups and cannot quantify a population of independently sampled patients. Changing the training subset and network initialization together limits attribution of repeat variation. The released masks reflect the original annotation eligibility criteria, so apparent false positives can include excluded structures. Unknown physical pixel sizes also affect the meaning of a fixed 3–6 pixel distance across microscopes.

**Scope of the comparison.** All four segmenters used the same small architecture, postprocessing and synthetic fraction. The study isolates changes to the renderer in that setting. Determining whether any of these GANs improves on real-only augmentation on Kromp, or whether a larger segmentation model benefits, requires its own matched comparison. Any follow-up method chosen using these results needs independent confirmation.

<!-- page -->

## Data and reproducibility

The analysis uses public microscopy images. The repository includes archive and source-file checksums, training selections, 24 frozen renderers and 24 frozen segmenters. The pre-scoring plan is preserved in commit `fa9c99a`, the supplementary diagnostics in `01eaa86`, and the weights in `5ec07c0`. The correction retained the official split and links each decoded identity to its original TIFF value and source element. The 7,818 decoded identities across the archive differ from the 7,813 nuclei reported in the dataset paper. Counting equal-valued connected components also yields 7,813, but it splits an overpainted object and misses connected value collisions. The audit inventories all 7,866 SVG elements, including 42 without exportable points, four fully hidden by later outlines, and two with no overlap with TIFF foreground. [Reproduction instructions](../REPRODUCING.md) · [Identity audit](../results/kromp_comparison/cohort/identity_audit.json) · [Kromp archive](https://www.ebi.ac.uk/biostudies/studies/S-BSST265) · [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)

The external results are under `results/kromp_comparison/`. Within that directory, `long/fields.csv` contains the 444 primary field-by-fit rows, and `long/paired.csv` records the corresponding effects and intervals. The compact schedule uses the same file structure. The `fidelity/` and `transitions/` directories contain the rendered contrast measurements and the joint outcomes of individual reference pairs. The independent verification report is `audit.json`.

## References

Caicedo JC et al. Evaluation of deep learning strategies for nucleus segmentation in fluorescence images. Cytometry Part A, 2019. [doi.org/10.1002/cyto.a.23863](https://doi.org/10.1002/cyto.a.23863)

Isola P, Zhu JY, Zhou T, Efros AA. Image-to-image translation with conditional adversarial networks. CVPR, 2017. [arXiv:1611.07004](https://arxiv.org/abs/1611.07004)

Yang L et al. NuSeT: A deep learning tool for reliably separating and analyzing crowded cells. PLOS Computational Biology, 2020. [doi.org/10.1371/journal.pcbi.1008193](https://doi.org/10.1371/journal.pcbi.1008193)

Kromp F et al. An annotated fluorescence image dataset for training nuclear segmentation methods. Scientific Data, 2020, 7, 262. [doi.org/10.1038/s41597-020-00608-w](https://doi.org/10.1038/s41597-020-00608-w)

Kromp F et al. Evaluation of deep learning architectures for complex immunofluorescence nuclear image segmentation. IEEE Transactions on Medical Imaging, 2021, 40, 1934–1949. [doi.org/10.1109/TMI.2021.3069558](https://doi.org/10.1109/TMI.2021.3069558)

Butte S, Wang H, Xian M, Vakanski A. Sharp-GAN: Sharpness loss regularized GAN for histopathology image synthesis. 2021. [arXiv:2110.14709](https://arxiv.org/abs/2110.14709)

Butte S, Wang H, Vakanski A, Xian M. Enhanced Sharp-GAN for histopathology image synthesis. IEEE International Symposium on Biomedical Imaging, 2023. [doi.org/10.1109/ISBI53787.2023.10230516](https://doi.org/10.1109/ISBI53787.2023.10230516)
