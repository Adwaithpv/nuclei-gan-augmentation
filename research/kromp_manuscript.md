# Does matching fluorescence contrast at touching nuclei prevent segmentation merges?

External validation of synthetic training images from a low-label fluorescence microscopy study

## Abstract

**Question.** Two annotated nuclei can share a bright interface or a dark valley. Does training an image generator to reproduce the observed intensity difference at these interfaces help a separate segmenter recover both nuclei on another dataset?

**Design.** Four conditional generators trained on identical subsets of ten annotated U2OS fields provided half of the segmentation training crops. We compared a foreground-only GAN, a boundary-conditioned GAN, generic contour sharpening and signed contact-contrast matching. We froze three fitted repeats per arm under each of two training schedules before evaluating the official Kromp test fields. The primary outcome was the change in the fraction of touching pairs merged by the matching arm relative to the boundary GAN.

**Results.** The 37 Kromp fields contained 1,307 eligible touching pairs. Under the primary training schedule, the group-weighted merge rate was 77.73% with matching and 80.02% with boundary conditioning. The difference was −2.29 percentage points (95% interval −4.69 to +0.16). Matching reduced merges relative to the binary GAN and sharpening control in the multiplicity-adjusted comparisons. Correct separation rose from 1.20% to 2.00% against the boundary GAN. Isolated-nucleus splits rose from 14.73% to 20.45%, and absolute count error rose from 54.57 to 63.40 per field.

**Interpretation.** Contact-contrast matching changed which errors the segmenter made. Evidence for fewer merges depended on the comparator and training length. The compact run gave essentially the same merge rate as the boundary GAN. Whole-field counting improved under the compact schedule and worsened on average under the primary schedule.

## Motivation

The practical unit of error in a crowded field can be a single pair. A predictor may outline most foreground pixels correctly and still count two adjacent nuclei as one. The BBBC039 benchmark established instance-level evaluation in fluorescence microscopy. NuSeT demonstrated that synthetic augmentation and a watershed-based system could improve the separation of touching nuclei. Kromp and colleagues also evaluated synthetic augmentation on complex immunofluorescence preparations. [Caicedo et al.](https://doi.org/10.1002/cyto.a.23863) · [NuSeT](https://doi.org/10.1371/journal.pcbi.1008193) · [Kromp et al. benchmark](https://doi.org/10.1109/TMI.2021.3069558)

Sharp-GAN and Enhanced Sharp-GAN introduced contour regularization in histopathology synthesis. Here the target for a generated interface is the signed contrast measured at that particular contact in its paired fluorescence image. We test whether the generator learns that target, then measure merges and correct separations on real external images. [Sharp-GAN](https://arxiv.org/abs/2110.14709) · [Enhanced Sharp-GAN](https://arxiv.org/abs/2301.10187)

<!-- page -->

## Study design

**Development data.** BBBC039 contains 200 Hoechst-stained U2OS fields with instance annotations. Each repeat used a seeded subset of ten of the 100 published training fields. Fifty additional labelled validation fields supplied checkpoint selection. The same validation set motivated the contrast measure in earlier development work. In that audit, 48 fields had an eligible pair. Mean real flank-minus-seam intensity was 0.133 on the normalized 0–1 scale and four selected contacts had zero or negative contrast. [BBBC039 dataset](https://bbbc.broadinstitute.org/BBBC039) · [Development audit](contact_study.md)

**External data.** We used all 37 official test fields from the Kromp release, which also contains 42 training fields. Label IDs came from the authors' full-field masks. We verified the archive and individual TIFF hashes, matched image and mask shapes and preserved native pixels. The archive supplies magnification and preparation metadata. Specimen identity was recoverable for eight test fields from three single-patient tissue-section categories. For the other 29 we grouped fields by diagnosis and preparation across modalities. A whole-image comparison used pixel hashes and normalized 32 × 32 thumbnails under eight rotations/reflections. No candidate exceeded the 0.98 correlation threshold or shared an exact hash across 15,800 cross-dataset and 3,081 within-Kromp comparisons. [Dataset description](https://doi.org/10.1038/s41597-020-00608-w) · [Source files](https://www.ebi.ac.uk/biostudies/studies/S-BSST265)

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

## External merge rates

**Endpoint.** We enumerated all distinct reference pairs sharing at least one horizontal or vertical edge, omitting any pair in which either reference nucleus touched the image border. A merge required one predicted instance to cover at least half the area of each reference nucleus. A correct separation required two globally distinct one-to-one matches at intersection-over-union (IoU) of at least 0.50. A pair could escape a merge even if neither nucleus was detected. All segmenters used identical per-field intensity normalization, foreground and boundary thresholds of 0.5, and fixed watershed postprocessing.

**Estimation.** We averaged field rates within each specimen or diagnosis/preparation group, then gave eligible groups and fitted repeats equal weight. Intervals are percentiles from 10,000 paired group resamples (seed 2713), conditional on these fits. For three long-schedule merge contrasts we also report 98.33% marginal intervals, a Bonferroni familywise adjustment. Fields without eligible pairs contribute to whole-field metrics. Raw numerators, denominators, alternate weightings and per-repeat values accompany this report. [Analysis plan locked before external predictions](kromp_protocol.md)

The 37 fields contained 5,086 annotated nuclei, including 4,589 clear of the image border. Thirty-two fields contributed 1,307 touching pairs across eight groups. Five fields had no eligible pair. Neuroblastoma cell-line cytospins contributed 715 pairs, over half of the pooled denominator. Equal group weighting therefore answers a different question from pooling all pairs.

| Primary comparison | Difference in merges (points) | 95% interval | Adjusted 98.33% interval |
|---|---:|---:|---:|
| Matching minus boundary | −2.29 | −4.69 to +0.16 | −5.13 to +0.66 |
| Matching minus binary | −1.81 | −3.02 to −0.73 | −3.32 to −0.55 |
| Matching minus sharpening | −2.93 | −4.93 to −1.41 | −5.51 to −1.19 |

The three primary-schedule M-minus-C repeat differences were −2.46, −4.68 and +0.28 points. Six of eight source groups favored matching, one favored the boundary GAN and one was tied. Omitting one group at a time put the mean effect between −3.14 and −1.59 points. Weighting fields equally gave −2.78 points. Pooling all eligible pairs gave −3.85 points.

![Figure 1. Change in the merge rate from each comparator to contrast matching, in percentage points. The long schedule is primary.](../results/kromp_comparison/figures/merge_effects.png)

**Training-length sensitivity.** Compact merge rates were 81.14% (M), 81.22% (C), 82.35% (B) and 81.86% (S). The compact M-minus-C effect was −0.09 points (95% interval −1.82 to +1.58). Differences versus binary and sharpening were −1.21 (−2.77 to −0.22) and −0.72 (−1.59 to +0.08) points, respectively. Compact count MAE fell by 35.27 nuclei per field against C (−46.49 to −23.74), and instance F1 rose by 0.029 (+0.005 to +0.051). These secondary results show how strongly the choice of training length affected counts.

<!-- page -->

## What changed at an individual contact?

Across 3,921 pair-by-fit observations (1,307 pairs × three repeats), both models merged 2,977 and both avoided a merge on 541. Matching avoided 277 merges made by the boundary GAN and introduced 126 merges on pairs the boundary GAN had left unmerged. Of the 277 avoided merges, **95 (34.3%) recovered both reference nuclei**, 129 recovered one, and 53 recovered neither. Conversely, the boundary GAN had correctly separated 33 of the 126 pairs newly merged by matching. These are counts of repeated predictions on the same images.

![Figure 2. Real Kromp image crops with the two reference outlines in gold and teal. Pink outlines show predicted instances intersecting the pair. Each row is the first disagreement in its direction for repeat 1, in field and label order. These examples illustrate outcomes.](../results/kromp_comparison/transitions/disagreements.png)

| Primary renderer | Pairs merged (%) | Both matched (%) | Isolated nuclei split (%) | Count MAE per field | Instance F1 |
|---|---:|---:|---:|---:|---:|
| Binary GAN | 79.54 | 0.94 | 11.08 | 56.09 | 0.394 |
| Boundary GAN | 80.02 | 1.20 | 14.73 | 54.57 | 0.368 |
| Contour sharpening | 80.66 | 0.88 | 12.35 | 50.29 | 0.393 |
| Contrast matching | 77.73 | 2.00 | 20.45 | 63.40 | 0.356 |

These are equal-group estimates. Isolated splits counted a fully visible, non-touching reference with at least two predicted pieces each at least half contained within it (2,780 eligible references). Relative to C, M increased correct pair separation by 0.79 points (nominal 95% interval +0.18 to +1.53), isolated splits by 5.73 points (−0.38 to +13.50) and count MAE by 8.83 nuclei (−6.78 to +27.64). Instance F1 changed by −0.012 (−0.046 to +0.018). With annotation-derived foreground and boundaries, the same watershed merged 0.11% of pairs and correctly separated 99.79%. This positive control shows that the reference pairs are largely recoverable from accurate maps.

<!-- page -->

## Did the renderer learn the intensity target?

Each renderer received two inputs for one geometry-selected contact per eligible field. The first retained both instance IDs. In the second, the two nuclei shared one ID at exactly the same foreground pixels. We measured the absolute error of the intact rendered gap against the microscope image and the change in gap following the ID edit. We selected contacts by a seeded hash of their IDs before examining intensities. The eligible contacts have longer visible interfaces than many of the pairs in the external merge analysis.

The geometry rule admitted 48 of 50 BBBC039 validation fields and 27 of 37 Kromp test fields, with six of the eight Kromp groups represented. The mean observed gap was 0.133 in U2OS and 0.037 in Kromp. Four of 48 U2OS contacts and ten of 27 Kromp contacts had a zero or negative gap.

| Primary renderer | U2OS rendered gap | U2OS absolute gap error | Kromp rendered gap | Kromp absolute gap error |
|---|---:|---:|---:|---:|
| Binary GAN | −0.002 | 0.140 | −0.001 | 0.059 |
| Boundary GAN | 0.075 | 0.099 | 0.099 | 0.092 |
| Contour sharpening | 0.154 | 0.086 | 0.158 | 0.139 |
| Contrast matching | 0.161 | 0.079 | 0.127 | 0.120 |

Entries are means over selected fields and all three fitted repeats, in normalized intensity units. Matching reduced mean absolute error against the boundary GAN on source validation by 0.0202 (nominal paired 95% interval for M minus C, −0.0378 to −0.0019). On Kromp the equal-field difference in the table was +0.0279. Giving each of the six groups equal weight yielded +0.0082 (−0.0203 to +0.0382). The binary generator returned pixel-identical images for every ID edit. Its small mean gap happened to be closer to the weak external signal on these contacts.

![Figure 3. In this Kromp cryosection the microscope shows gradual intensity variation across the annotated interface. Sharpening and matching draw a darker seam between flatter interiors. Gold marks the seam and teal the flanks. The example uses the first eligible field by ID, repeat 1 and a common grayscale.](../results/kromp_comparison/fidelity/kromp_example.png)

The auxiliary loss altered all matching and sharpening fits. Matching incurred a positive penalty on 679–740 of 800 updates per long fit. Sharpening did so on 94–556 updates. The mean unweighted penalties were 0.0532 and 0.00060, respectively. The control therefore compares two operational objectives with the same coefficient but different strengths in practice. A narrower comparison of the information supplied by each target would also need to match their effective gradient strengths.

<!-- page -->

## Interpretation and scope

Matching the signed contrast at annotated contacts improved source-domain rendering fidelity. On external images it produced fewer merges than the binary GAN and contour sharpening under the primary schedule. The boundary-GAN comparison remained compatible with a modest benefit and a small increase in merges. The binary generator had the lowest mean external contact-contrast error and still merged more pairs than matching. Across these four methods, a low scalar error on synthetic contacts was an unreliable guide to which segmenter would separate real nuclei.

The external gap distribution offers one explanation worth testing. Darker seams were more common in the selected U2OS contacts, and the matching renderer exaggerated their average depth on Kromp. A segmenter trained on those seams could split more structures when foreground or texture differs. The experiment measured changes after intervening on renderer training. It does not identify which image features mediated those changes.

![Figure 4. Source-group and repeat-specific effects of matching versus boundary conditioning. The group labels describe the available specimen or acquisition metadata.](../results/kromp_comparison/figures/group_effects.png)

**Generalization.** This experiment transfers from one cell line and staining protocol to one public external collection. Several source groups contain few fields. Diagnosis/preparation labels can pool different donors or obscure correlation between fields. The intervals describe variation among the available groups and cannot quantify a population of independently sampled patients. Changing the training subset and network initialization together limits attribution of repeat variation. The released masks reflect the original annotation eligibility criteria, so apparent false positives can include excluded structures. Unknown physical pixel sizes also affect the meaning of a fixed 3–6 pixel distance across microscopes.

**Scope of the comparison.** All four segmenters used the same small architecture, postprocessing and synthetic fraction. The study isolates changes to the renderer in that setting. Determining whether any of these GANs improves on real-only augmentation on Kromp, or whether a larger segmentation model benefits, requires its own matched comparison. Any follow-up method chosen using these results needs independent confirmation.

<!-- page -->

## Data and reproducibility

The analysis uses public, previously released microscopy images. The repository includes accessions, archive and image checksums, training selections, all 24 renderers and 24 segmenters, and the code to reconstruct every table and figure. The pre-scoring plan is preserved in commit `fa9c99a`, the supplementary diagnostic definitions in `01eaa86`, and the weights in `5ec07c0`. The external fields retained their published split and annotated identities. [Reproduction instructions](../README.md) · [Kromp / BioStudies S-BSST265](https://www.ebi.ac.uk/biostudies/studies/S-BSST265) · [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)

The external results are under `results/kromp_comparison/`. Within that directory, `long/fields.csv` contains the 444 primary field-by-fit rows, and `long/paired.csv` records the corresponding effects and intervals. The compact schedule uses the same file structure. The `fidelity/` and `transitions/` directories contain the rendered contrast measurements and the joint outcomes of individual reference pairs. The independent verification report is `audit.json`.

## References

Caicedo JC et al. Evaluation of deep learning strategies for nucleus segmentation in fluorescence images. Cytometry Part A, 2019. [doi.org/10.1002/cyto.a.23863](https://doi.org/10.1002/cyto.a.23863)

Isola P, Zhu JY, Zhou T, Efros AA. Image-to-image translation with conditional adversarial networks. CVPR, 2017. [arXiv:1611.07004](https://arxiv.org/abs/1611.07004)

Yang L et al. NuSeT: A deep learning tool for reliably separating and analyzing crowded cells. PLOS Computational Biology, 2020. [doi.org/10.1371/journal.pcbi.1008193](https://doi.org/10.1371/journal.pcbi.1008193)

Kromp F et al. An annotated fluorescence image dataset for training nuclear segmentation methods. Scientific Data, 2020, 7, 262. [doi.org/10.1038/s41597-020-00608-w](https://doi.org/10.1038/s41597-020-00608-w)

Kromp F et al. Evaluation of deep learning architectures for complex immunofluorescence nuclear image segmentation. IEEE Transactions on Medical Imaging, 2021, 40, 1934–1949. [doi.org/10.1109/TMI.2021.3069558](https://doi.org/10.1109/TMI.2021.3069558)

Butte S, Wang H, Xian M, Vakanski A. Sharp-GAN: Sharpness loss regularized GAN for histopathology image synthesis. 2021. [arXiv:2110.14709](https://arxiv.org/abs/2110.14709)

Butte S, Wang H, Vakanski A, Xian M. Enhanced Sharp-GAN for histopathology image synthesis. IEEE International Symposium on Biomedical Imaging, 2023. [doi.org/10.1109/ISBI53787.2023.10230516](https://doi.org/10.1109/ISBI53787.2023.10230516)
