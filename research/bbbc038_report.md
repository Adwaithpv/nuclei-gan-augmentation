# External validation on BBBC038 fluorescence images

**With all settings frozen, the new decoder merged fewer touching pairs, recovered both nuclei more often and reduced the average isolated-split rate in both official test stages.** Both stages passed the prespecified three-part test when source projects were weighted equally. The evidence for fewer isolated splits is marginal in stage 1. When stage 2 is restricted to projects entirely absent from stage 1, the estimated merge reduction remains sizable, with an interval that includes a small increase.

| Cohort and outcome | Boundary GAN with original decoder | Same models with new decoder | Change in percentage points (95% project interval) |
|---|---:|---:|---:|
| Stage 1 · touching pairs merged | 84.77% | 55.14% | −29.64 (−41.99 to −17.75) |
| Stage 1 · both nuclei correctly recovered | 5.17% | 22.97% | +17.80 (+9.63 to +26.25) |
| Stage 1 · isolated nuclei falsely split | 1.81% | 1.38% | −0.430 (−1.016 to −0.005) |
| Stage 2 · touching pairs merged | 73.47% | 49.04% | −24.43 (−43.49 to −3.31) |
| Stage 2 · both nuclei correctly recovered | 12.54% | 36.88% | +24.35 (+6.24 to +42.19) |
| Stage 2 · isolated nuclei falsely split | 15.58% | 12.08% | −3.51 (−5.64 to −1.63) |

Rounding uses the underlying estimates. Absolute rates and changes are weighted equally across eligible source projects. [Stage 1 estimates](../results/contact_refinement/bbbc038/analysis/stage1/effects.csv) · [Stage 2 estimates](../results/contact_refinement/bbbc038/analysis/stage2/effects.csv)

![Changes in merge, recovery and split rates with project-level estimates and paired 95% intervals](../results/contact_refinement/bbbc038/effects.png)

## Where the errors changed

Across three fixed fits, stage 1 had 815 baseline merges avoided and 57 new merges. The new decoder recovered both nuclei in 443 of the avoided merges (54.4%), one in 318 and neither in 54. Stage 2 had 308 merges avoided and 30 new merges. Of the 308, both nuclei were recovered in 156 (50.6%), one in 102 and neither in 50. These counts are pair-by-fit observations. A physical pair contributes once per fit. [Stage 1 transitions](../results/contact_refinement/bbbc038/analysis/stage1/transitions.csv) · [Stage 2 transitions](../results/contact_refinement/bbbc038/analysis/stage2/transitions.csv)

The lower split rate includes changes in both directions. Stage 1 introduced 13 isolated splits and prevented 19. Stage 2 introduced 18 and prevented 55. In stage 1, resampling individual fields gives a split-change interval of −2.74 to +1.38 percentage points. The data support a much firmer conclusion for recovery than for isolated splits in that stage. [Isolated split transitions](../results/contact_refinement/bbbc038/analysis/isolated_split_changes.csv) · [Stage 1 uncertainty](../results/contact_refinement/bbbc038/analysis/stage1/effects.csv)

## What was tested

The boundary GAN generated augmented examples for training three U-Net segmenters on BBBC039. For each image and each fit, both methods received the same foreground and boundary probability maps. The baseline watershed uses the original segmentation settings. The new decoder uses image intensity and estimated nucleus size to choose watershed markers. Its parameters were selected earlier on the Bilkent training partition. The checkpoints, preprocessing, calibration and decision rule were frozen for this evaluation. [Protocol](bbbc038_protocol.md) · [Original calibration](../results/contact_refinement/calibration.json)

## Which images counted

We used the original microscope images and Broad's instance annotations. Each official run-length encoding defines one object. We decoded in native image coordinates, preserved separate labels, and checked field dimensions, disjoint foreground and the number of objects against the solution tables. We excluded the 2,913 stage 2 decoy entries. [Broad data and solutions](https://bbbc.broadinstitute.org/BBBC038)

Broad released per-project metadata. Its table identifies its stage 1 test images as “validation” and stage 2 as “test”. We reconstructed field membership from the metadata using project sizes, object counts, mean nucleus areas, signal-to-noise ratios and foreground/background intensity ratios computed by the authors' method. We mapped the published small- and large-fluorescence classes back to these projects. For 12 stage 1 fields we could also identify the original BBBC018 DNA image and crop position. Four stage 1 images with identical red, green and blue values traced to a histology project. The earlier grayscale count included those four. [Original paper](https://doi.org/10.1038/s41592-019-0612-7) · [Authors' analysis notebooks](https://github.com/carpenterlab/2019_caicedo_dsb) · [Stage 1 project reconciliation](../results/bbbc038_provenance/projects.csv) · [BBBC018 image matches](../results/bbbc038_provenance/bbbc018_original_matches.csv)

| Reference inventory | Stage 1, primary | Stage 2, replication |
|---|---:|---:|
| Official images with annotations | 65 | 106 |
| Verified fluorescence images | 49 | 68 |
| Source projects represented | 9 | 12 |
| Verified images with at least one eligible contact | 34 | 34 |
| Source projects with eligible contacts | 8 | 12 |
| Fully visible touching pairs, counted by field | 1,050 | 319 |
| Fully visible isolated nuclei | 915 | 683 |

The verification identifies source projects. Twelve BBBC018 samples also have direct original-image matches. Two stage 1 singleton fields match their published project statistics, but a 519-pixel crop dimension exceeds the 512-pixel original dimension in the metadata. We cannot reconstruct their physical parent images. For a stricter check, we separately summarize projects for which the authors supplied an explicit dye and the 12 direct crop matches. These are descriptive checks on subsets of the same test.

Stage 2 contains 16 additional fluorescence images that fit the Moscow project by shape and intensity. The released annotations contain one fewer nucleus than the project metadata reports. We kept these fields in a separate sensitivity analysis. [Stage 1 eligibility](../results/bbbc038_provenance/cohort.json) · [Stage 2 eligibility](../results/bbbc038_provenance/stage2/cohort.json) · [Stage 2 project reconciliation](../results/bbbc038_provenance/stage2/projects.csv)

BBBC039 came from the larger BBBC022 screen. Both held-out BBBC038 project inventories excluded that screen. We screened all 171 labeled fields against the earlier 200 BBBC039, 61 Bilkent, 79 Kromp and 10 Aitslab fields. Whole-image and crop searches flagged no cross-dataset match. The crop screen recovered all six transformed control images. It found two partially overlapping pairs of stage 2 images from the same source project. Each shared approximately 49,400 pixels. A separate analysis keeps one field from each overlapping pair. Project and image provenance support an external test. The source release generally does not identify individual donors, plates or parent images. [BBBC039 source](https://bbbc.broadinstitute.org/BBBC039) · [Project provenance](../results/bbbc038_provenance/provenance.json) · [Crop audit](../results/bbbc038_provenance/crop_audit.json)

## Scoring and uncertainty

A touching pair consists of two fully visible annotated nuclei that share an edge. A merge occurs when one prediction covers at least half of each nucleus. Correct recovery requires two distinct predictions, each matched to its reference with intersection-over-union of at least 0.50. An isolated nucleus counts as falsely split when at least two predictions each have half or more of their area inside it.

Each fit was paired with itself on the same field. We averaged the three fixed fits, weighted fields equally within each source project and then weighted eligible projects equally. Reported 95% intervals use 10,000 paired resamples of projects. Zero-contact fields can contribute isolated nuclei. The joint success rule requires evidence of fewer merges, more correct recoveries and an upper uncertainty bound of zero or less for extra splits. The stages have separate estimates. Additional comparisons address overlapping projects, known related source families, overlapping crops and the Moscow annotation discrepancy. [Analysis plan](../results/contact_refinement/bbbc038/analysis/plan.md)

## How far the result carries

Ten verified stage 2 projects, containing 62 images and 111 touching pairs, were absent from stage 1. In this subset, merges fell by 19.32 points (95% interval −41.21 to +3.73), recovery rose by 20.92 points (+1.62 to +40.63) and isolated splits fell by 4.21 points (−6.58 to −2.12). The merge interval leaves the three-part replication unresolved in these entirely new projects. On the full stage 2 set, three of 12 projects had more merges with the new decoder. [Stage 2 source projects](../results/contact_refinement/bbbc038/analysis/stage2/source_projects.csv) · [Separate decisions](../results/contact_refinement/bbbc038/analysis/stage2/analysis.json)

Grouping known related projects by source family preserved the three-part result in both stages. In stage 2 it also held after dropping one field per overlapping crop pair, and separately after including all 16 count-discrepant Moscow fields. Among projects with a named nuclear stain, the descriptive changes in merges, recovery and splits were −28.89, +26.36 and −0.43 points in stage 1 and −23.00, +27.86 and −5.70 in stage 2. The 12 BBBC018 fields matched to original microscope data showed changes of −28.81, +27.97 and −1.07 points. These 12 crops come from just three original images in one project. [Source-evidence sensitivity](../results/contact_refinement/bbbc038/analysis/source_evidence.csv) · [Stage 2 sensitivities](../results/contact_refinement/bbbc038/analysis/stage2/effects.csv)

All 1,026 field-by-fit-by-decoder results across the two labeled rosters were reconciled with the individual object records. Independent replay of both decoders on the first field of each verified source project in each stage reproduced 42 prediction rasters and their pair and split outcomes. [Stage 1 verification](../results/contact_refinement/bbbc038/analysis/stage1/analysis.json) · [Stage 2 verification](../results/contact_refinement/bbbc038/analysis/stage2/analysis.json) · [Reproduction commands](../REPRODUCING.md#replay-the-two-bbbc038-test-stages)
