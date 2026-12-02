# Recovering touching nuclei with the boundary-GAN segmenter

The scale-aware decoder recovered both members of 44.12% of touching pairs on the Bilkent test fields, up from 3.19% with the original decoder. It also reduced merges and isolated splits. This establishes an engineering improvement on these two cell lines after calibration on their training split. The independent Aitslab test had nine eligible contacts. Its estimates favored the new decoder on all three outcomes, but its intervals reached zero for merges and recovery. [Protocol](contact_refinement_protocol.md) · [Pre-inference freeze](../results/contact_refinement/freeze.json)

## What changed

The boundary GAN supplies synthetic images during training. At inference, the original U-Net predicts foreground and inner-boundary probabilities on a microscope image. Its watershed normally starts from connected pixels with low predicted boundary probability. Two touching nuclei with a weak boundary can then share one starting region.

The new decoder estimates a typical nucleus radius from the foreground distance transform. It looks for distinct local maxima using distance from the object edge, the predicted boundary probability and the smoothed fluorescence intensity. The estimated radius sets how far apart two peaks must be to start separate regions. The chosen settings also use fluorescence to refine the foreground. Both decoders received identical images and probabilities from the same three frozen networks. No manual input is needed on a new image. [Implementation](../nuclei/contact_refinement.py)

We chose among 24 settings on 25 official Bilkent training fields. The selected decoder used intensity weight 0.55, peak prominence 0.08, and minimum spacing of 0.8 estimated radii. Leaving out individual training fields gave the same selected performance. The later Bilkent comparison is retrospective because the previous models' test behavior informed the design. All ten fields in the independent Aitslab test split were selected before examining model outputs. The ten fields represent five plates from a single U2OS screen. [Calibration and all candidates](../results/contact_refinement/calibration_candidates.csv) · [Cohort inventory](../results/contact_refinement/cohort/fields.csv)

## Outcomes against the original decoder

Differences below are new minus original, in percentage points. A merge requires a single prediction to cover at least half of each touching nucleus. Correct recovery requires two distinct matches, each at IoU ≥ 0.50. Isolated splits measure fragmentation of a fully visible reference nucleus with no touching neighbor. Field rates were averaged within cell line or plate, then across eligible groups and three fixed model fits. Intervals resample groups in pairs. With two Bilkent cell lines they describe the observed lines and fitted models.

| Test cohort and outcome | Original | New | Difference (95% interval) |
|---|---:|---:|---:|
| Bilkent · merges | 93.26% | 44.42% | −48.84 (−60.40 to −37.28) |
| Bilkent · both recovered | 3.19% | 44.12% | +40.93 (+26.97 to +54.89) |
| Bilkent · isolated splits | 6.48% | 0.24% | −6.24 (−6.62 to −5.87) |
| Aitslab · merges | 100.00% | 86.11% | −13.89 (−41.67 to 0.00) |
| Aitslab · both recovered | 0.00% | 1.39% | +1.39 (0.00 to +4.17) |
| Aitslab · isolated splits | 0.17% | 0.00% | −0.17 (−0.51 to 0.00) |

On 36 Bilkent fields, 715 pairs and 1,010 isolated nuclei were eligible. Instance F1 rose from 0.397 to 0.801 and count MAE fell from 37.57 to 6.65 nuclei per field. Across 2,145 pair-by-fit observations, the decoder avoided 1,014 original merges. It recovered both nuclei in 685, one in 257 and neither in 72; it introduced three merges. Each physical pair appears three times. [Bilkent estimates](../results/contact_refinement/bilkent/paired.csv) · [Pair transitions](../results/contact_refinement/bilkent/transition_totals.csv)

On Aitslab, all ten fields contributed to whole-field metrics. Five fields across four plates had eligible contact pairs, and 382 isolated nuclei were eligible. Instance F1 rose from 0.051 to 0.232. Of 27 pair-by-fit observations, four original merges were avoided. Both nuclei were recovered in one, neither in three, and no new merges occurred. The two strict bounds for fewer merges and better recovery reached zero. The prespecified joint criterion was therefore unconfirmed. [Aitslab estimates](../results/contact_refinement/external/paired.csv) · [Pair transitions](../results/contact_refinement/external/transition_totals.csv)

![Selected successes on the two cohorts showing the microscopy, annotated pair and two decoders](../results/contact_refinement/examples.png)

These examples show the first qualifying pair per cohort where the original decoder merged the nuclei and the new decoder recovered both. The Aitslab example was the only such pair-by-fit observation. Aitslab microscopy and annotations are by Malou Arvidsson, Salma Kazemi Rashed and Sonja Aits, under CC BY 4.0. Bilkent microscopy is from the authors’ NucleusSegData collection for research use. [Aitslab release](https://doi.org/10.5281/zenodo.6657260) · [Bilkent release](https://www.cs.bilkent.edu.tr/~gunduz/downloads/NucleusSegData/)

## Transfer to the corrected Kromp annotations

After the primary test, we applied the same frozen decoder to all 37 previously studied Kromp test fields. This post-hoc stress test used the corrected TIFF-to-SVG instance identities and original eight specimen or diagnosis/preparation groups. Merges fell from 90.66% to 57.35% (−33.31 points, 95% interval −50.69 to −18.00), correct recovery rose from 1.32% to 23.64% (+22.32, +8.99 to +40.78), and isolated splits fell from 12.30% to 4.00% (−8.30, −13.63 to −3.78). All three bounds met the original directional criteria. The eight merge point estimates all favored refinement. The comparison reproduced every one of the 111 original field-by-fit records.

There were 1,321 eligible touching pairs. Across 3,963 pair-by-fit observations, the decoder avoided 1,480 original merges and introduced 49. It recovered both nuclei after 841 of the avoided merges. Instance F1 rose from 0.394 to 0.691. The remaining 57.35% merge rate documents substantial room for improvement. [Post-hoc freeze](../results/contact_refinement/kromp/freeze.json) · [Paired results](../results/contact_refinement/kromp/paired.csv) · [Source-group effects](../results/contact_refinement/kromp/within_group_effects.csv) · [Verification](../results/contact_refinement/kromp/audit.json)

## Could tuning the original decoder explain the gain?

A separate control used the same 25 training fields, three fits, 24 parameter combinations and selection rule to tune the original watershed. It selected foreground threshold 0.65, boundary threshold 0.25 and minimum area 12 pixels. Compared directly with this tuned control, the new decoder on Bilkent reduced merges by 46.96 points (95% interval −57.62 to −36.31), increased recovery by 39.93 points (+26.51 to +53.34), and reduced isolated splits by 2.30 points (−2.96 to −1.63). On Aitslab, the tuned original still merged every eligible pair, and the comparison with the new decoder remained inconclusive on merges and recovery. [Matched calibration control](../results/contact_refinement/threshold_control/report.md)

## Does changing only the GAN augmentation help?

A separate arm kept the original decoder and fitted three segmenters using the same ten-field BBBC039 subsets, original frozen C renderers, training budgets and validation selection. The synthetic slot combined the GAN output with aligned image texture from the training crop. Joint image-and-label resizing varied apparent nucleus size. Each fit received 1,000 real and 1,000 synthetic crops. The scale and texture settings were fixed before the fresh cohort was scored.

On Bilkent, these training changes reduced merges by 10.96 points (95% interval −11.45 to −10.47) and improved correct recovery by 5.31 points (+2.70 to +7.93), but increased isolated splits by 2.74 points (+2.28 to +3.20). On Aitslab, merges changed by −1.39 points, recovery by +1.39 and isolated splits by +0.24. This arm missed the joint criterion on both cohorts. The Bilkent improvement on all three outcomes came from the decoder experiment. The texture and scale interventions were tested together. [Bilkent training-arm results](../results/texture_scale/scores/bilkent/paired.csv) · [Aitslab training-arm results](../results/texture_scale/scores/external/paired.csv)

## Scope and reproduction

The five Aitslab plates share an acquisition and annotation workflow. Aitslab and BBBC039 also share the U2OS lineage. The supplementary Fluo-N2DL-HeLa release provided 36 gold segmentation frames, but complete native-field annotations could not be verified under the declared inclusion rule, so those images contributed no model scores. [Supplementary reference audit](../results/contact_refinement/cohort/ctc_feasibility/decision.json)

The released tables retain each field, fitted repeat and reference pair. An independent calculation reproduced the primary intervals from the saved records. All 108 original Bilkent field-by-fit counts matched the earlier release. The reproduction guide includes a single-image inference command, calibration, scoring and the separate synthetic-augmentation refit. [Aitslab audit](../results/contact_refinement/external/audit.json) · [Bilkent audit](../results/contact_refinement/bilkent/audit.json) · [Replay guide](../REPRODUCING.md)
