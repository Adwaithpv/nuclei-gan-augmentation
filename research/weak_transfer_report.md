# Can weaker synthetic contact contrast separate touching nuclei without causing extra splits?

External validation on the Bilkent Huh7 and HepG2 fluorescence microscopy collections

**Weakening synthetic contact contrast reduced false splits but increased merges on the fresh test.** The adapted renderer (W) reproduced contact intensity more closely than the boundary GAN (C). Its downstream segmenter merged 95.42% of touching pairs and recovered both nuclei in 1.04%, compared with 93.26% and 3.19% for C. The prespecified joint criterion failed.

## Results on real images

All 36 official test fields contributed touching pairs. Together they contained 2,203 annotated nuclei, 715 eligible touching pairs and 1,010 fully visible isolated nuclei. The HepG2 fields contributed 462 touching pairs and the Huh7 fields contributed 253. The primary estimates give the two cell lines equal weight.

| Endpoint | Boundary GAN | Adapted | Difference in points | 95% line interval |
|---|---:|---:|---:|---:|
| Touching pairs merged | 93.26% | 95.42% | +2.16 | +1.35 to +2.97 |
| Both nuclei recovered | 3.19% | 1.04% | −2.15 | −3.76 to −0.54 |
| Isolated nuclei split | 6.48% | 1.72% | −4.77 | −4.79 to −4.74 |

The differences had the same directions in Huh7 and HepG2. Fixing the two lines and resampling whole fields gave 95% intervals of +0.34 to +4.28 points for merges, −4.08 to −0.56 for recovery and −7.01 to −2.72 for splits. The three fitted repeats had merge effects of +2.59, −3.48 and +7.37 points. The adaptation improved count MAE from 37.57 to 25.40 nuclei per field and instance F1 from 0.397 to 0.494.

![Figure 1. The filled diamond gives the equal-line mean difference between the adapted and boundary-GAN segmenters. Open markers show the two line-specific effects. The horizontal bars resample paired fields within each line and assume those fields are independent.](../results/weak_transfer/effects.png)

Across 2,145 pair-by-fit observations (715 pairs × three repeats), W avoided 68 C merges. It recovered both nuclei in 18, one in 33 and neither in 17. It introduced 78 new merges, including 33 cases that C had correctly separated. Both models merged the same pair in 1,975 observations. The fixed watershed recovered both nuclei for all 715 pairs when supplied with the true foreground and boundary maps.

<!-- page -->

## Did the renderer produce weaker contacts?

The U2OS validation contacts had a mean flank-minus-seam intensity difference of 0.133. The original Kromp analysis estimated 0.037 across 27 fields, giving the 0.28 multiplier used to train these frozen models. After the Bilkent evaluation, a correction to Kromp instance identities changed the Kromp mean to 0.0417 across 28 fields. These are distinct from the Bilkent fields scored here. W used the historical 0.28 multiplier for every signed training target. The full fluorescence image supplied the reconstruction target. [Kromp identity correction](kromp_manuscript.md)

On the 48 geometry-selected U2OS validation contacts, the mean attenuated target was 0.0372 and W produced 0.0400. C produced 0.0754 and the earlier full-strength matching renderer (M) produced 0.1609. Mean absolute error against the attenuated target was 0.0259 for W, 0.0648 for C and 0.1237 for M. Against the original microscope contrast, the corresponding errors were 0.1065, 0.0993 and 0.0791. The adaptation therefore achieved the intended change in source-image appearance.

On Bilkent, 35 of the 36 test fields contributed a geometry-selected contact. Their real mean gap was 0.0365. W rendered a mean gap of 0.0469, C rendered 0.1006 and M rendered 0.1682. The corresponding mean absolute errors were **0.0573, 0.0983 and 0.1374**. These estimates give the selected fields and fitted repeats equal weight. The lower W error transferred to the fresh cohort even though recovery of real touching pairs declined.

![Figure 2. Blue-channel microscope crop and three renderings of exactly the same pair. Gold marks the seam, teal the flanks. The case is the first geometrically eligible test field by ID, shown for the first fitted repeat and a common intensity scale.](../results/weak_transfer/diagnostics/contact.png)

**Weak contacts.** Of the 715 primary pairs, 457 had sufficient seam and flank pixels for contrast measurement. On 263 weak contacts (absolute observed gap at most 0.05), C merged 99.51% and W merged 98.95% by equal-line weighting. Across 789 weak pair-by-fit observations, W recovered both nuclei once and C never recovered both. Among the 194 stronger measurable contacts, correct recovery fell from 1.38% to 0.43%. The remaining 258 pairs contributed to the primary analysis.

## Interpretation

The adaptation made the synthetic seam resemble the microscope image more closely, and the segmenter split fewer isolated nuclei. The application requires it also to distinguish two real nuclei sharing a weak boundary. The larger F1 and smaller count error concealed worse performance on that task. On these lines, a single transferable contrast multiplier was insufficient to accomplish all three goals.

<!-- page -->

## Design and reproducibility

**Matched training.** Each adapted renderer (W) used a width-8 U-Net conditioned on foreground, instance boundary and normalized interior distance. Its objective combined the conditional GAN loss, 100 times paired image L1 and 25 times the smooth L1 error on the attenuated contact target (transition 0.05). The seam required eight safe shared edges, eight flank pixels on each side and an eight-pixel crop margin. Flanks lay 3–6 pixels inside each nucleus from the seam. We averaged the two sides equally. The comparator C was the frozen boundary GAN trained without the auxiliary term. The full-strength contact-matching renderer M was used only for the image-intensity check.

We matched C's three seeded ten-field BBBC039 training sets, architectures, initializations, data draws and optimization settings. Each downstream update used one real and one rendered crop. All three pairs of fits used 800 renderer and 1,000 segmenter updates on CUDA. Checkpoint selection used the same 50 additional labelled U2OS validation fields and IoU-0.50 instance F1. Watershed and segmentation thresholds were fixed before testing. [BBBC039](https://bbbc.broadinstitute.org/BBBC039) · [Earlier Kromp study](kromp_manuscript.md)

**Fresh cohort.** The extended Bilkent release provides manually annotated Hoechst-stained liver cancer cells. We preserved the blue channel of the published RGB JPEGs and original instance IDs in the full-field annotation matrices, normalized each field at its 1st and 99.8th intensity percentiles, and scored at its native resolution. The release's 25 training fields supplied annotation-format checks. A whole-field hash and rotated/reflected thumbnail screen flagged zero of 18,849 comparisons within Bilkent and against BBBC039 and Kromp. The screen can miss crops of the same image. [Dataset and named splits](https://www.cs.bilkent.edu.tr/~gunduz/downloads/NucleusSegData/) · [Arslan et al., 2013](https://doi.org/10.1109/TMI.2013.2255309) · [Koyuncu et al., 2018](https://doi.org/10.1002/cyto.a.23594)

**Endpoints.** A touching pair shared a horizontal or vertical edge with neither reference nucleus touching the image border. A merge required a single predicted instance to cover at least half of each reference's area. Correct recovery required two distinct one-to-one matches at intersection-over-union of at least 0.50. A split counted a complete, isolated reference containing at least half of each of two or more predicted objects. Count error and instance F1 used the entire field.

**Uncertainty and decision.** The pre-scoring protocol in commit `fa6d710` required the 95% upper bound for the merge difference to fall below zero, the lower bound for recovery to exceed zero, and the upper bound for splits to be at or below zero. All differences are W minus C. Metrics average fields within lines, then weight cell lines and the three paired repeats equally. We used 10,000 paired bootstrap draws, seed 2713. With two available lines, the primary percentile endpoints reduce to the two observed line effects. A second interval fixes the two lines and resamples fields within them. Donor and batch identities were unavailable. Neither interval quantifies variability across other cell lines or across newly trained models.

**Materials.** The repository contains the W and C checkpoints, source checksums, field and pair records, transitions and the independently reconstructed counts. [Protocol](weak_transfer_protocol.md) · [Reproduction commands](../README.md) · [Primary differences](../results/fresh_comparison/paired.csv)
