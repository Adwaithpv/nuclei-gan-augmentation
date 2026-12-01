# Can matching contact contrast during synthesis reduce nucleus merges on independent fluorescence fields?

## Design locked before external scoring

The BBBC039 study motivates a signed intensity target at annotated contacts. This experiment trains all models on BBBC039 and evaluates transfer on the published Kromp test split. The primary schedule, comparison, endpoint and sign convention below were chosen before running any model on Kromp. This is a locally versioned analysis plan.

**Training.** Use the original three ten-field subsets and seeds 3971–3973. Within each repeat match field order, initialization, spatial transforms, intensity augmentation, U-Net architecture, batch size (2), training device (CUDA), crop size (256), renderer and segmentation updates, and validation access. Replace one half of downstream training crops with frozen-renderer images. Select segmenter checkpoints using BBBC039 validation F1 only. The primary schedule is 800 renderer and 1,000 segmenter updates with validation at 500 and 1,000. A secondary replication uses 160 and 200 updates with validation at 100 and 200. Both schedules start from scratch and both matrices freeze before Kromp prediction.

| Arm | Inputs | Renderer objective |
|---|---|---|
| B · binary | Foreground plus two zero channels | Conditional adversarial loss + 100 × paired image L1 |
| C · boundary | Foreground, instance boundary and interior distance | Same objective as B |
| S · sharpening | Same as C | C plus a generic penalty for weak contrast at nucleus contours |
| M · matching | Same as C | C plus an error term for signed contrast at touching nuclei |

In M, contrast is the difference between mean intensity 3–6 pixels inside the two nuclei and intensity along their shared seam, with equal weight on each side. Use the same eligible pixel sets in real and generated training crops and retain the observed sign. Average over eligible contacts within a crop. S compares each eligible nucleus's interior band with its entire inner contour and penalizes a deficit below a fixed gap of 0.10. Both use smooth L1 with transition 0.05 and weight 25 on a normalized 0–1 intensity scale. Average eligible crops equally and use zero auxiliary loss if there are none. The sharpening control adapts the published idea of encouraging contour contrast to fluorescence. [Sharp-GAN](https://arxiv.org/abs/2110.14709) · [Enhanced Sharp-GAN](https://arxiv.org/abs/2301.10187)

**External cohort.** Use all fields from the authors' official Kromp test split with corresponding fluorescence and full-field instance labels. Check the image-to-label basename and shape, source manifest, split coverage, duplicates, and overlap with BBBC039 before scoring. Record omissions and the available acquisition or specimen provenance. Use the published instance raster for 2D measurements. Overlapping polygons can have partially invisible borders. Apply the original per-field intensity normalization, native pixel spacing, fixed thresholds and watershed to all arms. Out-of-domain scale and annotation differences are part of this transfer setting. No Kromp model selection, fine-tuning or threshold search. [Dataset paper](https://www.nature.com/articles/s41597-020-00608-w) · [Data record](https://www.ebi.ac.uk/biostudies/studies/S-BSST265)

**Primary endpoint.** Enumerate all unordered pairs of complete reference nuclei sharing a horizontal or vertical pixel edge; remove pairs with either object touching the image border. A merge occurs when one predicted instance covers at least 50% of each reference. Within each field, compute the fraction of eligible pairs that are merged. Average fields within the highest documented common specimen or acquisition grouping, then give groups and trained repeats equal weight. Report the raw denominators and any groups or fields with no eligible pairs. If exact specimen identities are unavailable, disclose the grouping proxy, field-weighted and pair-pooled estimates, and limitations for biological generalization.

**Comparisons and uncertainty.** The primary effect is long-schedule M minus C on the merge rate; a negative value favors M. Also compare M with B and S. Resample the same groups across methods and repeats, report nominal 95% intervals and Bonferroni-adjusted intervals for the three long-schedule merge contrasts. Show per-group and per-repeat effects and leave-one-group-out sensitivity. Treat intervals as conditional on the fitted models and the available grouping. Report signs and precision even if results are unfavorable. The compact schedule and all remaining endpoints are secondary.

**Secondary endpoints and controls.** Report both members matched to distinct predictions at inclusive IoU 0.50, false splits among fully visible isolated nuclei, count MAE and instance F1. A lower merge rate can be obtained by missing nuclei or fragmenting them; interpret these outcomes together. Supply annotation-derived foreground and boundary maps to the fixed watershed as a positive control. For a mechanistic check, score intact generated-versus-real contrast on a deterministic subset of eligible contacts, keeping support and fields identical across renderers. A fidelity improvement alone supports a claim about rendering. A claim about counting or instance separation requires evidence from the real-image endpoints.

The Kromp results will be reported once under this design. A later method developed in response to these results would require a fresh confirmation cohort.

### Supplementary diagnostics specified while training

The primary plan above is preserved in commit `fa9c99a`. Before either schedule was scored on Kromp, we specified two supplementary analyses to help interpret its results.

For the rendering check, select one eligible pair per field using the earlier mask-only hash rule. Report equal-field marginal summaries and the paired difference in absolute gap error between M and each comparator. For these exploratory paired intervals, resample BBBC039 validation fields or the Kromp specimen/diagnosis-preparation groups, keeping methods and fitted seeds aligned. Use 10,000 draws, seed 2713 and nominal 95% intervals. The primary familywise intervals continue to refer to the three downstream merge comparisons.

For long-schedule M and C, count how often the two models disagree about a merge and how many reference nuclei in each such pair have a distinct one-to-one match. Pool these observations descriptively and identify the three appearances of a reference pair as repeated fits. Illustrate the first discordant pair in each direction for repeat 1, ordered by field and reference ID. The example-selection rule and the unchanged primary metrics allow readers to distinguish fewer recorded merges from recovery of both nuclei.
