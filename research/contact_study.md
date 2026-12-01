# Do synthetic fluorescence images preserve the boundary between touching nuclei?

## Research finding

The boundary-conditioned generator learned to change the appearance of a contact when two touching nuclei were given distinct identities. Under the original short training schedule, the intensity difference it produced was substantially smaller than the difference measured in the corresponding microscope images. The binary-mask generator, which cannot respond to this edit, had the higher overall segmentation F1 in the original study. A paper can therefore ask **when fidelity to a contact annotation helps a segmenter count the two nuclei correctly**. [Original held-out results](../results/bbbc039/report/report.md)

## What this adds to prior work

| Closest work | What it established | What this experiment adds |
|---|---|---|
| [Wang et al., pix2pixHD](https://tcwang0509.github.io/pix2pixHD/) | Instance-level control and editing of images synthesized from label maps. | A measured response to changing the identity relationship of two nuclei at identical foreground coordinates. |
| [Butte et al., Sharp-GAN](https://arxiv.org/abs/2110.14709) and [Enhanced Sharp-GAN](https://arxiv.org/abs/2301.10187) | Distance or skeleton conditioning and contour regularization can improve the appearance of touching nuclei in histopathology. | A local intervention on a frozen model and an intensity reference from the registered fluorescence image. |
| [Tasnadi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10545934/) and [Shen et al.](https://doi.org/10.3390/electronics15225384) | Synthetic microscopy augmentation, structure preservation, and controlled appearance variation under fixed spatial layouts have been evaluated. | A direct comparison of contact response, agreement with real contrast, and downstream separation of the same annotated pairs. |

The candidate contribution is this combination of measurements and controls. A targeted literature search found close precedents for individual components. Priority for the full combination still requires a broader, documented review before submission.

## A paired experiment with existing models

The primary development experiment was specified in local commit `27a144a` before measuring the outputs. It followed the completed augmentation study and the initial visual review. Of 50 published BBBC039 validation fields, 48 had an eligible contact. From 557 eligible pairs we selected one per field using a seeded hash of field and label IDs, independently of image intensity and model predictions. Each pair was evaluated with the same crop in all 15 frozen renderers, producing 720 paired measurements. [Protocol](contact_protocol.md) · [Field selection](../results/contact_audit/fields.csv)

For each pair, one input retains both IDs. In the other, both nuclei have the same ID. Both inputs have exactly the same foreground pixels. The boundary and distance maps are recomputed. The same pair of pixel regions is used in the real image and both renderings. **Contact contrast** is mean fluorescence 3–6 pixels inside the nuclei minus mean fluorescence along their shared interface, weighting each side equally. **Response** is intact-rendering contrast minus merged-rendering contrast. A positive response means that keeping separate IDs deepened the rendered valley. The real image supplies a reference for the intact layout only.

![Real image and a before-and-after merge in a geometry-selected validation field](../results/contact_audit/contact_example.png)

The example is the first eligible field in ID order, shown for the first 10-field boundary-GAN repeat. Both grayscale renders use the same intensity scale. The difference panel uses its own labelled color scale to reveal small changes.

| Labelled training fields | Renderer | Intact contrast | Response [95% field interval] | Mean absolute error against real contrast |
|---:|---|---:|---:|---:|
| 10 | Binary GAN | 0.0063 | 0 by construction | 0.1322 |
| 10 | Boundary GAN | 0.0414 | 0.0346 [0.0313, 0.0396] | 0.1103 |
| 10 | Reconstruction only | 0.0432 | 0.0357 [0.0324, 0.0405] | 0.1098 |
| 25 | Binary GAN | 0.0053 | 0 by construction | 0.1329 |
| 25 | Boundary GAN | 0.0287 | 0.0241 [0.0209, 0.0287] | 0.1170 |

Real contact contrast averaged **0.1330** [0.1073, 0.1575] on the normalized 0–1 intensity scale. Four of the 48 real contacts had zero or negative signed contrast. An unconditional rule that darkens every annotated contact would reward an incorrect appearance in these cases. Across all 288 binary-control pairs, merging the IDs changed zero output pixels. At 10 fields, the difference in response between the boundary GAN and reconstruction-only renderer was −0.00104 [−0.00219, +0.00004]. These two fitted methods had similar average sensitivity to the edit. [Field measurements](../results/contact_audit/contacts.csv) · [Paired estimates](../results/contact_audit/paired.csv)

![Contact response and fidelity across budgets and renderers](../results/contact_audit/contact_response.png)

Intervals resample fields after averaging over the same three fitted runs. The three 10-field boundary-GAN response estimates were **0.0005, 0.0532 and 0.0501**. The four synthetic crops that initially motivated this work came from the least responsive repeat. Merging changes distances within both nuclei, and normalization layers can transmit changes farther. In the 47 fields with remote foreground, its mean absolute intensity change was 0.00024 for the 10-field boundary GAN. The measured response is attributable to the joint encoding intervention. The individual contributions of its channels remain open. [Per-repeat estimates](../results/contact_audit/per_seed.csv) · [Complete summary](../results/contact_audit/summary.csv)

### Checking whether the compute backend explains the repeat gap

Repeat 1 originally trained on CPU and repeats 2 and 3 trained on CUDA. After observing their different contact responses, we refitted each 10-field boundary GAN on the opposite backend with exactly the same field subset, order, training seed and schedule. We evaluated all six models on CPU.

| Matched training repeat | CPU-trained response | GPU-trained response |
|---:|---:|---:|
| 1 | 0.00051 | 0.00046 |
| 2 | 0.05642 | 0.05324 |
| 3 | 0.04466 | 0.05011 |

The weak first repeat persisted on both backends. Backend choice affected individual estimates, but the original assignment alone cannot explain that repeat gap. Field subset and initialization still vary together across the three repeats. [Crossed estimates](../results/contact_backend/summary.csv) · [Refit provenance](../results/contact_backend/backend.json)

## Could the segmenters separate the same nuclei in the real images?

An exploratory readout applied all 21 frozen segmenters to the complete validation fields. Two distinct predictions had to match the two reference nuclei at IoU ≥ 0.50. A merge meant one prediction covered at least half of each reference nucleus. A missed or poorly outlined nucleus can also cause a separation failure.

| Training fields | Downstream training arm | Both nuclei matched | Pair merged |
|---:|---|---:|---:|
| 10 | Conventional | 6.25% | 93.06% |
| 10 | Binary GAN | 9.03% | 90.28% |
| 10 | Boundary GAN | 6.25% | 93.06% |
| 10 | Reconstruction only | 8.33% | 90.28% |
| 25 | Conventional | 4.86% | 94.44% |
| 25 | Binary GAN | 9.03% | 90.28% |
| 25 | Boundary GAN | 6.94% | 93.06% |

These rates describe one geometry-selected, sufficiently long contact in each of 48 eligible fields. They should not be extrapolated to every nucleus on a slide. The paired boundary-minus-binary difference in successful separation was −2.78 percentage points [−6.94, +0.69] at 10 fields and −2.08 [−6.25, +1.39] at 25 fields. The development evidence shows frequent merges even with visibly darker interfaces. It leaves the relative downstream performance of the two augmentation methods on these contacts uncertain. [Field outcomes](../results/contact_outcomes/field_outcomes.csv) · [Paired intervals](../results/contact_outcomes/paired_differences.csv)

As a positive control, we supplied the unchanged watershed with foreground and boundary maps derived from the real annotations. It separated **48 of 48** selected pairs and merged none. This establishes that the fixed postprocessing and matching rules can recover these pairs given ideal input maps. Both imperfect predicted maps and their interaction with fixed thresholds remain plausible explanations for the observed failures. [Positive control](../results/contact_outcomes/oracle.csv)

## The next experiment that could support publication

**Hypothesis.** Training a renderer to reproduce observed contact contrast will help a segmenter separate touching nuclei on real images. The binary generator provides a demanding downstream baseline.

For a real image *I*, instance map *M*, and eligible contact *c*, let *g(I, c)* denote the measured flank-minus-interface contrast. A candidate training loss is the mean of `Huber(g(G(M), c) − g(I, c))` over eligible contacts in each training field, averaging fields equally. This requires only the paired images and labels already allowed by that training budget. A dim contact and a bright contact can supply different targets even when both are annotated as touching.

1. **Test a signed contact loss.** On permitted real training crops, measure the same contrast at each eligible contact. Add a robust loss on the difference between rendered and observed contrast. Keep negative reference contrasts. Compare with the original rich-input GAN, binary GAN, a Sharp-GAN-style generic contour term adapted to fluorescence, and an equal-weight loss measured away from contacts. Use the same crop schedule and training updates in each arm. A mask alone may leave individual contrast unpredictable, so assess both paired error and the distribution of contrast across real and generated fields.
2. **Separate training instability from the method.** Cross initialization seeds with field subsets on one backend. Compare the compact 160-update renderer schedule with a longer matched schedule fixed using development data. Include reconstruction-only training. Report between-fit variation alongside specimen-level sampling intervals.
3. **Confirm on independent acquisitions.** Kromp et al. provide 79 expert-annotated fluorescence images containing 7,813 nuclei, including aggregates from tissue and cell-line preparations. Before examining outcomes, audit duplicate images and specimen identities, define how to handle overlapping or ambiguous polygons, and set flank distances in calibrated physical units or relative to nucleus size. Keep entire specimens or acquisition groups together. The external images have not been evaluated in this study. [Kromp et al.](https://www.nature.com/articles/s41597-020-00608-w) · [BioImage Archive](https://uk1s3.embassy.ebi.ac.uk/bia-integrator-data/pages/S-BIAD634.html)
4. **Make the biological measurement decide.** Lock the primary downstream endpoint as the proportion of eligible touching pairs merged into a single prediction on independent real images. Also report two-object detection, whole-field count error, foreground F1 or Dice, and false splits of isolated nuclei. Use paired comparisons by specimen or acquisition. A reduction in rendering error supports a fidelity claim. A reduction in downstream merges without harmful count or split errors supports an augmentation claim. Outcomes can support either contribution separately.

The original test set already informed the research direction. The validation fields also helped select the downstream segmenters. Both are development evidence for this follow-up. The independent cohort, longer-training control and training-loss comparison are the work still needed for a submission.

## Reproduction

From the repository root in the study environment, run the following commands. The data preparation command verifies the original archives. The audit reads validation images only and checks the renderer hashes against the original frozen matrix.

```powershell
python -m nuclei prepare
python -m nuclei.contact_audit
python -m nuclei.contact_outcomes
```

To reproduce the crossed-backend diagnostic, invoke `python -m nuclei.contact_backend --cpu-python PATH_TO_CPU_PYTHON` from a CUDA-enabled study environment. The second interpreter supplies the CPU-only PyTorch build and the same study dependencies. Hardware, versions and run settings are recorded in the refit provenance.
