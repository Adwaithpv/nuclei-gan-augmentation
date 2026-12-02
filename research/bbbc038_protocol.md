# Frozen BBBC038 external test

## Question

Does the Bilkent-calibrated scale- and intensity-aware decoder reduce merges, improve correct recovery of both touching nuclei and avoid extra splits on independent fluorescence acquisitions in the 2018 Data Science Bowl? The baseline uses the original watershed with the three BBBC039 long-schedule boundary-GAN-trained segmenters. Each decoder receives the same field and the same probability maps for a given fit. Keep all checkpoints, normalizations, settings and endpoint definitions from the published comparison at Git revision `3ddb4f3bba3eba8b46bfac1a3eef6b43e4075849`.

## Cohort selection before inspecting outcomes

Stage 1 test is the primary cohort. Before inspecting any predictions, declare the labeled stage 2 test images a separate replication. Keep the two analyses separate regardless of outcome. Some projects appear in both stages of Broad's workbook. Also report stage 2 restricted to projects absent from stage 1 test as a sensitivity analysis. Use official image files and instance-level solution rows. Omit decoys and retain zero-contact fields wherever an endpoint has an eligible denominator. The earlier, prediction-free count of 1,098 touching pairs in 53 grayscale stage 1 images motivated this test.

For each stage, identify source experiments using the original released metadata, slide or acquisition information, or identity matches to author-distributed images. Record the kind of evidence for each assignment. A unique reconstruction from the official split, native dimensions and acquisition/stain information must reconcile with the source counts. Unresolvable alternatives stay documented. Check the identified sources against BBBC039 training and the earlier Bilkent, Kromp and Aitslab material, and screen for duplicate images. Keep acquisitions with verified fluorescence and sufficiently resolved independence in the primary comparison. Report unresolved subsets separately. Gray pixels alone cannot establish either acquisition modality or independence. Cohort adjudication uses no predictions.

## Endpoints and decision

Score fully visible, distinct annotated objects sharing a horizontal or vertical edge in the native masks. Score a merge when one prediction covers at least half of each reference. Score correct recovery when two distinct predictions each match their respective nucleus with intersection-over-union of at least 0.50 under whole-field one-to-one matching. Apply the published split metric to isolated, fully visible references. Report how often an avoided merge became two good matches.

Pair by field and trained fit. Average the three repeat effects and give equal weight to fields within a source experiment, then equal weight to eligible experiments. Use the previous paired cluster bootstrap with 10,000 draws and seed 2713. Report 95% intervals, pooled counts and field-weighted sensitivity. A full pass requires an upper merge-difference bound below zero, a lower recovery-difference bound above zero, and an upper split-difference bound at or below zero. Use field-level results descriptively when source clusters are unresolved, and disclose how many acquisition units inform each interval. No BBBC038 data enter training or calibration.

Source files and study design are available from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC038) and the [Data Science Bowl paper](https://doi.org/10.1038/s41592-019-0612-7).
