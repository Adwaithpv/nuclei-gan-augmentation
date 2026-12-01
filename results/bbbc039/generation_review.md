# Review of boundary-conditioned training crops

One transformed crop was sampled per permitted training field before selection. The saved sample includes the lowest, middle and highest object counts and the smallest and largest median visible object areas, with overlapping selections retained once. The four crops come from the boundary-conditioned renderer in repeat 1 after 160 training updates. In the study's generation-quality figure, rows are ordered by intended nucleus count. Visual review compared each generated crop with its registered real image and conditioning maps on a common normalized fluorescence scale. The 99th percentiles use all pixels in each crop.

| Crop | Source field | Intended nuclei | Real 99th percentile | Generated 99th percentile |
|---:|---|---:|---:|---:|
| 1 | IXMtest_K02_s3_w1FE99F6CA-8D35-4496-8F52-DBE55EFAB7E6 | 3 | 0.419 | 0.403 |
| 2 | IXMtest_N18_s5_w1A2FA7E05-3145-461D-9111-FAB41A7F6D6F | 29 | 0.754 | 0.403 |
| 3 | IXMtest_G05_s6_w1AA0013DE-ED7A-428E-A17A-09959E7DC1A2 | 36 | 0.718 | 0.403 |
| 4 | IXMtest_E19_s2_w1752F162C-2C91-4A67-BF4F-D073C3D88291 | 41 | 0.751 | 0.403 |

Most rendered foreground followed the intended silhouettes. In the three denser crops, the generated nuclei had nearly uniform gray interiors. The paired real nuclei varied in brightness and showed mottled fluorescence within individual boundaries.

The adjacent pair near the center of crop 2 appeared as one continuous gray region. A chain of touching nuclei at the lower left of crop 3 showed the same loss of internal separation. Both conditioning panels show distinct outlines at those locations. A brightness check against the foreground union can agree with the intended foreground even where adjacent instances have fused visually.

These observations describe the four inspected training crops from one renderer. The held-out segmentation and count results provide the downstream comparison.
