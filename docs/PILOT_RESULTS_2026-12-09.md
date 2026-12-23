# Completed RealEstate10K pilot, 2026-12-09

These are **measured preliminary results** from one kitchen clip (seed 0), using
fixed Condition-A hole masks and consistent depth/pose-based reprojection.
Source CSVs remain on the team's Google Drive and are **not included** in the GitHub code archive.

| d_norm | C temporal MAE | D temporal MAE | MAE decrease | C hole PSNR | D hole PSNR | C fresh fraction | D fresh fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 19.1075 | 8.8534 | 53.6654% | 14.7600 | 12.6567 | 0.0442 | 0.0105 |
| 0.10 | 26.1233 | 7.4066 | 71.6474% | 13.7858 | 12.6577 | 0.0656 | 0.0123 |

- Relative decrease in fresh inpainting pixel fraction: 76.2648% / 81.2714%.
- Mean SD1.5 inference time for Condition D: 13.3933 s / 13.4092 s per frame.
- Recorded total_seconds for D is incomplete and must not be used as total wall time.
- Temporal MAE uses *estimated background depth* in newly revealed regions.
- Only one scene, one seed, and two displacement levels are complete; no statistical generalization.
- Condition d0.2 is incomplete; excluded from four-condition comparisons.
