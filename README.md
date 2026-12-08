# Multi-view fusion reproducibility materials

This repository contains the analysis and training scripts, five archived result JSON files, and checksums for the seven local benchmark inputs. The results include benchmark summaries and numerical points used to generate diagnostic plots.

## Regenerate figures from the saved results

Install Python dependencies with `python -m pip install -r requirements.txt`, then run:

```text
python scripts/generate_figures.py
python scripts/generate_fig4.py
```

## Obtain the input datasets

Place the required MATLAB files in `data/` using the filenames recorded in `data/SHA256SUMS.txt`. See the [upstream BML data instructions](https://github.com/XLearning-SCU/2026-CVPR-BML#1-multi-view-datasets) and [upstream download folder](https://drive.google.com/drive/folders/1PWqNc6Op9NPg6tWXzyoMbJlaWL-Dvnuo?usp=sharing). The input datasets retain their original distribution terms. The checksum list covers the local input copies and can be used to match versions.

`scripts/run_exp3_multidataset.py` and `scripts/run_exp4_exp5_tmc_and_bmleq.py` require those local MATLAB files. They recompute and write results to `results/`, so use a separate checkout if you wish to preserve the committed files. `scripts/run_exp1_exp2_archived.py` and `scripts/run_exp6_sensitivity_and_plotdata.py` additionally require previously recorded per-draw and per-seed traces under `archive/`. The raw traces needed for these two scripts are absent here. The corresponding result JSON files are included for inspection and plotting.
