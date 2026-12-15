# LCZ classification with Sen2LCZ-Net-MF: new cities, activation functions, and night-time thermal input

GGS.50060 AI and Programming for Climate & Sustainability (KAIST, Fall 2026), final project, Group C (Hyeonju Jeong, Jeongwoo Kim).

This repository contains the code, saved results, and figures of our report, which examines why a CNN for Local Climate Zone (LCZ)
classification confuses similar built types (LCZ 3 and 7, LCZ 6 and 9), by changing the evaluation cities (Experiment 1),
the activation function (Experiment 2), and the input (Experiment 3, night-time land surface temperature).

**Original article:** Qiu, C., Tong, X., Schmitt, M., Bechtel, B., & Zhu, X. X. (2020). Multilevel feature fusion-based CNN for local
climate zone classification from Sentinel-2 images: Benchmark results on the So2Sat LCZ42 dataset. *IEEE JSTARS*, 13, 2793–2806.
https://doi.org/10.1109/JSTARS.2020.2995711

## Computing
All models were trained on the Neuron supercomputer of the KISTI National Supercomputing Center (SLURM, one NVIDIA A100 GPU per run;
Python 3.11, TensorFlow 2.20, Keras 3).

## Contents
| Folder | Contents |
|---|---|
| `notebooks/LCZ_experiments_v2.ipynb` | **Submitted notebook.** Runs anywhere with *Run all* (numpy, pandas, matplotlib; no GPU or raw data): it downloads `results/runs_neuron.zip` and reproduces every table and figure of the report, Figures 1-2 included. Outputs are saved in the file. Training code is included and runs with `RUN_TRAINING = True`. |
| `notebooks/LCZ_experiments.ipynb` | Earlier version (needs the data folder on Google Drive). |
| `notebooks/LCZ_neuron_code.ipynb` | All scripts below collected in one notebook, in the order they were run. |
| `code/`, `jobs/` | Preprocessing, model (`lcz_model.py`), training (`train_lcz.py`), evaluation, and SLURM job scripts used on Neuron. |
| `lcz_generator/`, `gee/` | Experiment 1 new-city data: LCZ Generator labels to 320 m patches, Sentinel-2 (Sep–Nov 2017) from Google Earth Engine. |
| `gee/night/` | Experiment 3 night-time LST channel from ECOSTRESS ECO_L2T_LSTE v002. |
| `bnmeasure/` | Experiment 2 per-layer activation slope and weight-gradient measurements. |
| `figscripts/`, `figures/` | Scripts for the report figures and the figures themselves. |
| `results/runs_neuron/` | Saved results of the Neuron runs: predicted classes and metrics of every run, Experiment 1 new-city predictions, Experiment 2 measurements, test and new-city labels, and Nairobi patches for Figure 1 (see its README). `results/runs_neuron.zip` is the same folder zipped. |

Comments in some scripts are in Korean, and absolute paths (e.g., `/scratch/...` on Neuron) must be changed to your own folders.
The Google Earth Engine project name was replaced with `YOUR_GEE_PROJECT`. ECOSTRESS downloads need a NASA Earthdata login in `~/.netrc`.

## Data
The input data are not included and are available from their original sources:
- So2Sat LCZ42: https://doi.org/10.14459/2018mp1483140 (Zhu et al., 2020, https://doi.org/10.1109/MGRS.2020.2964708)
- LCZ Generator training areas: https://doi.org/10.5281/zenodo.13869766
- ECOSTRESS ECO_L2T_LSTE v002: https://doi.org/10.5067/ECOSTRESS/ECO_L2T_LSTE.002

The model code was ported from the public code of Qiu et al. (2020) to Keras 3 without changing the model or the training settings.
