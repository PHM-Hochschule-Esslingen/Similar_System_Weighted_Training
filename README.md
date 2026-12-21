# Similar System Weighted Training

Source code for the paper

> **Time Series Similarity-Weighted Training for Data-Driven Condition Diagnostics and Prognostics of Similar Engineering Systems**
> M. Braig et al., Journal of Intelligent Manufacturing (under review). Citation and DOI will be added upon publication.

The method transfers knowledge between similar engineering systems (source domains) to a new system (target domain) by weighting each source time series in the training loss according to its similarity to the target domain. The code covers two steps:

1. **Similarity assessment (MATLAB, `similarity_assessment/`)**: computes distance matrices between all time series with 21 time series similarity measures, selects the parameters of each measure per target domain using only source data (1-NN domain classification), and pre-selects one measure per category.
2. **Weighted training and evaluation (Python, `weighted_training/`)**: converts the distances into training weights, trains MLP, CNN and LSTM networks with the approaches S, T, ST, wS and wST (source only, target only, both; w = similarity-weighted), and evaluates them on held-out target test data. Importance weighting with a domain classifier (density ratio) is included as a baseline.

Use cases: rolling bearing fault classification (diagnostics) and filter remaining useful life prediction (prognostics).

## Repository structure

```
similarity_assessment/        MATLAB: distance matrices and parameter/measure selection
  mymain_TimeSeriesSimilarityFunctions_v40.m   main script (settings at the top)
  myfct_*.m                                    functions called by the main script
  mymain_preselection_source_only.m            measure pre-selection per target domain using only source series
  mymain_distances_common_lifetime.m           distances over the common lifetime of each pair (no extension)
  matToPy.py                                   converts the MATLAB distance matrices to the pickle files used in Python
  Libraries/                                   implementations of the similarity measures and helper functions
  Data/                                        pre-processed features used by the MATLAB code (Filter, Bearing)
weighted_training/            Python: weighted transfer learning and evaluation
  Transfer_Learning_Main.py                    entry point (command line options below)
  Coordination.py, Data_Handling.py, ...       data splits, weighting, training, hyperparameter optimization, evaluation
  Final_Evaluation.py                          combines all runs into the result tables and figures
  Data/                                        pre-processed features (featuresPy*.pkl) and distance matrices (simMats*/)
run_metadata/                 selected hyperparameters, seeds and data splits of all runs reported in the paper
  hyperparameters.csv
  data_splits.csv
```

Code comments and console messages are partly in German.

## Requirements

- MATLAB (tested with R2025b) with the Statistics and Machine Learning, Signal Processing, Curve Fitting and Predictive Maintenance Toolboxes; Parallel Computing Toolbox for `parfor` (optional)
- Python 3.10 with the packages in `requirements.txt`:
  ```
  pip install -r requirements.txt
  ```
  A GPU is not required.

## Data

The raw data sets are publicly available on Kaggle:

- Bearing: <https://www.kaggle.com/datasets/prognosticshse/ext-similar-system-data-set-for-fault-diagnosis>
- Filter: <https://www.kaggle.com/datasets/prognosticshse/similar-system-data-set-for-condition-prognosis> (doi:10.34740/kaggle/dsv/12142234)

This repository contains the pre-processed features derived from these data sets (`similarity_assessment/Data/`, `weighted_training/Data/`) and the distance matrices used in the paper (`weighted_training/Data/*/simMats*/`), so that the training can be reproduced without running the similarity assessment. Please cite the data sets when using them.

### Run metadata

`run_metadata/` documents every training run reported in the paper (both use cases; MLP, CNN and LSTM; all target training proportions (TTrP), approaches, similarity measures, target domains and the 30 repetitions per target domain, plus the density-ratio baseline DR-wS/DR-wST for the MLP):

- `hyperparameters.csv`: one row per run with the seed, the number of hyperparameter evaluations (`hpoEvaluations`) and the evaluation that yielded the selected parameters (`hpoBestEvaluation`), the final number of training epochs, and the selected hyperparameters, including the power-law exponent a of the weighting (`enforcementPowerLaw_a`). Layer-specific entries are only given up to the selected number of layers.
- `data_splits.csv`: the assignment of every time series to `SourceTrain`, `SourceVal`, `SourceTest`, `TargetTrain`, `TargetVal` or `TargetTest` per use case, TTrP, target domain and repetition. The splits do not depend on the network type or the approach.

The column `measure` uses the short names of the paper. In the code and in the file names of the distance matrices, the measures are called:

| Paper | Code (`--measure`) | Paper | Code (`--measure`) |
|---|---|---|---|
| DTW | `elastic dtw` | AMSS | `elastic amss` |
| Fourier | `lock dft` | MJC | `elastic mjc` |
| NND | `nonsequential nearNeig` | Mahalanobis | `lock mahalanobis` |
| SpADe | `pattern spade` | Hausdorff | `nonsequential hausdorff` |

## Usage

### 1. Similarity assessment (optional; results are included)

In MATLAB, in `similarity_assessment/`, set `whatToDo` and `dataSource` (`"filterFeature"` or `"bearingFeature"`) at the top of `mymain_TimeSeriesSimilarityFunctions_v40.m` and run it. The results are written to `similarity_assessment/Results/<dataSource>/`. Then convert the distance matrices of the selected measures (files `*_simMatrixForPyTransfer_*.mat`) for Python, e.g., for the filter data (run in `similarity_assessment/`):

```
python matToPy.py Results/filterFeature ../weighted_training/Data/Filter/simMatsFilter_myRun
```

The first argument is the folder with the `.mat` files, the second the output folder. The training code expects exactly one folder `simMats<Filter|Bearing>_*` in `weighted_training/Data/<Filter|Bearing>/`, so move the included folder elsewhere before using your own matrices.

### 2. Weighted training

In `weighted_training/`:

```
python Transfer_Learning_Main.py --data Filter --net MLP --ttrp 1 --train-on All --weighting similarity --measure "pattern spade"
```

| Option | Values | Meaning |
|---|---|---|
| `--data` | `Filter`, `Bearing` | use case |
| `--net` | `MLP`, `CNN`, `LSTM` | network type |
| `--ttrp` | e.g. `1`, `0.5`, `0.2` | target training proportion |
| `--train-on` | `Source`, `Target`, `All` | training data: S/wS, T, ST/wST |
| `--weighting` | `none`, `similarity`, `densityRatio` | unweighted, similarity-weighted, or importance weighting with a domain classifier (baseline) |
| `--measure` | e.g. `"pattern spade"`, `"elastic dtw"` | similarity measure (see the table above) |
| `--targets` | domain names | compute only these target domains (default: all) |
| `--workers` | integer | number of parallel processes (default: all cores) |
| `--resume` | flag | continue an interrupted run (completed repetitions are skipped) |
| `--test` | flag | quick test run with reduced data and parameters (filter data: use `--ttrp 1`) |

Each run computes all target domains with 30 repetitions (different train/validation/test splits) including hyperparameter optimization (TPE, hyperopt). Results are written to `weighted_training/Results/<configuration>/`. **An existing folder with the same configuration name is deleted at the start of a run** (unless `--resume` is given). One MLP configuration takes about 2 h on a 16-core machine.

### 3. Result tables and figures

In `weighted_training/`, `Final_Evaluation.py` combines all configuration folders of the selected use case in `Results/` and produces the LaTeX tables of the appendix and the bar plots, which are also written to `Results/`:

```
python Final_Evaluation.py --data Filter --recompute
```

`--recompute` combines the runs and computes the Wilcoxon tests (summary files `FINAL_*`). Without it, the tables and plots are generated from existing summary files. Runs of the density-ratio baseline are not included in these tables.

## Reproducibility

The random seeds are fixed in `Transfer_Learning_Main.py` (`tf.keras.utils.set_random_seed(1)`; repetition `it` uses the seed `randomSeeds[it]` of a fixed permutation, see the column `seed` in `run_metadata/hyperparameters.csv`), and the hyperparameter search uses the same seed. Repeated runs with the package versions in `requirements.txt` therefore yield the same data splits and results on the same system. On other hardware, operating systems or package versions, small numerical deviations are possible.

## License

The code is released under the MIT License (see `LICENSE`). Parts derived from third-party code keep their original licenses; see `THIRD_PARTY_NOTICES.md`.
