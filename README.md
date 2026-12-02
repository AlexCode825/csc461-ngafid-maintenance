# Predicting maintenance needs from Cessna 172 flight data

**Is the model seeing wear, or just context?**

Course project for CSC 461 (Machine Learning), University of Rhode Island, Fall 2026.
Individual project by Alejandro Lacosta.

## The question

Published models on the NGAFID aviation maintenance dataset reach about 76% accuracy at
telling flights recorded shortly *before* an unplanned repair from flights recorded *after*
it. The dataset authors themselves warn that pilot actions, weather and flight plans explain
much of the variation in the sensors, not only the condition of the aircraft.

So this project does not try to beat that accuracy. It asks what the accuracy is made of:

- **RQ1 — wear or context?** Does the model use signs of engine problems, or information
  about the day and the flight?
- **RQ2 — honest testing.** Do results drop when flights of one repair type cannot appear in
  both training and test data, or when a whole type of problem is hidden from training?
- **RQ3 — which sensors?** Which sensor groups does the model need, and does that make
  sense physically?
- **RQ4 — pilot or aircraft?** How much of the variation in the sensors is explained by how
  the flight was flown, and is the leftover part what lets a model separate before from after?

A fifth question asks for which ratios between the cost of a missed repair and the cost of a
false alarm such a model would be worth using at all.

## What was found

All figures are out-of-fold AUROC on the authors' balanced benchmark subset (11,446 flights),
random forest on 161 summary features unless stated.

| Question | Answer | Headline |
| --- | --- | --- |
| RQ1 wear or context | not context | engine sensors alone 0.713 against context alone 0.551; all sensors 0.724 |
| RQ2 honest testing | results drop | 0.724 → 0.692 → 0.666 across the three splits |
| RQ3 which sensors | one sensor, and its dispersion | `E1 OilP` alone 0.668; the other 22 together 0.606 |
| RQ4 pilot or aircraft | the engine, not the pilot | 93.6% of the signal survives removing flight conditions and throttle |
| Cost | little value once a miss is costly | 31% cheaper than the best trivial policy at R = 1, 3% at R = 5 |
| Multiclass (19 types, 5 families) | both fail | macro-F1 0.048 and 0.159, at or below proportional guessing (1/k) |

The short version: the model reads a real physical signal from the engine's oil system, not
the weather and not the pilot. But that signal is **not specific to the fault being
repaired** — it is largest in the fault families with no connection to the oil system and
absent in the one family that is about the oil — and it cannot be separated, in this dataset,
from the fact that every post-repair flight is also a recently serviced flight.

Two results are worth singling out because they went against expectation. The physical check
written into the proposal (cylinder problems should be predicted from cylinder temperatures)
**fails**. And the random forest gives up 2.2 times as much AUROC as logistic regression when
whole fault families are held out, with non-overlapping confidence intervals — the more
flexible model had more family-specific structure to lose.

## Data

This repository contains **no data**. The dataset is the NGAFID Aviation Maintenance Dataset
(Yang and Desell, 2022): 28,935 real Cessna 172 flights from one flight school, 23 sensors
recorded every second, linked to 2,111 unplanned maintenance events.

- Benchmark subset (`2days.tar.gz`, about 1.1 GB): downloaded automatically from
  [Zenodo](https://doi.org/10.5281/zenodo.6624956) by `src/ngafid_pilot.py --download`.
- Full dataset (`all_flight.tar.gz`, 4.3 GB): same Zenodo record, or
  [Kaggle](https://www.kaggle.com/datasets/hooong/aviation-maintenance-dataset-from-the-ngafid).

## Reproducing

The analysis runs in Google Colab, because the archive is large and the session needs a GPU
for nothing except convenience; everything here runs on CPU.

```bash
pip install -r requirements.txt
python src/ngafid_pilot.py --download --data-dir ./ngafid_data
```

This downloads the benchmark subset, prints what is in it (columns, labels, folds, missing
values, and whether a repair-event identifier exists — it does not), builds the 161 summary
features per flight, and runs the two baselines over the authors' 5 folds. It writes
`results/pilot_report.txt` and caches the features as `pilot_features.npz`.

Everything beyond the baselines is in [`notebooks/CSC461_NGAFID.ipynb`](notebooks/CSC461_NGAFID.ipynb),
which is committed **with its outputs**, so every table and figure in the report can be read
without running anything. Section 0 of that notebook is idempotent and restores a session
from cache; the later sections are independent of each other.

All random seeds are fixed. Imputation and scaling are fitted per fold on training data only,
which differs from the published benchmark — it scaled using the minimum and maximum of the
whole dataset, leaking test information into training.

The published deep-learning baselines were **not** reproduced here; their figures are cited.
To run them, use the dataset authors' own code at
[hyang0129/NGAFIDDATASET](https://github.com/hyang0129/NGAFIDDATASET).

## Layout

| Path | What it holds |
| --- | --- |
| `notebooks/CSC461_NGAFID.ipynb` | The whole analysis, with outputs |
| `src/ngafid_pilot.py` | Download, inspect, build features, run the baselines |
| `src/experiments.py` | Shared protocol: feature selection, models, out-of-fold scoring, bootstrap CIs, the three splits, RQ1–RQ3 |
| `src/extras.py` | The oil-pressure investigation, binary quality metrics, expected cost, the multiclass tasks |
| `src/paired_bootstrap.py` | The paired bootstrap behind the main RQ3 comparison |
| `src/rq4.py` | Residualising the engine sensors on flight conditions |
| `results/` | Figures and tables written by the notebook |
| `docs/` | Proposal, progress report and final report |

The `src/*.py` modules are the same code the notebook executes inline; they are kept as files
so the code can be read and checked without opening a notebook.

## Status

- [x] Proposal submitted
- [x] Benchmark baselines reproduced
- [x] RQ1 — wear or context
- [x] RQ2 — honest testing
- [x] RQ3 — which sensors
- [x] RQ4 — pilot or aircraft
- [x] Cost analysis and multiclass tasks
- [ ] Final report

## References

- Yang, H., Desell, T. *A Large-Scale Annotated Multivariate Time Series Aviation Maintenance
  Dataset from the NGAFID.* [arXiv:2210.07317](https://arxiv.org/abs/2210.07317) (2022).
- Yang, H., LaBella, A., Desell, T. *Predictive maintenance for general aviation using
  convolutional transformers.* [arXiv:2110.03757](https://arxiv.org/abs/2110.03757) (2021).
- Ismail Fawaz, H., et al. *InceptionTime: Finding AlexNet for time series classification.*
  Data Mining and Knowledge Discovery 34(6), 2020.
- Dempster, A., Schmidt, D. F., Webb, G. I. *MiniRocket: A very fast (almost) deterministic
  transform for time series classification.* KDD 2021, 248–257.
- Akhbardeh, F., Desell, T., Zampieri, M. *MaintNet: A collaborative open-source library for
  predictive maintenance language resources.* COLING 2020 System Demonstrations, 7–11.
- Kapoor, S., Narayanan, A. *Leakage and the reproducibility crisis in machine-learning-based
  science.* [Patterns 4(9)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856), 2023.

## Licence

The **code** in this repository is GPL-3.0, to match the dataset authors' repository, parts of
which this project builds on.

The **data** is not redistributed here. It is published by Yang and Desell under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and must be obtained from Zenodo at
the link above.
