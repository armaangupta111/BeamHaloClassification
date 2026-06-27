# Detector-Level Classification of Beam Halo Growth and Partial Beam Interception

Code accompanying the paper *"Detector-Level Classification of Beam Halo
Growth and Partial Beam Interception in a Foil-Collimator Beamline
Simulation"* by Arman Mohammed, Armaan Gupta, and Saharsh Singh.

This repository contains the Monte Carlo beamline simulation and the
machine learning classification pipeline used to generate every number,
table, and figure in the paper.

## What's here

- **A Monte Carlo simulation** of foil-induced multiple Coulomb scattering
  and collimator aperture interception, implementing the
  Highland-Lynch-Dahl formula across a 360-condition full factorial sweep
  (2 materials × 5 foil thicknesses × 3 beam energies × 4 beam offsets × 3
  aperture radii).
- **Four supervised classifiers** (Random Forest, Gradient Boosting, SVM,
  k-NN) trained on 13 detector-level observables to classify each
  condition as `nominal`, `halo_growth`, or `partial_interception`.

## Repository structure

```
.
├── src/
│   ├── simulation.py          # Monte Carlo beamline simulation
│   ├── ml_classification.py   # Feature prep, training, evaluation
│   └── make_figures.py        # Regenerates all paper figures
├── notebooks/
│   ├── 01_simulation.ipynb              # Interactive walkthrough of the simulation
│   ├── 02_ml_classification.ipynb       # Interactive walkthrough of the ML pipeline
│   ├── 01_simulation_original.ipynb     # Original Colab notebook (as run for the paper)
│   └── 02_ml_classification_original.ipynb
├── data/
│   └── beam_halo_dataset.csv  # Generated labeled dataset (360 conditions)
├── figures/                   # Generated paper figures
├── results/
│   └── ml_results_summary.txt # Generated accuracy / classification report summary
├── requirements.txt
└── README.md
```

The `notebooks/01_simulation.ipynb` and `02_ml_classification.ipynb` files
are clean, dependency-light notebooks that import directly from `src/` and
are meant for interactively reading through the project. The
`*_original.ipynb` files are the exact Google Colab notebooks used while
developing the paper's results, kept for provenance; they assume a Google
Drive mount and aren't needed to reproduce anything.

## Setup

```bash
git clone <repo-url>
cd <repo-name>
pip install -r requirements.txt
```

Requires Python 3.9+.

## Reproducing the results

Run the simulation first, then the classifiers:

```bash
python src/simulation.py          # -> data/beam_halo_dataset.csv
python src/ml_classification.py   # -> results/ml_results_summary.txt
python src/make_figures.py        # -> figures/*.png
```

Or open and run `notebooks/01_simulation.ipynb` followed by
`notebooks/02_ml_classification.ipynb`.

A fixed random seed (42) is used throughout, so re-running reproduces this
version's numbers: 142 nominal / 111 halo growth / 107 partial
interception conditions, and test accuracies of Random Forest 100.0%,
Gradient Boosting 100.0%, SVM 97.2%, k-NN 90.3%. (An earlier version of
this study used 500 tracked particles per condition rather than the
current 10,000; the slightly higher Monte Carlo noise in that version
shifted the class counts to 139/114/107 and the k-NN/SVM accuracies a
couple points lower. The physics and thresholds are unchanged — only the
statistical precision per condition improved.)

## Method summary

A 10,000-electron beam is generated at the source with a Gaussian transverse
profile, propagated through a thin scattering foil (aluminum or copper)
that applies a Highland-Lynch-Dahl angular kick, then drifted to a
cylindrical collimator aperture. Particles whose transverse radius at the
aperture exceeds the aperture radius are intercepted; the rest continue to
a downstream detector. From four detector planes (pre-foil, post-foil,
aperture region, downstream), 13 physically motivated observables are
computed per condition — transmission, loss fraction, aperture hit
fraction, RMS angular spread, transverse beam sizes, radial spreads, halo
fraction, and horizontal/vertical asymmetry — and each condition is
labeled as one of three beam states based on thresholds on transmission
and aperture interaction. Four classifiers are then trained on these
detector-level features alone (the underlying simulation parameters are
withheld, since a real beamline monitor wouldn't have access to them) to
test whether beam state is recoverable from observables alone.

See the paper for full derivations, the complete feature table, and a
discussion of the result's limitations (idealized noise-free measurement,
discrete parameter grid, and the relationship between the labeling
thresholds and the features the models rely on most).

## Citation

If you use this code, please cite the paper:

```
Mohammed, A., Gupta, A., & Singh, S. "Detector-Level Classification of
Beam Halo Growth and Partial Beam Interception in a Foil-Collimator
Beamline Simulation."
```

## License

MIT — see [LICENSE](LICENSE).
