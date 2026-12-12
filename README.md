# Two Threshold Counts Rival Spiking-Band Power Until Decoders Improve and Implants Age

Analysis code and figure data for the manuscript of the same title by Amirmasoud Ahmadi and Fatemeh Ghorbani Lohesara.

## Overview

Implanted brain–computer interfaces (BCIs) must extract neural features on the implant within a tight power budget. Two features dominate:

- **threshold-crossing counts**, produced by comparators;
- **spiking-band power (SBP)**, produced by a power path that squares and sums the band-passed signal.

This project asks when a front end that sends only two threshold-crossing counts per electrode and 10-ms bin can replace SBP. The two counts are crossings of −4.5σ, and crossings of −3σ that do not reach −4.5σ.

The comparison uses public data:

- intracortical recordings from people with Utah arrays (BrainGate);
- broadband recordings from three macaques.

It covers four questions:

- how the two counts and SBP compare under linear and nonlinear decoders;
- how the comparison changes over years of implantation;
- how well decoders transfer across days;
- how much amplifier noise each feature tolerates, and what that implies for amplifier power.

Main results:

| Question | Result |
|---|---|
| Kalman decoding, human participants | Two counts / SBP ratio 0.970 [0.920, 1.021] (random effects, 90% interval); equivalent within ±5% in 5 of 7 participants |
| Better decoders | The ratio falls from the Kalman filter to a tuned GRU; it stays below 1 for every GRU seed in every participant |
| Implant age | The ratio declines by 2.82% per year [1.58, 4.68], negative in 7 of 7 participants |
| Cross-day reuse | SBP retains more of its dSNR under continuous normalisation (1–180 days) |
| Front-end noise | SBP tolerates more added noise; two counts need 2.72× [1.45, 4.87] the amplifier power for the same loss |

The repository contains the methods: feature extraction, normalisation, decoders, transfer analyses and statistics. Each data-driven figure panel also has its plotted data and plotting code. It is a methods library, not a one-command pipeline. You assemble the analyses from the functions described below.

## Scientific background

Extracellular action potentials appear on a band-passed (roughly 250–5000 Hz) electrode signal as brief negative deflections. Implanted BCIs reduce this signal to a few numbers per electrode and time bin:

- **Threshold-crossing count.** The number of times the signal falls below a threshold, set as a multiple of the noise SD (σ), e.g. −4.5σ. A comparator and a counter are enough, so the feature is cheap in hardware. A single threshold discards amplitude: large and small spikes count the same, and small spikes below threshold are lost.
- **Spiking-band power (SBP).** The mean square, or mean absolute value, of the band-passed signal in each bin. SBP adds up all spiking energy, including small, unresolved units. It decodes well but needs a power path: squaring or rectification, and accumulation.
- **Two counts.** Counting at −4.5σ, and separately at −3σ for crossings that do not reach −4.5σ, keeps a coarse two-level amplitude code with only comparators.

Decoding quality is measured with the decoding signal-to-noise ratio (**dSNR**). dSNR is the least-squares gain of the decoded direction on the intended direction, divided by the robust SD of the residual. The main endpoint is the ratio dSNR(two counts) / dSNR(SBP). It is judged equivalent when its 90% interval lies within ±5%.

## Key features

| Area | Implemented methods |
|---|---|
| Features | SBP and the two-count set from the released 10-ms features; causal normalisation (30-s exponential moving mean over past samples, SD of the first 60 s); three SBP normalisers; activity masks; electrode spike-tail indices |
| Raw front ends | Added white or pink amplifier noise; causal 4th-order Butterworth band-passes at 250–5000, 300–1000 and 250–3000 Hz; common average reference; robust σ thresholds; MAND feature |
| Decoders | Steady-state Kalman filter; ridge regression with an inner cross-validated penalty; tuned MLP and GRU (PyTorch); fixed MLP (scikit-learn); shrinkage LDA for grasp decoding; cross-validation over contiguous task blocks |
| Transfer | Decoders reused across days: frozen, once-renormalised (first 60 s) and continuously normalised |
| Bit rate | Huffman and cross-entropy rates of count streams and of quantised SBP |
| Statistics | dSNR and angular error; participant endpoints with a moving-block bootstrap (Künsch 1989) and a ±5% equivalence verdict; DerSimonian–Laird random effects with a Hartung–Knapp interval and a prediction interval; Bayesian prevalence; electrode-equivalent deficits; within-array implant-age slopes; cross-day retention; noise tolerance and input-amplifier power; decoder-competence rule and learning-curve slopes |

## Repository structure

```
threshold-counts-vs-spiking-band-power/
├── preprocessing/
│   ├── braingate_sessions.py   session sets, trials, intended-direction label, decoding window
│   ├── normalisation.py        causal normalisers and activity masks
│   ├── raw_front_end.py        noise injection and front-end features from broadband recordings
│   ├── brochier_data.py        reading the reach-to-grasp recordings (monkeys N and L)
│   └── macaque_reaches.py      reach trials of monkey Indy
├── feature_extraction/
│   ├── braingate_features.py   feature sets and their normalised tensors
│   ├── spike_tail.py           spike-tail index and array-level predictors
│   └── mand.py                 MAND feature
├── decoding/
│   ├── kalman.py               steady-state Kalman filter
│   ├── ridge.py                ridge regression
│   ├── networks.py             MLP and GRU decoders, tuning space, training-size subsets
│   ├── within_session.py       all feature sets x decoders for one BrainGate session
│   ├── cross_day.py            decoder transfer across days
│   ├── noise_conditions.py     monkey Indy decoding under added noise
│   ├── grasp.py                grip-type and load-force decoding (d')
│   └── bit_rate.py             decoding against transmitted bit rate
├── statistical_analysis/
│   ├── performance.py          dSNR, angular error
│   ├── equivalence.py          endpoints, bootstrap intervals, verdicts
│   ├── meta_analysis.py        random effects, prevalence
│   ├── electrode_deficit.py    electrode-scaling curves and deficits
│   ├── implant_age.py          within-array slopes on implant years
│   ├── retention.py            cross-day retention summaries
│   ├── noise_tolerance.py      tolerable noise, amplifier power
│   └── decoder_comparison.py   competence rule, seed spread, learning curves
├── utils/
│   └── release_metrics.py      loader for the dataset's own metric utilities
├── figures/
│   ├── style.py                shared palette and layout helpers
│   └── figure_N/panel_x/       plotted data (CSV) and plot.py for each data-driven panel
├── requirements.txt
├── LICENSE
└── README.md
```

## Requirements

- Python 3.10.
- Tested with the following versions:

| Package | Version |
|---|---|
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| torch | 2.6.0 |
| h5py | 3.15.1 |
| matplotlib | 3.10.8 |

- PyTorch is needed only for the MLP and GRU decoders; a CUDA GPU is recommended for them.
- h5py is needed only for the broadband NWB files of monkey Indy.
- The figure scripts need only numpy, pandas and matplotlib.

## Installation

```bash
git clone https://github.com/amirmasoud92/threshold-counts-vs-spiking-band-power.git
cd threshold-counts-vs-spiking-band-power

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch 2.6.0 as described at pytorch.org before running `pip install -r requirements.txt`.

The modules import each other as packages, so run Python from the repository root or add the root to `PYTHONPATH`:

```bash
export PYTHONPATH=$(pwd)           # Windows (PowerShell): $env:PYTHONPATH = (Get-Location)
```

The BrainGate trial definition uses the metric utilities released with that dataset. Clone them once:

```bash
git clone https://github.com/nptl-stanford/array-paper.git
```

## Data availability

The study uses only public data. None of it is redistributed here.

| Data | Used for | Source |
|---|---|---|
| BrainGate decoding sessions (participants T2, T3, T5–T11) | Human decoding, implant age, cross-day transfer, bit rate | Hahn et al., Dryad, [doi:10.5061/dryad.x0k6djj1h](https://doi.org/10.5061/dryad.x0k6djj1h) |
| BrainGate analysis code (`array_paper`) | Trial masks, channel map, reaction times | [github.com/nptl-stanford/array-paper](https://github.com/nptl-stanford/array-paper) (MIT licence) |
| Monkey Indy, broadband reaching recordings | Noise injection, front-end comparison | O'Doherty et al., Zenodo, [doi:10.5281/zenodo.583331](https://doi.org/10.5281/zenodo.583331) |
| Monkeys N and L, reach-to-grasp recordings | Grasp decoding under noise | Brochier et al., *Sci. Data* 5:180055 (2018), [doi:10.1038/sdata.2018.55](https://doi.org/10.1038/sdata.2018.55) |

Expected layout of the BrainGate data, after extracting the `decoding_<participant>.tar.gz` archives:

```
<data_dir>/decoding/T5/T5_day_<post-implant day>_decoding.mat
<data_dir>/decoding/T6/...
```

The reaction times come from `array-paper/data/decoding_summary.csv`. The metric utilities come from `array-paper/array_paper/metrics/utils.py`.

## Usage

### 1. Within-session decoding of BrainGate sessions

```python
import pandas as pd
from utils.release_metrics import load_release_utils, reaction_time_steps
from preprocessing.braingate_sessions import heldout_sessions
from decoding.within_session import decode_session

release = load_release_utils("array-paper/array_paper")
rt_steps = reaction_time_steps("array-paper/data/decoding_summary.csv")

rows = []
for path in heldout_sessions("<data_dir>/decoding"):
    rows += decode_session(path, release, rt_steps)   # [] for sessions with < 150 trials
rows = pd.DataFrame(rows)
rows.to_csv("heldout_decoders.csv", index=False)
```

Each row gives one session, array, feature set (`tx4.5`, `tx3`, `tx4.5+SUB`, `SBP_z`, `SBP_robust`, `SBP_log`) and decoder (`kalman`, `ridge`, `mlp`), with dSNR and angular error. One session takes about 20 s on a desktop CPU. `development_sessions` and `electrode_scaling_sessions` give the other session sets of the study.

### 2. Equivalence and random-effects analysis

```python
import numpy as np
from statistical_analysis.equivalence import moving_block_interval, verdict
from statistical_analysis.meta_analysis import random_effects, se_from_interval

W = (rows[rows.decoder == "kalman"]
     .pivot_table(index=["participant_id", "session_id", "day", "array"], columns="set", values="dsnr")
     .reset_index())
rng = np.random.default_rng()
P = []
for pid, g in W.groupby("participant_id"):
    est, lo, hi = moving_block_interval(g["tx4.5+SUB"], g["SBP_log"], g.session_id, g.day, rng)
    P.append(dict(participant=pid, ratio=est, lo=lo, hi=hi, verdict=verdict(lo, hi)))
P = pd.DataFrame(P)
pooled = random_effects(np.log(P.ratio), se_from_interval(P.lo, P.hi))
```

### 3. Other analyses

| Analysis | Entry points |
|---|---|
| Neural-network decoders | `decoding.networks.cv_net`, `random_configs`, `sub_folds` |
| Electrode scaling and deficit | `statistical_analysis.electrode_deficit.scaling_dsnr`, then `deficits` and `participant_summary` |
| Implant age | `statistical_analysis.implant_age.analysis_table`, `participant_slopes`, `mean_slope` (predictors from `feature_extraction.spike_tail`) |
| Cross-day transfer | `decoding.cross_day.session_array` per session, `array_pairs` per array, then `statistical_analysis.retention` |
| Front-end noise (monkey Indy) | `preprocessing.raw_front_end.indy_noise_features`, `indy_behaviour`, `decoding.noise_conditions.decode_noise_conditions`, then `statistical_analysis.noise_tolerance` |
| Grasp decoding (monkeys N and L) | `preprocessing.brochier_data`, `preprocessing.raw_front_end.brochier_noise_features`, `decoding.grasp` |
| Bit rate | `decoding.bit_rate.rate_session` |

Every module starts with a docstring that states the procedure and its parameters.

### 4. Figure panels

```bash
python figures/figure_2/panel_b/plot.py
```

To draw every panel:

```bash
for f in figures/figure_*/panel_*/plot.py; do python "$f"; done
```

## Outputs

- **Analysis functions** return lists of rows, one dictionary per session, array, feature set and decoder, or summary tables (pandas). Saving them is left to the user, as in the usage examples.
- **Figure scripts** write `panel.pdf` and `panel.png` (600 dpi) next to each `plot.py`. The panels cover:

| Figure | Panels | Content |
|---|---|---|
| 1 | c | One electrode of monkey Indy: thresholds, crossings, per-bin SBP and counts |
| 2 | a–c | Single counts and two counts relative to SBP; per-participant equivalence; deficit in SBP electrodes |
| 3 | a–c | Kalman, ridge, MLP and GRU; GRU seeds; GRU learning curve |
| 4 | a–d | Implant-age slopes; cross-day retention; retention difference by normalisation |
| 5 | a–d | Relative dSNR under added noise; noise tolerance per session; amplifier-power ratio; dSNR ratio under noise |

Fig. 1a and 1b are schematics and have no data. Macaque sessions in the figure data are numbered rather than named.

## Reproducibility

- **Data and settings.** All analyses run on the public data listed above. Session selection, trial definition, decoding window, normalisation, folds and decoder settings are fixed in the code. The defaults of each function are the values used in the study.
- **Cross-validation.** Folds are contiguous task blocks. Normalisation is causal (first 60 s and past samples only), and neither normalisation nor activity masks use labels.
- **Random numbers.**
  - Functions that resample take a NumPy generator. Pass a seeded `np.random.default_rng(seed)` for repeatable intervals; with a fresh generator, intervals vary slightly between runs.
  - Noise injection seeds each session's noise streams from its name, so added noise is identical across runs.
  - Network training takes explicit seeds; the study used an ensemble of seeds 0–2.
- **GPU nondeterminism.** GPU training of the MLP and GRU is not bit-reproducible.
- **Verification.** Within-session decoding of a BrainGate session with this code matches the study's saved dSNR values to within 10⁻¹⁴. The statistics modules reproduce the reported intervals.
- **Figure data.** The CSV files under `figures/` are the exact values plotted in the manuscript figures.

## Citation

The manuscript has not yet been published. Until it is, please cite:

```bibtex
@unpublished{ahmadi_two_threshold_counts,
  author = {Ahmadi, Amirmasoud and Ghorbani Lohesara, Fatemeh},
  title  = {Two Threshold Counts Rival Spiking-Band Power Until Decoders Improve and Implants Age},
  note   = {Manuscript. Journal and DOI to be added on publication}
}
```

Please also cite the datasets listed under [Data availability](#data-availability).

## License

This project is released under the [MIT License](LICENSE). The `array_paper` utilities are a separate project, also under the MIT licence; they are loaded at run time and not included here. The datasets are subject to the terms of their own repositories.

## Contact

Amirmasoud Ahmadi<br>
Max Planck Institute for Biological Intelligence<br>
Amirmasoud.Ahmadi@bi.mpg.de
