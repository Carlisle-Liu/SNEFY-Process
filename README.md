# Squared families are useful conjugate priors<br>
**Official pytorch implementation**

**[Overview]** *Squared families of probability distributions have been studied and applied in numerous machine learning contexts. Typically, they appear as likelihoods, where their advantageous computational, geometric and statistical properties are exploited for fast estimation algorithms, representational properties and statistical guarantees.Here, we investigate the use of squared families as prior beliefs in Bayesian inference. We find that they can form helpful conjugate families, often allowing for closed-form and tractable Bayesian inference and marginal likelihoods. We apply such conjugate families to Bayesian regression in feature space using end-to-end learnable neural network features. Such a setting allows for a rich multi-modal alternative to Gaussian processes with neural network features, often called deep kernel learning. We demonstrate our method on few shot learning, outperforming existing neural methods based on Gaussian processes and normalising flows.*


## Environment
- python 3.8.19
- cuda 11.7
- pytorch 1.13.1
- torchvision 0.14.1
- gpytorch 1.0.1
- scipy 1.10.1
- numpy 1.24.4

The complete list of packages are included in [requirements.txt](requirements.txt), which can be installed with:
```
pip install -r requirements.txt
```


## Datasets

### Quick start
All datasets can be downloaded and prepared automatically with:
```
sh prepare_datasets.sh
```
The script is idempotent (datasets already present are skipped, so it is safe to re-run) and places everything under `./dataset/` in the structure shown [below](#the-structure-of-dataset-directory-is-illustrated-as-follows). Re-download/re-prepare everything with `FORCE=1 sh prepare_datasets.sh`. It requires `curl` (or `wget`), `unzip`, and `python3` with `Pillow` (installed via [requirements.txt](requirements.txt); used to convert the QMUL images).

The downloaded data is kept local only and is git-ignored. Per-dataset details are below.

### Dataset details
**Sines** and **Mixed Noise Sines** datasets are generated on the fly. Please refer to [Sines.py](data/Sines.py) for details.

**NDX100** - The NASDAQ100 Small dataset can be downloaded from [this link](https://cseweb.ucsd.edu/~yaq007/NASDAQ100_stock_data.html). Implementation details of the NDX100 dataloader are included in [NDX100.py](data/NDX100.py).

**EEG** - The EEG Steady-State Visual Evoked Potential Signals can be downloaded from [this link](https://archive.ics.uci.edu/dataset/457/eeg+steady+state+visual+evoked+potential+signals). Implementation details of the EEG dataloader are included in [EEG.py](data/EEG.py).

**Power** - The Individual Household Electric Power Consumption dataset can be downloaded from [this link](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). Implementation of the Power dataloader are included in [Power.py](data/Power.py).

**QMUL** - The Queen Mary University of London Multiview Face Dataset can be prepared following the instructions in [Github-DKT](https://github.com/BayesWatch/deep-kernel-transfer/tree/master). The original host is no longer available, so `prepare_datasets.sh` fetches the archive from the [Web Archive](https://web.archive.org/) and converts the raw `.ras` images to `.jpg`. Implementation details of the QMUL dataloader are inclided in [QMUL.py](data/QMUL.py).

**The structure of dataset directory is illustrated as follows.**
```
├── dataset
│   ├── EEG
│   │   ├── A001SB1_1.csv
│   │   ├── A003SB1_1.csv
│   ├── Nasdaq100
│   │   ├── nasdaq100_padding.csv
│   ├── Power
│   │   ├── household_power_consumption.txt
│   ├── QMUL
│   │   ├── images
│   │   │   ├── AdamBGrey
│   │   │   ├── ...
```


## Train and Evaluate
Experimental settings of all \[GFSP / DKT / NGGP\] models included in \[[Train_GSFP.sh](Train_GSFP.sh) / [Train_DKT.sh](Train_DKT.sh) / [Train_NGGP.sh](Train_NGGP.sh)\]. Training and evaluation of all \[GFSP / DKT / NGGP\] models can be performed by running the following codes:
```
sh Train_GSFP.sh
```

```
sh Train_DKT.sh
```

```
sh Train_NGGP.sh
```

### Per-dataset scripts and sweeps

Alongside the `Train_*.sh` scripts above, `scripts/` provides a parameterised
per-dataset trainer and a GPU-pool master:

```
# one dataset, single run (choose GPU / seed)
NO_SWEEP=1 GPU=0 SEED=3 scripts/train_NDX100.sh

# every dataset, each dataset's default sweep, across all visible GPUs
scripts/train_all.sh

# a subset / shorter sweep on chosen GPUs
DATASETS="NDX100 EEG Power" SWEEP_VALUES="0 1 2" GPUS="0 1 2 3" scripts/train_all.sh
```

Each `scripts/train_<dataset>.sh` runs the SP model with that dataset's
configuration and a crash-safe in-loop evaluation that saves the best
in-/out-of-range/balanced checkpoints, so the best training length is selected
automatically. `scripts/train_all.sh` expands each dataset's declared sweep and
dispatches one run per free GPU.

Sweep policy (declared in each script):
- `NDX100` / `EEG` / `Power`: fixed initialisation seed (`3` / `7` / `3`) with a
  `--data_seed` batch-order sweep `0..9`.
- `sines` / `mixed_noise_sines` / `QMUL`: standard `--seed` sweep `0..9`.

`--seed` controls model initialisation; the optional `--data_seed` controls
mini-batch order independently (unset = coupled to `--seed`, the original behaviour).
At evaluation the SquareNet solve uses `lstsq` with a jitter fallback by default,
which keeps the periodic in-loop evaluation numerically stable.
 





