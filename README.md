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
**Sines**~[1] and **Mixed Noise Sines**~[2] datasets are generated on the fly. Please refer to [Sines.py](data/Sines.py) for details.

**NDX100** - The NASDAQ100 Small dataset~[3] can be downloaded from [this link](https://cseweb.ucsd.edu/~yaq007/NASDAQ100_stock_data.html).

**EEG** - The EEG Steady-State Visual Evoked Potential Signals can be downloaded from [this link](https://archive.ics.uci.edu/dataset/457/eeg+steady+state+visual+evoked+potential+signals).

**Power** - The Individual Household Electric Power Consumption dataset can be downloaded from [this link](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

**QMUL** - The Queen Mary University of London Multiview Face Dataset can be prepared following the instructions in [Github-DKT](https://github.com/BayesWatch/deep-kernel-transfer/tree/master).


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



## Train, Test and Evaluate
To train, test and evaluate the model consecutively, run the following line of code:
```
CUDA_VISIBLE_DEVICES=GOU_ID python main_SCVRM.py
```


## Pretrained Model
Pretrained model weight can be downloaded from the [<a target="_blank" href="https://drive.google.com/drive/folders/1KIJ6k-cnlCbu8Rxtrln-xbG5Qta444aw?usp=share_link">Google Drive</a>].








