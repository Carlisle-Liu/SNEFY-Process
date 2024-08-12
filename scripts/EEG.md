## SNEFY Process
```
python main.py \
--model SP \
--SN_noise_var 0.0001 \
--SN_dim_latent 2 \
--SN_dim_out 1 \
--SN_final_layer spectral \
--GP_kernel linear \
--dataset_name EEG \
--iter_train 10000 \
--data_dim 5 \
--exp_name SNEFY_Process \
--train_model
```


## DKT
DKT w/ RBF kernel requires extra training iterations to converge. But DKT w/ spectral and nn linear kernels experience performance drop on out-of-range evaluation after having too much training.

**Spectral Kernel**
```
python main.py \
--model DKT \
--GP_kernel spectral \
--dataset_name EEG \
--iter_train 10000 \
--data_dim 40 \
--exp_name DKT_spectral \
--train_model
```

**RBF Kernel**
```
python main.py \
--model DKT \
--GP_kernel RBF \
--dataset_name EEG \
--iter_train 50000 \
--data_dim 40 \
--exp_name DKT_RBF \
--train_model
```

**NN Linear Kernel**
```
python main.py \
--model DKT \
--GP_kernel nn_linear \
--dataset_name EEG \
--iter_train 10000 \
--data_dim 40 \
--exp_name DKT_nn_linear \
--train_model
```