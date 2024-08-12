## SNEFY Process
```
python main.py \
--model SP \
--SN_noise_var 0.01 \
--SN_dim_latent 10 \
--SN_dim_out 10 \
--SN_final_layer spectral \
--GP_kernel linear \
--dataset_name sines \
--iter_train 10000 \
--data_dim 40 \
--exp_name SNEFY_Process \
--train_model
```


## DKT

**Spectral Kernel**
```
python main.py \
--model DKT \
--GP_kernel spectral \
--dataset_name sines \
--iter_train 10000 \
--data_dim 40 \
--exp_name DKT_spectral \
--train_model
```

**RBF Kernel** (DKT w/ RBF kernel requires extra training iterations to converge.)
```
python main.py \
--model DKT \
--GP_kernel RBF \
--dataset_name sines \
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
--dataset_name sines \
--iter_train 10000 \
--data_dim 40 \
--exp_name DKT_nn_linear \
--train_model
```