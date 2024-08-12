## SNEFY Process

**In-Range**
```
python main.py \
--model SP \
--SN_noise_var 0.01 \
--SN_dim_latent 500 \
--SN_dim_out 500 \
--SN_final_layer spectral \
--GP_kernel linear \
--dataset_name EEG \
--iter_train 5000 \
--data_dim 2916 \
--exp_name SNEFY_Process \
--in_range True \
--train_model
```

**Out-of-Range**
```
python main.py \
--model SP \
--SN_noise_var 0.01 \
--SN_dim_latent 500 \
--SN_dim_out 500 \
--SN_final_layer spectral \
--GP_kernel linear \
--dataset_name EEG \
--iter_train 5000 \
--data_dim 2916 \
--exp_name SNEFY_Process \
--in_range False \
--train_model
```


## DKT (In-Range)
**Spectral Kernel**
```
python main.py \
--model DKT \
--GP_kernel spectral \
--dataset_name QMUL \
--iter_train 5000 \
--data_dim 2916 \
--exp_name DKT_spectral \
--in_range True \
--train_model
```

**RBF Kernel**
```
python main.py \
--model DKT \
--GP_kernel RBF \
--dataset_name QMUL \
--iter_train 5000 \
--data_dim 2916 \
--exp_name DKT_RBF \
--in_range True \
--train_model
```

**NN Linear Kernel**
```
python main.py \
--model DKT \
--GP_kernel nn_linear \
--dataset_name QMUL \
--iter_train 5000 \
--data_dim 2916 \
--exp_name DKT_nn_linear \
--in_range True \
--train_model
```




## DKT (Out-of-Range)
**Spectral Kernel**
```
python main.py \
--model DKT \
--GP_kernel spectral \
--dataset_name QMUL \
--iter_train 5000 \
--data_dim 2916 \
--exp_name DKT_spectral \
--in_range False \
--train_model
```

**RBF Kernel**
```
python main.py \
--model DKT \
--GP_kernel RBF \
--dataset_name QMUL \
--iter_train 5000 \
--data_dim 2916 \
--exp_name DKT_RBF \
--in_range False \
--train_model
```

**NN Linear Kernel**
```
python main.py \
--model DKT \
--GP_kernel nn_linear \
--dataset_name QMUL \
--iter_train 5000 \
--data_dim 2916 \
--exp_name DKT_nn_linear \
--in_range False \
--train_model
```