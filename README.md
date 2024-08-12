## Train, Test and Evaluate

**sines**
SP Model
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
--exp_name SNEFY_Process
--train_model
```