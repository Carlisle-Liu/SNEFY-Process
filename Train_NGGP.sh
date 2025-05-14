################################################
# NGGP - RBF
################################################

CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 40 --GP_kernel RBF --exp_name RBF --dataset_name mixed_noise_sines --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 40 --GP_kernel RBF --exp_name RBF --dataset_name NDX100 --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel RBF --exp_name RBF --dataset_name sines --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel RBF --exp_name RBF --dataset_name EEG --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel RBF --exp_name RBF --dataset_name Power --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 2916 --GP_kernel RBF --exp_name RBF --dataset_name QMUL --seed 7 --iter_train 10000 --iter_test 500 --Backbone Conv3 --train_batch_size 19 --test_batch_size 19 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 2916 --GP_kernel RBF --exp_name RBF --dataset_name QMUL --seed 7 --iter_train 10000 --iter_test 500 --Backbone Conv3 --train_batch_size 19 --test_batch_size 19 --train_model

################################################
# NGGP - Spectral
################################################

CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 40 --GP_kernel spectral --exp_name spectral --dataset_name sines --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 40 --GP_kernel spectral --exp_name spectral --dataset_name mixed_noise_sines --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel spectral --exp_name spectral --dataset_name NDX100 --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel spectral --exp_name spectral --dataset_name EEG --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel spectral --exp_name spectral --dataset_name Power --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 2916 --GP_kernel spectral --exp_name spectral --dataset_name QMUL --seed 7 --iter_train 10000 --iter_test 500 --Backbone Conv3 --train_batch_size 19 --test_batch_size 19 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 2916 --GP_kernel spectral --exp_name spectral --dataset_name QMUL --seed 7 --iter_train 10000 --iter_test 500 --Backbone Conv3 --train_batch_size 19 --test_batch_size 19 --train_model


################################################
# NGGP - NN Linear
################################################

CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 40 --GP_kernel nn_linear --exp_name nn_linear --dataset_name sines --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 40 --GP_kernel nn_linear --exp_name nn_linear --dataset_name mixed_noise_sines --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel nn_linear --exp_name nn_linear --dataset_name NDX100 --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel nn_linear --exp_name nn_linear --dataset_name EEG --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 5 --GP_kernel nn_linear --exp_name nn_linear --dataset_name Power --seed 7 --iter_train 10000 --iter_test 500 --Backbone MLP2 --train_batch_size 10 --test_batch_size 200 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 2916 --GP_kernel nn_linear --exp_name nn_linear --dataset_name QMUL --seed 7 --iter_train 10000 --iter_test 500 --Backbone Conv3 --train_batch_size 19 --test_batch_size 19 --in_range --train_model
CUDA_VISIBLE_DEVICES=0 python main.py --model NGGP --data_dim 2916 --GP_kernel nn_linear --exp_name nn_linear --dataset_name QMUL --seed 7 --iter_train 10000 --iter_test 500 --Backbone Conv3 --train_batch_size 19 --test_batch_size 19 --train_model
