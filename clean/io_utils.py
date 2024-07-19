import argparse


def parse_args():
    parser = argparse.ArgumentParser(description = 'SNEFY Process Script')

    # SquareNet Params
    parser.add_argument("--Noise_Var", type = float, default = 0.1, help = "Small noise variance introduce to keep Cholesky stable during training.")
    parser.add_argument("--SN_dim_in", type = int, default = 5, help = "d of SquareNet")
    parser.add_argument("--SN_dim_latent", type = int, default = 2, help = "n of SquareNet")
    parser.add_argument("--SN_dim_out", type = int, default = 1, help = "m of SquareNet")
    parser.add_argument("--mode", type = str, default = "train", choices = ["train", "eval"])

    # GP Params
    parser.add_argument("--Base_GP_Kernel", type = str, default = "spectral", choices = ["spectral", "linear", "RBF"])
    parser.add_argument("--spectral_kernel_mixture_num", type = int, default = 4)

    # Backbone Params
    parser.add_argument("--MLP_out_dim", type = int, default = 5)
    parser.add_argument("--final_layer", type = str, default = 'linear')

    # Dataset Params
    parser.add_argument("--train_batch_size", type = int, default = 10)
    parser.add_argument("--test_batch_size", type = int, default = 200)
    parser.add_argument("--support_size", type = int, default = 5)
    parser.add_argument("--iter_train", type = int, default = 50000)
    parser.add_argument("--iter_test", type = int, default = 10)
    parser.add_argument("--in_range", type = bool, default = True, help = "whether to sample in-range or out-of-range data.")
    parser.add_argument("--data_dim", type = int, default = 5)

    # Model General Params
    parser.add_argument("--save_dir", type = str, default = "./SP_weight")

    # Debug plotting output
    parser.add_argument("--plot_train", type = bool, default=False)

    return parser.parse_args()
