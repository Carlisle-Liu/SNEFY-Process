import argparse


def parse_args():
    parser = argparse.ArgumentParser(description = 'SNEFY Process Script')

    ## SquareNet Params
    parser.add_argument("--Noise_Var",      type = float,  default = 0.1,      help = "Small noise variance introduce to keep Cholesky stable during training.")
    # The input dimension of SN follows the "data_dim" in "Dataset Params".
    parser.add_argument("--SN_dim_latent",  type = int,    default = 100,        help = "n of SquareNet")
    parser.add_argument("--SN_dim_out",     type = int,    default = 50,        help = "m of SquareNet")

    ## GP Params
    parser.add_argument("--Base_GP_Kernel",  type = str,   default = "linear", choices = ["spectral", "linear", "RBF"])
    parser.add_argument("--num_mixture",     type = int,   default = 4, help = "Number of spectral kernel mixtures.")

    ## Backbone Params
    # The output dimension of Backbone follows the "data_dim" in "Dataset Params".
    parser.add_argument("--final_layer",     type = str,   default = 'spectral_mixture')

    ## Dataset Params
    parser.add_argument("--dataset_name",      type = str,  default = "NDX100")
    parser.add_argument("--train_batch_size",  type = int,  default = 10)
    parser.add_argument("--test_batch_size",   type = int,  default = 200)
    parser.add_argument("--support_size",      type = int,  default = 5)
    parser.add_argument("--iter_train",        type = int,  default = 50000)
    parser.add_argument("--iter_test",         type = int,  default = 10)
    parser.add_argument("--in_range",          type = bool, default = True,  help = "whether to sample in-range or out-of-range data.")
    parser.add_argument("--data_dim",          type = int,  default = 500)

    ## Sines Dataset Params
    parser.add_argument("--data_noise",         type = float,   default = 0.1,   help = "data noise in sines dataset")

    ## Nasdaq100 Dataset Params
    parser.add_argument("--NDX100_data_dir",    type = str,     default = "./dataset/Nasdaq100/nasdaq100_padding.csv")
    parser.add_argument("--NDX100_query_num",   type = int,     default = 10,      help = "number of data points to predict upon.")
    parser.add_argument("--NDX100_window",      type = int,     default = 10)
    parser.add_argument("--NDX100_norm_data",   type = bool,    default = True,   help = "whether to min-max normalise the raw data.")
    parser.add_argument("--NDX100_test_ratio",  type = float,   default = 0.3,    help = "ratio of test data for in-range evaluation.")


    ## General Params
    parser.add_argument("--mode",        type = str,    default = "train",  choices = ["train", "eval"])
    parser.add_argument("--model_train", type = bool,   default = True,    help = "whether to train a new model.")
    parser.add_argument("--model_eval",  type = bool,   default = True,    help = "whether to evaluate the model.")
    parser.add_argument("--train_seed",  type = str,    default = 7,       help = "training random seed")
    parser.add_argument("--test_seed",   type = str,    default = 0,       help = "testing random seed")
    parser.add_argument("--exp_name",    type = str,    default = "Cosine_Layer_v4", )
    parser.add_argument("--lr_all",      type = float,  default = None,    nargs = '?', const = None, help = "A global learning rate for all components of SP.")
    

    # Debug plotting output
    parser.add_argument("--plot_train", type = bool, default = False)

    return parser.parse_args()
