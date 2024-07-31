import argparse


def parse_args():
    parser = argparse.ArgumentParser(description = 'SNEFY Process Script')

    parser.add_argument("--model_name",     type = str,    default = 'SP',    choices = ['SP', 'DKT'])

    ## SquareNet Params
    parser.add_argument("--Noise_Var",      type = float,  default = 0.1,      help = "Small noise variance introduce to keep Cholesky stable during training.")
    # The input dimension of SN follows the "data_dim" in "Dataset Params".
    parser.add_argument("--SN_dim_latent",  type = int,    default = 10,        help = "n of SquareNet")
    parser.add_argument("--SN_dim_out",     type = int,    default = 10,        help = "m of SquareNet")

    ## GP Params
    parser.add_argument("--Base_GP_Kernel",  type = str,   default = "linear", choices = ["spectral", "linear", "RBF"])
    parser.add_argument("--num_mixture",     type = int,   default = 4, help = "Number of spectral kernel mixtures.")

    ## Backbone Params
    # The output dimension of Backbone follows the "data_dim" in "Dataset Params".
    parser.add_argument("--final_layer",     type = str,   default = 'spectral_mixture',   choices = ['spectral_mixture', 'linear'])

    # Variational SP Params
    parser.add_argument("--iter_varpost",      type = int,  default = 100, help = "Number of iterations of for solving variational inference")
    #TODO: https://stackoverflow.com/questions/44561722/why-in-argparse-a-true-is-always-true
    parser.add_argument("--variational",       default=False, action='store_true', help = "Don't use for ExactSPModel. Use for Variational model")

    ## Dataset Params
    parser.add_argument("--dataset_name",      type = str,  default = "sines",   choices = ['sines', 'NDX100', 'EEG', 'QMUL'])
    parser.add_argument("--train_batch_size",  type = int,  default = 10)
    parser.add_argument("--test_batch_size",   type = int,  default = 200)
    parser.add_argument("--support_size",      type = int,  default = 5)
    parser.add_argument("--iter_train",        type = int,  default = 20000)
    parser.add_argument("--iter_test",         type = int,  default = 500)
    parser.add_argument("--in_range",          type = bool, default = True,  help = "whether to sample in-range or out-of-range data.")
    parser.add_argument("--data_dim",          type = int,  default = 40)
    parser.add_argument("--label_dim",         type = int,  default = 1)

    ## QMUL Dataset Params
    parser.add_argument("--QMUL_data_dir",      type = str,     default = "../Projects//SNEFY_Process/clean/dataset/QMUL/images")
    parser.add_argument("--QMUL_batch_size",    type = int,     default = 1,     help = "number of person to sample in each batch. Set to 1 to be in line with DKT and NGGP.")

    ## Sines Dataset Params
    # parser.add_argument("--sines_noise_var",   type = float,   default = 0.1,   help = "data noise in sines dataset")
    parser.add_argument("--sines_noise_type",   type = str,     default = "homogeneous",   choices = ["homogeneous", "heterogeneous"])

    ## Nasdaq100 Dataset Params
    parser.add_argument("--NDX100_data_dir",    type = str,     default = "./dataset/Nasdaq100/nasdaq100_padding.csv")

    ## EGG Dataset Params
    parser.add_argument("--EEG_data_dir_in",    type = str,     default = "./dataset/EEG/A001SB1_1.csv")
    parser.add_argument("--EEG_data_dir_out",   type = str,     default = "./dataset/EEG/A003SB1_1.csv")
    parser.add_argument("--EEG_query_num",      type = int,     default = 10,     help = "number of data points to predict upon.")
    parser.add_argument("--EEG_window",         type = int,     default = 10)
    parser.add_argument("--EEG_norm_data",      type = bool,    default = True,   help = "whether to min-max normalise the raw data.")
    parser.add_argument("--EEG_test_ratio",     type = float,   default = 0.3,    help = "ratio of test data for in-range evaluation.")

    ## General Params
    parser.add_argument("--device",        type = str,    default = "cuda",    choices = ["cpu", "cuda"])
    parser.add_argument("--mode",          type = str,    default = "train",  choices = ["train", "eval"])
    parser.add_argument("--train_model",   action = "store_true",    help = "whether to train a new model.")
    parser.add_argument("--train_seed",    type = str,    default = 0,       help = "training random seed")
    parser.add_argument("--eval_seed",     type = str,    default = 0,       help = "testing random seed")
    parser.add_argument("--exp_name",      type = str,    default = "SP_Linear_Homo", )
    parser.add_argument("--lr_all",        type = float,  default = None,    nargs = '?', const = None, help = "A global learning rate for all components of SP.")
    

    # Debug plotting output
    parser.add_argument("--plot_train", type = bool, default = False)







    # ## Nasdaq100 Dataset Params
    # parser.add_argument("--NDX100_data_dir",    type = str,     default = "./dataset/Nasdaq100/nasdaq100_padding.csv")
    # parser.add_argument("--NDX100_query_num",   type = int,     default = 10,     help = "number of data points to predict upon.")
    # parser.add_argument("--NDX100_window",      type = int,     default = 10)
    # parser.add_argument("--NDX100_norm_data",   type = bool,    default = True,   help = "whether to min-max normalise the raw data.")
    # parser.add_argument("--NDX100_test_ratio",  type = float,   default = 0.3,    help = "ratio of test data for in-range evaluation.")




    return parser.parse_args()
