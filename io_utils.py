import argparse


def parse_args():
    parser = argparse.ArgumentParser(description = 'SNEFY Process Script')

    ## Model parameters.
    parser.add_argument("--model",            type = str,    default = 'DKT',        choices = ['SP', 'DKT'])
    # SquareNet Params
    parser.add_argument("--SN_noise_var",     type = float,  default = 0.0001,       help = "Small noise variance introduce to keep Cholesky stable during training.")
    parser.add_argument("--SN_dim_latent",    type = int,    default = 2,            help = "n of SquareNet")
    parser.add_argument("--SN_dim_out",       type = int,    default = 1,            help = "m of SquareNet")
    parser.add_argument("--SN_final_layer",   type = str,    default = 'spectral',   choices = ['spectral', 'linear'])
    # GP Params
    parser.add_argument("--GP_kernel",        type = str,    default = "spectral",   choices = ["spectral", "linear", "RBF", "nn_linear"])


    ## Dataset Params
    parser.add_argument("--dataset_name",      type = str,    default = "EEG",   choices = ['sines', 'NDX100', 'EEG', 'QMUL', 'NDX100_NGGP', 'EEG_NGGP'])
    parser.add_argument("--train_batch_size",  type = int,    default = 10)
    parser.add_argument("--test_batch_size",   type = int,    default = 10)
    parser.add_argument("--support_size",      type = int,    default = 5)
    parser.add_argument("--iter_train",        type = int,    default = 10000)
    parser.add_argument("--iter_test",         type = int,    default = 500)
    parser.add_argument("--in_range",          type = bool,   default = True,  help = "whether to sample in-range or out-of-range data.")
    parser.add_argument("--data_dim",          type = int,    default = 5)
    parser.add_argument("--label_dim",         type = int,    default = 1)
    
    
    ## Training parameters.
    parser.add_argument("--seed",          type = int,    default = 0,       help = "Random seed for model reproducibility.")
    parser.add_argument("--device",        type = str,    default = "cuda",    choices = ["cpu", "cuda"])
    parser.add_argument("--mode",          type = str,    default = "train",  choices = ["train", "eval"])
    parser.add_argument("--train_model",   action = "store_true",    help = "whether to train a new model.")
    parser.add_argument("--train_seed",    type = str,    default = 0,       help = "training random seed")
    parser.add_argument("--eval_seed",     type = str,    default = 0,       help = "testing random seed")
    parser.add_argument("--exp_name",      type = str,    default = "Random_Trial", )
    parser.add_argument("--lr_all",        type = float,  default = None,    nargs = '?', const = None, help = "A global learning rate for all components of SP.")
    

    ## Dataset parameters.
    parser.add_argument("--QMUL_data_dir",     type = str,  default = "../Projects//SNEFY_Process/clean/dataset/QMUL/images")
    parser.add_argument("--NDX100_data_dir",   type = str,  default = "./dataset/Nasdaq100/nasdaq100_padding.csv")
    parser.add_argument("--EEG_data_dir",      type = str,  default = "./dataset/EEG")
    parser.add_argument("--sines_noise_type",  type = str,  default = "homogeneous",  choices = ["homogeneous", "heterogeneous"])



    # Variational SP Params
    parser.add_argument("--iter_varpost",      type = int,    default = 200, help = "Number of iterations of for solving variational inference")
    #TODO: https://stackoverflow.com/questions/44561722/why-in-argparse-a-true-is-always-true
    parser.add_argument("--variational",       default=False, action='store_true', help = "Don't use for ExactSPModel. Use for Variational model")



    # Debug plotting output
    parser.add_argument("--plot_train", type = bool, default = False)


    return parser.parse_args()
