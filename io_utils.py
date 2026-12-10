import argparse


def parse_args():
    parser = argparse.ArgumentParser(description = 'SNEFY Process Script')

    ## Model parameters.
    parser.add_argument("--model",             type = str,    default = 'DKT',         choices = ['SP', 'DKT', 'NGGP'])
    # SquareNet (SN)
    parser.add_argument("--SN_noise_var",      type = float,  default = 0.0001,        help = "Small noise variance introduce to keep Cholesky stable during training.")
    parser.add_argument("--SN_dim_latent",     type = int,    default = 500,            help = "n of SquareNet")
    parser.add_argument("--SN_dim_out",        type = int,    default = 500,            help = "m of SquareNet")
    parser.add_argument("--SN_final_layer",    type = str,    default = 'spectral',    choices = ['spectral', 'linear'])
    # Gaussian Process (GP)
    parser.add_argument("--GP_kernel",         type = str,    default = "spectral",    choices = ["spectral", "linear", "RBF", "nn_linear"])
    # Backbone
    parser.add_argument("--Backbone",          type = str,    default = "MLP2",        choices = ['MLP2', 'Conv3', 'None'])


    ## Dataset Params
    parser.add_argument("--dataset_name",      type = str,    default = "EEG",         choices = ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power', 'QMUL'])
    parser.add_argument("--train_batch_size",  type = int,    default = 10)
    parser.add_argument("--test_batch_size",   type = int,    default = 10)
    parser.add_argument("--support_size",      type = int,    default = 5)
    parser.add_argument("--iter_train",        type = int,    default = 10000)
    parser.add_argument("--iter_test",         type = int,    default = 500)
    parser.add_argument("--in_range",          action = "store_true",                  help = "whether to sample in-range or out-of-range data.")
    parser.add_argument("--data_dim",          type = int,    default = 40)
    parser.add_argument("--label_dim",         type = int,    default = 1)
    
    
    ## Training parameters.
    parser.add_argument("--seed",              type = int,    default = 7,             help = "Random seed for model reproducibility.")
    parser.add_argument("--device",            type = str,    default = "cuda",        choices = ["cpu", "cuda"])
    parser.add_argument("--mode",              type = str,    default = "train",       choices = ["train", "eval", "valid"])
    parser.add_argument("--train_model",       action = "store_true",                  help = "whether to train a new model.")
    parser.add_argument("--exp_name",          type = str,    default = "SP",          help = "File name to save the model weight.")
    parser.add_argument("--valid_int",         type = int,    default = 50000,           help = "Validation interval (iterations between periodic evaluations).")
    parser.add_argument("--valid_iter_test",   type = int,    default = 0,             help = "Eval iterations per periodic validation (0 = use iter_test).")
    parser.add_argument("--weight_decay",      type = float,  default = 0.0,          help = "Weight decay featured in optimiser.")
    parser.add_argument("--overwrite",         action = "store_true",                  help = "Overwrite the experiment directory if already exists.")
    parser.add_argument("--grad_clip",         type = float,  default = 0.0,           help = "Clip gradients to this max L2 norm each step (0 = disabled).")
    parser.add_argument("--skip_nonfinite_grad", action = "store_true",                help = "Skip the optimiser step when any gradient is NaN/Inf (keeps weights intact).")


    ## Dataset parameters.
    parser.add_argument("--QMUL_data_dir",     type = str,    default = "./dataset/QMUL/images")
    parser.add_argument("--NDX100_data_dir",   type = str,    default = "./dataset/Nasdaq100/nasdaq100_padding.csv")
    parser.add_argument("--EEG_data_dir",      type = str,    default = "./dataset/EEG")
    parser.add_argument("--Power_data_dir",    type = str,    default = "./dataset/Power/household_power_consumption.txt")


    ## Weights & Biases logging.
    parser.add_argument("--use_wandb",      action = "store_true",                  help = "Track the run with Weights & Biases.")
    parser.add_argument("--wandb_project",  type = str,    default = "SNEFY-Process", help = "W&B project name.")
    parser.add_argument("--wandb_entity",   type = str,    default = None,          help = "W&B entity (team/user); defaults to your logged-in entity.")
    parser.add_argument("--wandb_mode",     type = str,    default = "online",      choices = ["online", "offline", "disabled"], help = "W&B logging mode.")
    parser.add_argument("--wandb_run_name", type = str,    default = None,          help = "Explicit W&B run name; defaults to model_dataset_exp_seed.")
    parser.add_argument("--wandb_log_int",  type = int,    default = 1,             help = "Log training metrics to W&B every N iterations.")


    # Variational SP Params
    parser.add_argument("--iter_varpost",      type = int,    default = 200, help = "Number of iterations of for solving variational inference")
    #TODO: https://stackoverflow.com/questions/44561722/why-in-argparse-a-true-is-always-true
    parser.add_argument("--variational",       default=False, action='store_true', help = "Don't use for ExactSPModel. Use for Variational model")



    # Debug plotting output
    parser.add_argument("--plot_train",        type = bool, default = False)


    return parser.parse_args()
