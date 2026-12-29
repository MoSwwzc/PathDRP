import random
import numpy as np
import torch
import os
import math
from sklearn.metrics import auc, precision_recall_curve


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    if torch.cuda.device_count() > 0:
        torch.cuda.manual_seed_all(seed)


def wrap_params(training_params, type="unlabeled"):
    aux_dict = {
        k: v for k, v in training_params.items() if k not in ["unlabeled", "labeled"]
    }
    aux_dict.update(**training_params[type])
    return aux_dict


def safe_make_dir(new_folder_name):
    if not os.path.exists(new_folder_name):
        os.makedirs(new_folder_name)


def dict_to_str(d):
    return "_".join(["_".join([k, str(v)]) for k, v in d.items()])


def write_to_logs(dir, str):
    with open(dir, "a") as f:
        f.write(str + "\n")


def print_logs(log_dir, str, brief_log_dir=None):
    print(str)
    write_to_logs(log_dir, str)
    if brief_log_dir is not None:
        write_to_logs(brief_log_dir, str)


def auprc(y_true, y_score):
    lr_precision, lr_recall, _ = precision_recall_curve(y_true=y_true, y_score=y_score)
    return auc(lr_recall, lr_precision)


def uniform(size, tensor):
    if tensor is not None:
        bound = 1.0 / math.sqrt(size)
        tensor.data.uniform_(-bound, bound)
