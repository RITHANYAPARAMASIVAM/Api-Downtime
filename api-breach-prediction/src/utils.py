import yaml
import joblib
import os
import logging
import numpy as np
import random

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg

def save_model(obj, path: str):
    joblib.dump(obj, path)

def load_model(path: str):
    return joblib.load(path)

def set_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
