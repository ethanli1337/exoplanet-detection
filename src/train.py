import torch 
import torch.nn as nn 
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

from model import ExoplanetModel 
from data_loader import load_data

X, y = load_data("data/raw/exoTrain.csv")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)