# main.py

from data_loader import load_data, create_data_loaders
from train import train_model
import torch

def main():
    X, y, scaler = load_data("diabetes.csv")
    train_loader, test_loader = create_data_loaders(X, y)
    # Train with automatic axiom generation (default)
    train_model(train_loader, test_loader, scaler, 
           use_auto_axioms=True, tree_depth=3)
if __name__ == "__main__":
    main()


