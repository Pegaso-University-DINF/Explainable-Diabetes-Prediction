# main.py

from data_loader import load_data, create_data_loaders
from train import train_model
import torch

def main():
    X, y, scaler = load_data("diabetes.csv")
    train_loader, test_loader = create_data_loaders(X, y)
    train_model(train_loader, test_loader, scaler, axiom_weight=0.40)  # You can adjust axiom_weight 0.45

if __name__ == "__main__":
    main()