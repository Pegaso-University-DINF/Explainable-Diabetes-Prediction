import torch
from metrics import compute_sat_level, compute_accuracy, SatAgg, Forall, Not, And, Implies, Or
from predicate import (Diabetic, GlucoseDiabetic, GlucoseNormal, GlucosePre, BMINormal, BMIUnder, BMIOver, BMIObese, AgeYoung, AgeRisk, DPFHigh, DPFLow)

import ltn
import os
import joblib
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(train_loader, test_loader, scaler, epochs=500, lr=0.001, axiom_weight=0.3, alpha=0.50):
 # Collect all parameters for optimization
    all_params = list(Diabetic.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=lr)
    criterion = torch.nn.BCELoss()  # BCE loss for supervised training
    #criterion = FocalLoss(alpha=0.25, gamma=1)
    # Balance by class frequency

    for epoch in range(epochs):
        total_loss = 0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()

            # Forward pass for BCE loss (Diabetic.model should output probabilities with sigmoid)
            outputs = Diabetic.model(data).squeeze()
            bce_loss = criterion(outputs, labels.float())

            # Fuzzy logic supervision loss
            x_pos = data[labels == 1]
            x_neg = data[labels == 0]

            if len(x_pos) > 0:
                x_pos_var = ltn.Variable("x_pos", x_pos)
                pos_sat = Forall(x_pos_var, Diabetic(x_pos_var))
            else:
                pos_sat = torch.tensor(1.0, device=device)

            if len(x_neg) > 0:
                x_neg_var = ltn.Variable("x_neg", x_neg)
                neg_sat = Forall(x_neg_var, Not(Diabetic(x_neg_var)))
            else:
                neg_sat = torch.tensor(1.0, device=device)

            supervision_sat = SatAgg(pos_sat, neg_sat)
           
            # Total fuzzy satisfaction loss
            fuzzy_loss = 1 - supervision_sat

            # Combine BCE and fuzzy losses with weight alpha
            loss = alpha * bce_loss + (1 - alpha) * fuzzy_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 20 == 0:
            train_sat = compute_sat_level(train_loader, Diabetic)
            test_sat = compute_sat_level(test_loader, Diabetic)
            train_acc = compute_accuracy(train_loader, Diabetic.model)
            test_acc = compute_accuracy(test_loader, Diabetic.model)
            print(f"Epoch {epoch} | Loss: {total_loss/len(train_loader):.4f} | "
                  f"Train Sat: {train_sat:.3f} | Test Sat: {test_sat:.3f} | "
                  f"Train Acc: {train_acc:.3f} | Test Acc: {test_acc:.3f}")

    # Save the trained Diabetic model after training
    model_path_diabetic = "diabetic_model.pth"
    torch.save(Diabetic.model.state_dict(), model_path_diabetic)
    print(f"\nModel saved to {os.path.abspath(model_path_diabetic)}")
    joblib.dump(scaler, "scaler.pkl")
    print("Scaler saved to scaler.pkl")