import torch
from metrics import compute_sat_level, compute_accuracy, SatAgg, Forall, Not, And, Implies
from predicate import (Diabetic, GlucoseHigh, GlucoseLow, BMIHigh, BMINormal, 
                      AgeHigh, AgeLow, DPFHigh, DPFLow)
import ltn
import os
import joblib
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_medical_axioms(x_var):
    """Create medical knowledge axioms"""
    axioms = [
        # Positive rules (leading to diabetes)
        Implies(GlucoseHigh(x_var), Diabetic(x_var)),
        Implies(BMIHigh(x_var), Diabetic(x_var)),
        Implies(AgeHigh(x_var), Diabetic(x_var)),
        Implies(DPFHigh(x_var), Diabetic(x_var)),
        Implies(And(GlucoseHigh(x_var), BMIHigh(x_var)), Diabetic(x_var)),

        # Negative rules (not leading to diabetes)
        Implies(GlucoseLow(x_var), Not(Diabetic(x_var))),
        Implies(BMINormal(x_var), Not(Diabetic(x_var))),
        Implies(AgeLow(x_var), Not(Diabetic(x_var))),
        Implies(DPFLow(x_var), Not(Diabetic(x_var)))
    ]
    return axioms

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # weight for positive class
        self.gamma = gamma  # focusing parameter
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: raw logits
        # targets: binary labels (0 or 1)

        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets.float(), reduction='none')
        probs = torch.sigmoid(inputs)
        pt = torch.where(targets == 1, probs, 1 - probs)
        loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def train_model(train_loader, test_loader, scaler, epochs=500, lr=0.001, axiom_weight=0.3, alpha=0.50):
    # Collect all parameters for optimization
    all_params = list(Diabetic.parameters())
    all_params += list(GlucoseHigh.parameters())
    all_params += list(GlucoseLow.parameters())
    all_params += list(BMIHigh.parameters())
    all_params += list(BMINormal.parameters())
    all_params += list(AgeHigh.parameters())
    all_params += list(AgeLow.parameters())
    all_params += list(DPFHigh.parameters())
    all_params += list(DPFLow.parameters())

    optimizer = torch.optim.AdamW(all_params, lr=lr)
    #criterion = torch.nn.BCELoss()  # BCE loss for supervised training
    criterion = FocalLoss(alpha=0.25, gamma=2)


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

            # Medical axioms loss
            x_all_var = ltn.Variable("x_all", data)
            medical_axioms = create_medical_axioms(x_all_var)
            axiom_sats = [Forall(x_all_var, axiom) for axiom in medical_axioms]
            axiom_sat = SatAgg(*axiom_sats)

            # Total fuzzy satisfaction loss
            total_sat = SatAgg(supervision_sat, axiom_weight * axiom_sat)
            fuzzy_loss = 1 - total_sat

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