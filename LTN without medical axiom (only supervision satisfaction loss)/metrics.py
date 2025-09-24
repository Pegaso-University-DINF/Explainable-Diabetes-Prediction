# utils/metrics.py

import ltn
import torch
import numpy as np
from sklearn.metrics import accuracy_score

# Define logical connectives and quantifiers
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
And = ltn.Connective(ltn.fuzzy_ops.AndProd())
Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier="f")
SatAgg = ltn.fuzzy_ops.SatAgg()
Or= ltn.Connective(ltn.fuzzy_ops.OrMax())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def compute_sat_level(loader, predicate):
    total_sat = 0
    for data, labels in loader:
        data, labels = data.to(device), labels.to(device)
        x_pos = data[labels == 1]
        x_neg = data[labels == 0]
        x_pos_var = ltn.Variable("x_pos", x_pos)
        x_neg_var = ltn.Variable("x_neg", x_neg)
        sat = SatAgg(
            Forall(x_pos_var, predicate(x_pos_var)),
            Forall(x_neg_var, Not(predicate(x_neg_var)))
        )
        total_sat += sat
    return total_sat / len(loader)

def compute_accuracy(loader, model):
    total_acc = 0
    for data, labels in loader:
        data, labels = data.to(device), labels.to(device)
        predictions = model(data).detach().cpu().numpy()
        predictions = (predictions > 0.5).astype(int).flatten()
        total_acc += accuracy_score(labels.cpu().numpy(), predictions)
    return total_acc / len(loader)