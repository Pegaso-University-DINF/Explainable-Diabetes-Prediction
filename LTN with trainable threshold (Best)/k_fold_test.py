import torch
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import TensorDataset, DataLoader

from data_loader import load_data
from predicate import Diabetic

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Data 
X, y, scaler = load_data("diabetes.csv")

#  Load Trained Model 
Diabetic.model.load_state_dict(torch.load("diabetic_model.pth", map_location=device))
Diabetic.model.to(device)
Diabetic.model.eval()

#  Evaluation Function 
def evaluate_model(X_test, y_test, batch_size=64):
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_labels = [], []

    with torch.no_grad():
        for data, labels in loader:
            outputs = Diabetic.model(data).squeeze()
            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    y_true = np.array(all_labels)
    y_scores = np.array(all_preds)

    # ROC-based optimal threshold
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    y_pred = (y_scores >= optimal_threshold).astype(int)
    import joblib
    joblib.dump(optimal_threshold, "optimal_threshold.pkl")

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "AUC-ROC": roc_auc_score(y_true, y_scores),
        "Optimal Threshold": optimal_threshold
    }

    return metrics

#  K-Fold Test 
def kfold_test(X, y, k=10):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"\n--- Fold {fold+1} ---")
        X_test, y_test = X[test_idx], y[test_idx]
        metrics = evaluate_model(X_test, y_test)
        fold_metrics.append(metrics)
        print({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in metrics.items()})

    # Compute mean ± std for each metric
    print("\n--- K-Fold Averages ---")
    keys = fold_metrics[0].keys()
    for key in keys:
        vals = [m[key] for m in fold_metrics]
        if isinstance(vals[0], float):
            print(f"{key}: {np.mean(vals):.3f} ± {np.std(vals):.3f}")
        else:
            print(f"{key}: {vals}")

#  Run K-Fold 
kfold_test(X, y, k=10)
