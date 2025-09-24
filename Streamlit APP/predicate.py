# models/predicate.py

import torch
import torch.nn as nn
import ltn
import joblib

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the fitted scaler
scaler = joblib.load("scaler.pkl")


class DiabeticModel(nn.Module):
    def __init__(self):
        super(DiabeticModel, self).__init__()
        self.layer1 = nn.Linear(8, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer2 = nn.Linear(64, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.layer3 = nn.Linear(64, 1)
        self.elu = nn.ELU()
        self.dropout = nn.Dropout(0.20)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.dropout(self.elu(self.bn1(self.layer1(x))))
        x = self.dropout(self.elu(self.bn2(self.layer2(x))))
        return self.sigmoid(self.layer3(x))

model = DiabeticModel().to(device)

# Define the LTN predicate
Diabetic = ltn.Predicate(model=model)

# Thresholds in raw (unscaled) space
raw_thresholds = {
    "glucose_high": [0, 126, 0, 0, 0, 0, 0, 0],
    "glucose_low": [0, 100, 0, 0, 0, 0, 0, 0],
    "bmi_high": [0, 0, 0, 0, 0, 30.0, 0, 0],
    "bmi_low": [0, 0, 0, 0, 0, 18.5, 0, 0],
    "bmi_normal_high": [0, 0, 0, 0, 0, 24.9, 0, 0],
    "age_high": [0, 0, 0, 0, 0, 0, 0, 45.0],
    "age_low": [0, 0, 0, 0, 0, 0, 0, 35.0],
    "dpf_high": [0, 0, 0, 0, 0, 0, 0.5, 0],
    "dpf_low": [0, 0, 0, 0, 0, 0, 0.2, 0]
}

# Scale each threshold vector
scaled_thresholds = {k: scaler.transform([v])[0] for k, v in raw_thresholds.items()}

# Define scaled logic in models
class GlucoseHighModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 1:2] - scaled_thresholds["glucose_high"][1]))

class GlucoseLowModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (scaled_thresholds["glucose_low"][1] - x[:, 1:2]))

class BMIHighModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 5:6] - scaled_thresholds["bmi_high"][5]))

class BMINormalModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 5:6] - scaled_thresholds["bmi_low"][5])) * \
               torch.sigmoid(10 * (scaled_thresholds["bmi_normal_high"][5] - x[:, 5:6]))

class AgeHighModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 7:8] - scaled_thresholds["age_high"][7]))

class AgeLowModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (scaled_thresholds["age_low"][7] - x[:, 7:8]))

class DPFHighModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 6:7] - scaled_thresholds["dpf_high"][6]))

class DPFLowModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (scaled_thresholds["dpf_low"][6] - x[:, 6:7]))

# Create LTN predicates for medical conditions
GlucoseHigh = ltn.Predicate(model=GlucoseHighModel().to(device))
GlucoseLow = ltn.Predicate(model=GlucoseLowModel().to(device))
BMIHigh = ltn.Predicate(model=BMIHighModel().to(device))
BMINormal = ltn.Predicate(model=BMINormalModel().to(device))
AgeHigh = ltn.Predicate(model=AgeHighModel().to(device))
AgeLow = ltn.Predicate(model=AgeLowModel().to(device))
DPFHigh = ltn.Predicate(model=DPFHighModel().to(device))
DPFLow = ltn.Predicate(model=DPFLowModel().to(device))