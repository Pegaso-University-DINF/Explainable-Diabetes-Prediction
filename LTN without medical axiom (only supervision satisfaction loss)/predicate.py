import torch
import torch.nn as nn
import ltn
import joblib

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the fitted scaler
scaler = joblib.load("scaler.pkl")

#  Diabetic model 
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
Diabetic = ltn.Predicate(model=model)

#  Fixed threshold predicates 
# Thresholds in raw space
raw_thresholds = {
    "glucose_normal": [0, 100, 0, 0, 0, 0, 0, 0],
    "glucose_pre": [0, 110, 0, 0, 0, 0, 0, 0],
    "glucose_diabetic": [0, 126, 0, 0, 0, 0, 0, 0],
    "bmi_under": [0, 0, 0, 0, 0, 18.5, 0, 0],
    "bmi_normal": [0, 0, 0, 0, 0, 24.9, 0, 0],
    "bmi_over": [0, 0, 0, 0, 0, 25.0, 0, 0],
    "bmi_obese": [0, 0, 0, 0, 0, 30.0, 0, 0],
    "age_young": [0, 0, 0, 0, 0, 0, 0, 35],
    "age_risk": [0, 0, 0, 0, 0, 0, 0, 45],
    "dpf_low": [0, 0, 0, 0, 0, 0, 0.2, 0],
    "dpf_high": [0, 0, 0, 0, 0, 0, 0.5, 0]
}

# Scale thresholds
scaled_thresholds = {k: scaler.transform([v])[0] for k, v in raw_thresholds.items()}

# Glucose predicates
class GlucoseNormalModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (scaled_thresholds["glucose_normal"][1] - x[:, 1:2]))

class GlucosePreModel(nn.Module):
    def forward(self, x):
        low = torch.sigmoid(10 * (x[:, 1:2] - scaled_thresholds["glucose_normal"][1]))
        high = torch.sigmoid(10 * (scaled_thresholds["glucose_diabetic"][1] - x[:, 1:2]))
        return low * high

class GlucoseDiabeticModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 1:2] - scaled_thresholds["glucose_diabetic"][1]))

GlucoseNormal = ltn.Predicate(model=GlucoseNormalModel().to(device))
GlucosePre = ltn.Predicate(model=GlucosePreModel().to(device))
GlucoseDiabetic = ltn.Predicate(model=GlucoseDiabeticModel().to(device))

# BMI predicates
class BMIUnderModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (scaled_thresholds["bmi_under"][5] - x[:, 5:6]))

class BMINormalModel(nn.Module):
    def forward(self, x):
        lower = torch.sigmoid(10 * (x[:, 5:6] - scaled_thresholds["bmi_under"][5]))
        upper = torch.sigmoid(10 * (scaled_thresholds["bmi_normal"][5] - x[:, 5:6]))
        return lower * upper

class BMIOverModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 5:6] - scaled_thresholds["bmi_normal"][5]))

class BMIObeseModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 5:6] - scaled_thresholds["bmi_over"][5]))

BMIUnder = ltn.Predicate(model=BMIUnderModel().to(device))
BMINormal = ltn.Predicate(model=BMINormalModel().to(device))
BMIOver = ltn.Predicate(model=BMIOverModel().to(device))
BMIObese = ltn.Predicate(model=BMIObeseModel().to(device))

# Age predicates
class AgeYoungModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (scaled_thresholds["age_young"][7] - x[:, 7:8]))

class AgeRiskModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 7:8] - scaled_thresholds["age_risk"][7]))

AgeYoung = ltn.Predicate(model=AgeYoungModel().to(device))
AgeRisk = ltn.Predicate(model=AgeRiskModel().to(device))

# DPF predicates
class DPFLowModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (scaled_thresholds["dpf_low"][6] - x[:, 6:7]))

class DPFHighModel(nn.Module):
    def forward(self, x):
        return torch.sigmoid(10 * (x[:, 6:7] - scaled_thresholds["dpf_high"][6]))

DPFLow = ltn.Predicate(model=DPFLowModel().to(device))
DPFHigh = ltn.Predicate(model=DPFHighModel().to(device))
