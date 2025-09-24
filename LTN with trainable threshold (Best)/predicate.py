import torch
import torch.nn as nn
import ltn
import joblib

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the fitted scaler
scaler = joblib.load("scaler.pkl")

# Neural network for Diabetic predicate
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


#Trainable predicate class 
class TrainableThreshold(nn.Module):
    def __init__(self, feature_idx, init_threshold, slope=10.0, train_slope=True):
        super(TrainableThreshold, self).__init__()
        self.feature_idx = feature_idx
        self.threshold = nn.Parameter(torch.tensor(init_threshold, dtype=torch.float32))
        self.slope = nn.Parameter(torch.tensor(slope, dtype=torch.float32),
                                  requires_grad=train_slope) 

    def forward(self, x):
        feature = x[:, self.feature_idx:self.feature_idx+1]
        return torch.sigmoid(self.slope * (feature - self.threshold))


#Defining candidate thresholds 
# Glucose (mg/dL)
GlucoseNormal   = ltn.Predicate(model=TrainableThreshold(1, scaler.transform([[0, 100, 0, 0, 0, 0, 0, 0]])[0][1]).to(device))
GlucosePre      = ltn.Predicate(model=TrainableThreshold(1, scaler.transform([[0, 110, 0, 0, 0, 0, 0, 0]])[0][1]).to(device))  # between 100–125
GlucoseDiabetic = ltn.Predicate(model=TrainableThreshold(1, scaler.transform([[0, 126, 0, 0, 0, 0, 0, 0]])[0][1]).to(device))

# BMI (kg/m^2) 
BMIUnder   = ltn.Predicate(model=TrainableThreshold(5, scaler.transform([[0, 0, 0, 0, 0, 18.5, 0, 0]])[0][5]).to(device))
BMINormal  = ltn.Predicate(model=TrainableThreshold(5, scaler.transform([[0, 0, 0, 0, 0, 24.9, 0, 0]])[0][5]).to(device))
BMIOver    = ltn.Predicate(model=TrainableThreshold(5, scaler.transform([[0, 0, 0, 0, 0, 25.0, 0, 0]])[0][5]).to(device))
BMIObese   = ltn.Predicate(model=TrainableThreshold(5, scaler.transform([[0, 0, 0, 0, 0, 30.0, 0, 0]])[0][5]).to(device))

# Age (years)
AgeYoung = ltn.Predicate(model=TrainableThreshold(7, scaler.transform([[0, 0, 0, 0, 0, 0, 0, 35]])[0][7]).to(device))
AgeRisk  = ltn.Predicate(model=TrainableThreshold(7, scaler.transform([[0, 0, 0, 0, 0, 0, 0, 45]])[0][7]).to(device))

# Diabetes Pedigree Function (DPF, no official cutoff, heuristic from Pima dataset) 
DPFLow   = ltn.Predicate(model=TrainableThreshold(6, scaler.transform([[0, 0, 0, 0, 0, 0, 0.2, 0]])[0][6]).to(device))
DPFHigh  = ltn.Predicate(model=TrainableThreshold(6, scaler.transform([[0, 0, 0, 0, 0, 0, 0.5, 0]])[0][6]).to(device))

