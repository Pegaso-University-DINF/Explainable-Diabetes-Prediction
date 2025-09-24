import streamlit as st
import torch
import ltn
from metrics import compute_sat_level, compute_accuracy, SatAgg, Forall
from predicate import (Diabetic, GlucoseHigh, GlucoseLow, BMIHigh, BMINormal,
                       AgeHigh, AgeLow, DPFHigh, DPFLow)
from train import create_medical_axioms
import joblib

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_models():
    Diabetic.model.load_state_dict(torch.load("diabetic_model.pth", map_location=device))
    Diabetic.model.eval()

load_models()
scaler = joblib.load("scaler.pkl")

#  Sidebar input 
def user_input_features():
    st.sidebar.header("🧾 Patient Input Features")
    pregnancies = st.sidebar.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.sidebar.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0)
    blood_pressure = st.sidebar.number_input("Blood Pressure", min_value=0.0, max_value=150.0, value=70.0)
    skin_thickness = st.sidebar.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
    insulin = st.sidebar.number_input("Insulin", min_value=0.0, max_value=900.0, value=79.0)
    bmi = st.sidebar.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    dpf = st.sidebar.number_input("Diabetes Pedigree Function (DPF)", min_value=0.0, max_value=3.0, value=0.5)
    age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=45)
    return [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]

#  Inference and explanation 
def infer_and_reason(input_tensor):
    x_var = ltn.Variable("x", input_tensor)
    diabetic_pred = Diabetic(x_var).value.item()
    glucose_high_pred = GlucoseHigh(x_var).value.item()
    glucose_low_pred = GlucoseLow(x_var).value.item()
    bmi_high_pred = BMIHigh(x_var).value.item()
    bmi_normal_pred = BMINormal(x_var).value.item()
    age_high_pred = AgeHigh(x_var).value.item()
    age_low_pred = AgeLow(x_var).value.item()
    dpf_high_pred = DPFHigh(x_var).value.item()
    dpf_low_pred = DPFLow(x_var).value.item()

    axioms = create_medical_axioms(x_var)
    axiom_sats = [Forall(x_var, ax) for ax in axioms]
    combined_axiom_sat = SatAgg(*axiom_sats).item()

    explanation = []
    if diabetic_pred > 0.5:
        explanation.append(f"Model predicts the patient is likely diabetic (confidence: {diabetic_pred:.2f}).")
    else:
        explanation.append(f"Model predicts the patient is likely non-diabetic (confidence: {diabetic_pred:.2f}).")

    # Glucose
    if glucose_high_pred > 0.5:
        explanation.append(f"Glucose level is high (confidence: {glucose_high_pred:.2f}), increasing diabetes risk.")
    elif glucose_low_pred > 0.5:
        explanation.append(f"Glucose level is low (confidence: {glucose_low_pred:.2f}), decreasing diabetes risk.")
    else:
        explanation.append("Glucose level is normal.")

    # BMI
    if bmi_high_pred > 0.5:
        explanation.append(f"BMI is high (confidence: {bmi_high_pred:.2f}), increasing diabetes risk.")
    elif bmi_normal_pred > 0.5:
        explanation.append(f"BMI is normal (confidence: {bmi_normal_pred:.2f}), neutral for diabetes risk.")
    else:
        explanation.append("BMI is low.")

    # Age
    if age_high_pred > 0.5:
        explanation.append(f"Age is high (confidence: {age_high_pred:.2f}), increasing diabetes risk.")
    elif age_low_pred > 0.5:
        explanation.append(f"Age is low (confidence: {age_low_pred:.2f}), decreasing diabetes risk.")
    else:
        explanation.append("Age is average.")

    # DPF
    if dpf_high_pred > 0.5:
        explanation.append(f"Diabetes Pedigree Function is high (confidence: {dpf_high_pred:.2f}), a risk factor.")
    elif dpf_low_pred > 0.5:
        explanation.append(f"Diabetes Pedigree Function is low (confidence: {dpf_low_pred:.2f}), reducing diabetes risk.")
    else:
        explanation.append("Diabetes Pedigree Function is average.")

    explanation.append(f"Overall medical axiom satisfaction: {combined_axiom_sat:.3f} (higher means input aligns with medical knowledge)")

    return diabetic_pred >= 0.5, explanation

#  Main App 
def main():
    st.title("🧠 Explainable Diabetes Prediction")

    # Apply custom CSS for larger font and tighter spacing
    st.markdown("""
        <style>
        .big-font {font-size:20px !important;}
        .medium-font {font-size:18px !important;}
        .small-gap {margin-top:-10px; margin-bottom:0px;}
        </style>
        """, unsafe_allow_html=True)

    st.markdown('<p class="big-font">This app uses <b>Logic Tensor Networks (LTN)</b> to combine neural predictions with <b>symbolic medical knowledge</b>. It predicts and explains the reasoning.</p>', unsafe_allow_html=True)
    
    user_data = user_input_features()
    standardized_input = scaler.transform([user_data])
    input_tensor = torch.tensor(standardized_input, dtype=torch.float32).to(device)

    if st.button("🔮 Predict"):
        st.markdown('<div class="small-gap"></div>', unsafe_allow_html=True)  # Reduce gap before results
        is_diabetic, explanation = infer_and_reason(input_tensor)

        # Styled result message
        if is_diabetic:
            st.error("⚠️ The patient is likely Diabetic.")
        else:
            st.success("✅ The patient is likely NOT Diabetic.")

        st.markdown("### Explanation")
        for line in explanation:
            st.markdown(f'<p class="medium-font">- {line}</p>', unsafe_allow_html=True)

        st.markdown("---")  # bottom spacing

if __name__ == "__main__":
    main()
