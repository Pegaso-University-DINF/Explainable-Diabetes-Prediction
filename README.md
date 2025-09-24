# Explainable-Diabetes-Prediction
A Logic Tensor Network-Based Neurosymbolic Framework for Explainable Diabetes Prediction

## Overview
This repository contains experiments on diabetes classification using NeuroSymbolic AI (NSAI) with Logic Tensor Networks (LTN).  
The framework integrates **deep learning** with **first-order logic (FOL) medical knowledge** to achieve **better performance and explainability** than traditional machine learning models.  

---
## Experiments

We conducted four experiments to evaluate different configurations of LTNs:

1. **LTN with Trainable Thresholds and Predefined Medical Axioms (FOL)**  
   Encodes medical knowledge as FOL rules with thresholds that are optimized during training.  

2. **LTN without Medical Axioms (Supervision Only)**  
   Relies solely on supervised satisfaction loss, without any prior medical knowledge.  

3. **LTN with Automatic Rule Generation (Decision Tree + Learnable Thresholds)**  
   Rules are discovered dynamically from decision trees, while thresholds remain trainable.  

4. **LTN with Fixed Thresholds**  
   Uses predefined static medical thresholds without learning or adaptation.  

---

## Results

The LTN-based framework was compared with standard machine learning algorithms, including:

- Random Forest (RF)  
- Support Vector Machine (SVM)  
- Logistic Regression (LR)  
- Naive Bayes  
- Neural Network  

✅ The LTN framework consistently **outperformed all baselines**, delivering both **higher predictive accuracy** and **better interpretability**.

---
## Streamlit App

We also developed a **Streamlit web application** that allows patients to enter their medical information.  
The app predicts whether the patient is **Diabetic** or **Not Diabetic** and provides an **explanation based on logical rules**.

### Features
- User-friendly input form for patient data.  
- Real-time diabetes prediction.  
- Explanations grounded in medical FOL rules.
  
---
### Screenshots of the UI

<img width="1058" height="581" alt="image" src="https://github.com/user-attachments/assets/499b82c2-eafa-408a-b42d-9a18da41e240" />

<img width="1083" height="544" alt="image" src="https://github.com/user-attachments/assets/419eff8d-d2bd-4568-83cc-f2da3cf18436" />

