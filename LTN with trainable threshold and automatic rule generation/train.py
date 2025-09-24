import torch
from metrics import compute_sat_level, compute_accuracy, SatAgg, Forall, Not, And, Implies, Or
from predicate import (Diabetic, GlucoseDiabetic, GlucoseNormal, GlucosePre, BMINormal, BMIUnder, 
                      BMIOver, BMIObese, AgeYoung, AgeRisk, DPFHigh, DPFLow)
import ltn
import os
import joblib
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import itertools

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class AxiomGenerator:
    def __init__(self, predicates_map):
        """
        predicates_map: dictionary mapping feature names to predicate functions
        """
        self.predicates_map = predicates_map
        self.decision_tree = None
        
    def extract_data_for_tree(self, data_loader):
        """Extract data and labels for decision tree training"""
        all_data = []
        all_labels = []
        
        for data, labels in data_loader:
            all_data.append(data.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            
        return np.vstack(all_data), np.hstack(all_labels)
    
    def create_predicate_features(self, data):
        """
        Convert raw data into predicate truth values
        Returns a matrix where each column represents a predicate's truth value
        """
        predicate_features = []
        feature_names = []
        
        data_tensor = torch.tensor(data, dtype=torch.float32).to(device)
        data_var = ltn.Variable("data", data_tensor)
        
        for pred_name, pred_func in self.predicates_map.items():
            with torch.no_grad():
                pred_values = pred_func(data_var).value.cpu().numpy().flatten()
                predicate_features.append(pred_values)
                feature_names.append(pred_name)
        
        return np.column_stack(predicate_features), feature_names
    
    def train_decision_tree(self, data_loader, max_depth=5, min_samples_split=10, min_samples_leaf=5):
        """Train a decision tree on predicate features"""
        # Extract raw data and labels
        raw_data, labels = self.extract_data_for_tree(data_loader)
        
        # Convert to predicate features
        predicate_features, feature_names = self.create_predicate_features(raw_data)
        
        # Train decision tree
        self.decision_tree = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        )
        
        self.decision_tree.fit(predicate_features, labels)
        self.feature_names = feature_names
        
        return self.decision_tree
    
    def extract_rules_from_tree(self):
        """Extract logical rules from the trained decision tree"""
        if self.decision_tree is None:
            raise ValueError("Decision tree not trained yet!")
            
        tree = self.decision_tree.tree_
        feature_names = self.feature_names
        
        def recurse(node_id, conditions):
            # Base case: leaf node
            if tree.children_left[node_id] == tree.children_right[node_id]:
                # Get class prediction and confidence
                class_counts = tree.value[node_id][0]
                predicted_class = np.argmax(class_counts)
                confidence = class_counts[predicted_class] / np.sum(class_counts)
                
                # Only create rules with reasonable confidence
                if confidence > 0.6:
                    return [(conditions.copy(), predicted_class, confidence)]
                else:
                    return []
            
            rules = []
            feature_idx = tree.feature[node_id]
            threshold = tree.threshold[node_id]
            feature_name = feature_names[feature_idx]
            
            # Left branch (feature <= threshold, i.e., NOT predicate)
            left_conditions = conditions + [('NOT', feature_name)]
            rules.extend(recurse(tree.children_left[node_id], left_conditions))
            
            # Right branch (feature > threshold, i.e., predicate is true)
            right_conditions = conditions + [('', feature_name)]
            rules.extend(recurse(tree.children_right[node_id], right_conditions))
            
            return rules
        
        return recurse(0, [])
    
    def generate_axioms(self, x_var):
        """Generate LTN axioms from decision tree rules"""
        rules = self.extract_rules_from_tree()
        axioms = []
        
        print(f"\nGenerated {len(rules)} rules from decision tree:")
        
        for i, (conditions, prediction, confidence) in enumerate(rules):
            if len(conditions) == 0:
                continue
                
            print(f"Rule {i+1}: {conditions} -> {'Diabetic' if prediction == 1 else 'Not Diabetic'} (conf: {confidence:.3f})")
            
            # Build the antecedent (left side of implication)
            antecedent_parts = []
            for negation, pred_name in conditions:
                pred_func = self.predicates_map[pred_name]
                if negation == 'NOT':
                    antecedent_parts.append(Not(pred_func(x_var)))
                else:
                    antecedent_parts.append(pred_func(x_var))
            
            # Combine antecedent parts with AND
            if len(antecedent_parts) == 1:
                antecedent = antecedent_parts[0]
            else:
                antecedent = antecedent_parts[0]
                for part in antecedent_parts[1:]:
                    antecedent = And(antecedent, part)
            
            # Build the consequent (right side of implication)
            if prediction == 1:
                consequent = Diabetic(x_var)
            else:
                consequent = Not(Diabetic(x_var))
            
            # Create the implication axiom
            axiom = Implies(antecedent, consequent)
            axioms.append(axiom)
        
        return axioms

def create_baseline_axioms(x_var):
    """Create some baseline medical axioms as fallback"""
    return [
        # Strong diagnostic rules
        Implies(GlucoseDiabetic(x_var), Diabetic(x_var)),
        Implies(GlucoseNormal(x_var), Not(Diabetic(x_var))),
        
        # Basic risk factors
        Implies(BMIObese(x_var), Diabetic(x_var)),
        Implies(AgeRisk(x_var), Diabetic(x_var)),
        
        # Protective factors
        Implies(And(BMINormal(x_var), AgeYoung(x_var)), Not(Diabetic(x_var)))
    ]

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets.float(), reduction='none')
        probs = torch.sigmoid(inputs)
        pt = torch.where(targets == 1, probs, 1 - probs)
        loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def train_model(train_loader, test_loader, scaler, epochs=500, lr=0.001, axiom_weight=0.3, alpha=0.50, 
                use_auto_axioms=True, tree_depth=4):
    
    # Define predicate map for axiom generation
    predicates_map = {
        'GlucoseNormal': GlucoseNormal,
        'GlucosePre': GlucosePre,
        'GlucoseDiabetic': GlucoseDiabetic,
        'BMIUnder': BMIUnder,
        'BMINormal': BMINormal,
        'BMIOver': BMIOver,
        'BMIObese': BMIObese,
        'AgeYoung': AgeYoung,
        'AgeRisk': AgeRisk,
        'DPFLow': DPFLow,
        'DPFHigh': DPFHigh
    }
    
    # Initialize axiom generator
    axiom_generator = None
    if use_auto_axioms:
        print("Training decision tree for automatic axiom generation...")
        axiom_generator = AxiomGenerator(predicates_map)
        axiom_generator.train_decision_tree(train_loader, max_depth=tree_depth)
    
    # Collect all parameters for optimization
    all_params = list(Diabetic.parameters())
    for pred_func in predicates_map.values():
        all_params += list(pred_func.parameters())

    optimizer = torch.optim.AdamW(all_params, lr=lr)
    criterion = torch.nn.BCELoss()

    print(f"\nStarting training with {'automatic' if use_auto_axioms else 'baseline'} axioms...")
    
    for epoch in range(epochs):
        total_loss = 0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()

            # Forward pass for BCE loss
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

            # Generate axioms based on current predicates (re-generate periodically)
            x_all_var = ltn.Variable("x_all", data)
            
            if use_auto_axioms and axiom_generator is not None:
                # Re-train decision tree every 50 epochs to adapt to changing predicates
                if epoch % 50 == 0 and epoch > 0:
                    axiom_generator.train_decision_tree(train_loader, max_depth=tree_depth)
                
                try:
                    medical_axioms = axiom_generator.generate_axioms(x_all_var)
                    if len(medical_axioms) == 0:
                        medical_axioms = create_baseline_axioms(x_all_var)
                        print("Warning: No axioms generated, using baseline axioms")
                except Exception as e:
                    print(f"Error generating axioms: {e}, using baseline axioms")
                    medical_axioms = create_baseline_axioms(x_all_var)
            else:
                medical_axioms = create_baseline_axioms(x_all_var)

            # Compute axiom satisfaction
            if len(medical_axioms) > 0:
                axiom_sats = []
                for axiom in medical_axioms:
                    try:
                        axiom_sat = Forall(x_all_var, axiom)
                        axiom_sats.append(axiom_sat)
                    except Exception:
                        continue
                
                if axiom_sats:
                    axiom_sat = SatAgg(*axiom_sats)
                else:
                    axiom_sat = torch.tensor(1.0, device=device)
            else:
                axiom_sat = torch.tensor(1.0, device=device)

            # Total fuzzy satisfaction loss
            total_sat = SatAgg(supervision_sat, axiom_weight * axiom_sat)
            fuzzy_loss = 1 - total_sat

            # Combine BCE and fuzzy losses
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

    # Save the trained model
    model_path_diabetic = "diabetic_model.pth"
    torch.save(Diabetic.model.state_dict(), model_path_diabetic)
    print(f"\nModel saved to {os.path.abspath(model_path_diabetic)}")
    joblib.dump(scaler, "scaler.pkl")
    print("Scaler saved to scaler.pkl")
    
    # Print learned thresholds
    print_learned_thresholds(scaler)
    
    # Save final axioms if using auto generation
    if use_auto_axioms and axiom_generator is not None:
        try:
            x_dummy = ltn.Variable("x_dummy", torch.zeros((1, 8)).to(device))
            final_axioms = axiom_generator.generate_axioms(x_dummy)
            print(f"\nFinal model uses {len(final_axioms)} automatically generated axioms")
        except Exception as e:
            print(f"Could not generate final axioms summary: {e}")

def print_learned_thresholds(scaler):
    """Print learned predicate thresholds in original scale"""
    
    def to_original_scale(scaled_val, feature_idx, scaler):
        arr = np.zeros((1, scaler.mean_.shape[0]))
        arr[0, feature_idx] = scaled_val
        orig = scaler.inverse_transform(arr)
        return orig[0, feature_idx]

    print("\nLearned thresholds after training (original scale):")
    
    print("GlucoseNormal:", to_original_scale(GlucoseNormal.model.threshold.item(), 
                                             GlucoseNormal.model.feature_idx, scaler))
    print("GlucosePre:", to_original_scale(GlucosePre.model.threshold.item(), 
                                          GlucosePre.model.feature_idx, scaler))
    print("GlucoseDiabetic:", to_original_scale(GlucoseDiabetic.model.threshold.item(), 
                                               GlucoseDiabetic.model.feature_idx, scaler))
    
    print("BMIUnder:", to_original_scale(BMIUnder.model.threshold.item(), 
                                        BMIUnder.model.feature_idx, scaler))
    print("BMINormal:", to_original_scale(BMINormal.model.threshold.item(), 
                                         BMINormal.model.feature_idx, scaler))
    print("BMIOver:", to_original_scale(BMIOver.model.threshold.item(), 
                                       BMIOver.model.feature_idx, scaler))
    print("BMIObese:", to_original_scale(BMIObese.model.threshold.item(), 
                                        BMIObese.model.feature_idx, scaler))
    
    print("AgeYoung:", to_original_scale(AgeYoung.model.threshold.item(), 
                                        AgeYoung.model.feature_idx, scaler))
    print("AgeRisk:", to_original_scale(AgeRisk.model.threshold.item(), 
                                       AgeRisk.model.feature_idx, scaler))
    
    print("DPFLow:", to_original_scale(DPFLow.model.threshold.item(), 
                                      DPFLow.model.feature_idx, scaler))
    print("DPFHigh:", to_original_scale(DPFHigh.model.threshold.item(), 
                                       DPFHigh.model.feature_idx, scaler))