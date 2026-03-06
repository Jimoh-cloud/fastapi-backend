# %% [markdown]
# # ML Pipeline for Hypertension Prediction (Nigeria Context)
#
# Refined version – corrected SHAP visualization and added safety checks.

# %%
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, \
    classification_report
import joblib
import shap
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# Set random seed
np.random.seed(42)


# %% [markdown]
# ## Step 1: Generate Synthetic Data (same as before)

# %%
def generate_hypertension_data(n=2000):
    """Generate realistic health dataset for Nigerian adults."""
    data = []
    for i in range(n):
        age = int(np.random.normal(40, 12))
        age = np.clip(age, 18, 70)

        gender = np.random.choice(['Male', 'Female'])
        ethnicity = np.random.choice(['Yoruba', 'Hausa', 'Igbo'])
        location = np.random.choice(['Lagos', 'Kano', 'Ibadan', 'Abuja', 'Port Harcourt', 'Benin City'])

        bmi = 20 + 0.15 * age + (1.5 if gender == 'Female' else 0) + np.random.normal(0, 3)
        bmi = np.clip(bmi, 18, 45)

        waist = 65 + 1.6 * bmi + (8 if gender == 'Male' else 2) + np.random.normal(0, 8)
        waist = np.clip(waist, 62, 145)

        glucose = 82 + 0.4 * age + 0.7 * bmi + np.random.normal(0, 15)
        glucose = np.clip(glucose, 68, 210)

        salt = int(2 + bmi / 12 + np.random.normal(0, 1))
        salt = np.clip(salt, 1, 5)

        fastfood = int(1.5 + np.random.exponential(2))
        fastfood = np.clip(fastfood, 0, 7)

        physical = np.random.choice([0, 1, 2, 3, 4], p=[0.2, 0.3, 0.25, 0.15, 0.1])
        alcohol = np.random.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1])
        smoking = np.random.choice([0, 1, 2], p=[0.75, 0.1, 0.15])
        energy = np.random.choice([0, 1, 2, 3], p=[0.7, 0.15, 0.1, 0.05])

        sleep = float(np.clip(np.random.normal(7, 1.5), 4, 10))
        stress = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.2, 0.3, 0.25, 0.15])

        parent_htn = np.random.choice([0, 1], p=[0.67, 0.33])
        sibling_htn = np.random.choice([0, 1], p=[0.78, 0.22])

        sbp_base = 100 + 0.5 * age + (bmi - 23) * 1.2 + (salt - 2) * 3 + (fastfood > 3) * 4 + (physical < 2) * 3 + (
                    alcohol > 2) * 4
        dbp_base = 65 + 0.2 * age + (bmi - 23) * 0.7 + (salt - 2) * 1.5 + (fastfood > 3) * 2 + (physical < 2) * 1.5 + (
                    alcohol > 2) * 2
        if parent_htn:
            sbp_base += 5
            dbp_base += 3
        if sibling_htn:
            sbp_base += 3
            dbp_base += 2
        if glucose > 126:
            sbp_base += 6
            dbp_base += 4

        sbp = int(np.clip(sbp_base + np.random.normal(0, 8), 85, 195))
        dbp = int(np.clip(dbp_base + np.random.normal(0, 6), 55, 115))
        hr = int(np.clip(55 + 0.3 * bmi + np.random.normal(0, 8), 50, 100))

        hypertension = 1 if (sbp >= 140 or dbp >= 90) else 0

        row = {
            'age': age,
            'gender': gender,
            'ethnicity': ethnicity,
            'location': location,
            'sbp': sbp,
            'dbp': dbp,
            'heart_rate': hr,
            'bmi': round(bmi, 1),
            'waist_cm': int(waist),
            'glucose': int(glucose),
            'salt_intake': salt,
            'fastfood_freq': fastfood,
            'physical_activity': physical,
            'alcohol_use': alcohol,
            'smoking_status': smoking,
            'energy_drinks': energy,
            'sleep_hours': round(sleep, 1),
            'stress_level': stress,
            'parent_htn': parent_htn,
            'sibling_htn': sibling_htn,
            'hypertension': hypertension
        }
        data.append(row)

    df = pd.DataFrame(data)
    return df


df = generate_hypertension_data(2000)
print(f"Generated {len(df)} records. Target distribution:\n{df['hypertension'].value_counts(normalize=True)}")

# %% [markdown]
# ## Step 2-3: Define problem and preprocess

# %%
X = df.drop('hypertension', axis=1)
y = df['hypertension']

categorical_cols = ['gender', 'ethnicity', 'location']
numeric_cols = [col for col in X.columns if col not in categorical_cols]

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
])

# %% [markdown]
# ## Step 4: Train/test split

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# %% [markdown]
# ## Step 5: Train Random Forest

# %%
rf_clf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=5, random_state=42,
                                class_weight='balanced')
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', rf_clf)
])
pipeline.fit(X_train, y_train)

# %% [markdown]
# ## Step 6: Evaluate

# %%
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("Accuracy: {:.3f}".format(accuracy_score(y_test, y_pred)))
print("Precision: {:.3f}".format(precision_score(y_test, y_pred)))
print("Recall: {:.3f}".format(recall_score(y_test, y_pred)))
print("F1-score: {:.3f}".format(f1_score(y_test, y_pred)))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nROC-AUC: {:.3f}".format(roc_auc_score(y_test, y_proba)))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# %% [markdown]
# ## Step 7: Predict new patient

# %%
new_patient = pd.DataFrame([{
    'age': 32,
    'gender': 'Male',
    'ethnicity': 'Igbo',
    'location': 'Lagos',
    'sbp': 128,
    'dbp': 82,
    'heart_rate': 72,
    'bmi': 26.5,
    'waist_cm': 88,
    'glucose': 95,
    'salt_intake': 3,
    'fastfood_freq': 2,
    'physical_activity': 3,
    'alcohol_use': 1,
    'smoking_status': 0,
    'energy_drinks': 0,
    'sleep_hours': 7.5,
    'stress_level': 3,
    'parent_htn': 1,
    'sibling_htn': 0
}])
pred_class = pipeline.predict(new_patient)[0]
pred_prob = pipeline.predict_proba(new_patient)[0, 1]
print(f"Predicted hypertension class: {pred_class} (probability: {pred_prob:.3f})")

# %% [markdown]
# ## Step 8: Save model

# %%
joblib.dump(pipeline, 'hypertension_rf_model.pkl')
print("Model saved as 'hypertension_rf_model.pkl'")

# %% [markdown]
# ## Step 9: Explainability
#
# ### 9.1 Feature importance

# %%
cat_feature_names = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(
    categorical_cols)
all_feature_names = numeric_cols + list(cat_feature_names)

importances = pipeline.named_steps['classifier'].feature_importances_
feature_importance_df = pd.DataFrame({'feature': all_feature_names, 'importance': importances}).sort_values(
    'importance', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df.head(15)['feature'], feature_importance_df.head(15)['importance'])
plt.xlabel('Importance')
plt.title('Top 15 Feature Importances (Random Forest)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 9.2 SHAP explanation for a single patient (waterfall plot)

# %%
# Transform training data for SHAP explainer
X_train_transformed = pipeline.named_steps['preprocessor'].transform(X_train)
explainer = shap.TreeExplainer(pipeline.named_steps['classifier'])
shap_values = explainer.shap_values(X_train_transformed)  # list of two arrays (for class 0 and 1)

# Check expected shape
print(f"SHAP values shape for class 1: {shap_values[1].shape}")
print(f"Expected value for class 1: {explainer.expected_value[1]}")

# Take first test patient
X_test_transformed = pipeline.named_steps['preprocessor'].transform(X_test)
instance_idx = 0
shap_val_instance = shap_values[1][instance_idx, :]  # SHAP values for class 1
base_val = explainer.expected_value[1]
data_instance = X_test_transformed[instance_idx, :]

# Create Explanation object and waterfall plot
exp = shap.Explanation(values=shap_val_instance,
                       base_values=base_val,
                       data=data_instance,
                       feature_names=all_feature_names)

plt.figure()
shap.waterfall_plot(exp, max_display=15, show=False)
plt.title(f"SHAP waterfall for patient #{instance_idx} (positive class)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 9.3 SHAP summary plot (global)

# %%
# For summary plot, we need SHAP values for many instances (use test set)
shap_values_test = explainer.shap_values(X_test_transformed)
shap.summary_plot(shap_values_test[1], X_test_transformed, feature_names=all_feature_names, max_display=15, show=False)
plt.title("SHAP summary for positive class")
plt.tight_layout()
plt.show()
