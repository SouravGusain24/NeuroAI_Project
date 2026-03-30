import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle

# =========================
# LOAD DATA
# =========================
emg = pd.read_csv("data/emg_all_features_labeled.csv")
diabetes = pd.read_csv("data/diabetes_prediction_dataset.csv")

# =========================
# CREATE CLINICAL FEATURES
# =========================
diabetes["fasting"] = diabetes["blood_glucose_level"]
diabetes["pp"] = diabetes["blood_glucose_level"] + 40
diabetes["ncv"] = np.random.uniform(35, 60, len(diabetes))

diabetes = diabetes[["age", "HbA1c_level", "fasting", "pp", "ncv"]]

# =========================
# EMG FEATURES
# =========================
X_emg = emg.iloc[:, :-1]

# =========================
# LABEL CONVERSION
# =========================
def convert_label(x):
    if x == 6:
        return 0   # No Neuropathy
    elif x in [1, 2]:
        return 1   # Mild
    elif x in [3, 4]:
        return 2   # Moderate
    else:
        return 3   # Severe

y = emg.iloc[:, -1].apply(convert_label)

# =========================
# MATCH DATA SIZE
# =========================
diabetes = diabetes.sample(n=len(emg), replace=True)

# =========================
# COMBINE FEATURES
# =========================
X = pd.concat([
    diabetes.reset_index(drop=True),
    X_emg.reset_index(drop=True)
], axis=1)

# =========================
# TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# PIPELINE (SCALING + MODEL)
# =========================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ))
])

# =========================
# TRAIN MODEL
# =========================
pipeline.fit(X_train, y_train)

# =========================
# EVALUATE MODEL
# =========================
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(acc * 100, 2), "%")

# =========================
# SAVE MODEL
# =========================
pickle.dump(pipeline, open("model/model.pkl", "wb"))

print("Model trained & saved ✅")