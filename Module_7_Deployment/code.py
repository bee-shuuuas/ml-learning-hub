"""
Model Deployment — Full Implementation
Flask API, FastAPI, model serialization, Streamlit structure, MLOps concepts.
"""
import numpy as np
import pickle
import json
import os
import time

print("=" * 70)
print("MODULE 7: MODEL DEPLOYMENT — FULL IMPLEMENTATION GUIDE")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: TRAIN AND SAVE A MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION 1: TRAIN AND SERIALIZE A MODEL ===")

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Train model
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])
pipeline.fit(X_train, y_train)
acc = accuracy_score(y_test, pipeline.predict(X_test))
print(f"Model accuracy: {acc:.4f}")

# Save with joblib
joblib.dump(pipeline, 'iris_model.joblib')
print("Saved: iris_model.joblib")

# Save with pickle
with open('iris_model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
print("Saved: iris_model.pkl")

# Load and verify
loaded_model = joblib.load('iris_model.joblib')
sample = np.array([[5.1, 3.5, 1.4, 0.2]])
prediction = loaded_model.predict(sample)
proba = loaded_model.predict_proba(sample)
print(f"\nTest prediction on {sample[0].tolist()}: class={prediction[0]} ({iris.target_names[prediction[0]]})")
print(f"Probabilities: {dict(zip(iris.target_names, proba[0].round(4)))}")

# Save metadata
metadata = {
    'model_name':   'iris_classifier',
    'version':      '1.0.0',
    'accuracy':     float(acc),
    'features':     iris.feature_names,
    'classes':      list(iris.target_names),
    'trained_date': '2026-06-13',
    'framework':    'scikit-learn'
}
with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"\nMetadata saved: {json.dumps(metadata, indent=2)}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: FLASK REST API
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION 2: FLASK REST API ===")
print("(This section shows the Flask code structure — save as app_flask.py)")

flask_code = '''"""
Flask REST API for ML Model Serving
Run: pip install flask  then  python app_flask.py
"""
from flask import Flask, request, jsonify
import joblib
import numpy as np
import time

app = Flask(__name__)
model = joblib.load("iris_model.joblib")
TARGET_NAMES = ["setosa", "versicolor", "virginica"]

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "service": "Iris Classifier API",
        "version": "1.0",
        "endpoints": ["/predict", "/health", "/batch_predict"]
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": True})

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: {"features": [5.1, 3.5, 1.4, 0.2]}
    Returns: {"prediction": "setosa", "confidence": 0.98, ...}
    """
    data = request.get_json()
    if "features" not in data:
        return jsonify({"error": "Missing 'features' key"}), 400

    features = np.array(data["features"]).reshape(1, -1)

    if features.shape[1] != 4:
        return jsonify({"error": f"Expected 4 features, got {features.shape[1]}"}), 400

    t0 = time.time()
    pred_class = model.predict(features)[0]
    pred_proba = model.predict_proba(features)[0]
    latency_ms = (time.time() - t0) * 1000

    return jsonify({
        "prediction":   TARGET_NAMES[pred_class],
        "class_id":     int(pred_class),
        "probabilities": dict(zip(TARGET_NAMES, pred_proba.tolist())),
        "confidence":    float(pred_proba.max()),
        "latency_ms":   round(latency_ms, 3)
    })

@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    """
    POST /batch_predict
    Body: {"instances": [[5.1, 3.5, 1.4, 0.2], [6.0, 2.9, 4.5, 1.5]]}
    """
    data = request.get_json()
    instances = np.array(data["instances"])
    preds = model.predict(instances)
    probas = model.predict_proba(instances)

    results = []
    for i, (pred, proba) in enumerate(zip(preds, probas)):
        results.append({
            "instance_id": i,
            "prediction":  TARGET_NAMES[pred],
            "confidence":  float(proba.max())
        })

    return jsonify({"predictions": results, "count": len(results)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
'''

with open('app_flask.py', 'w') as f:
    f.write(flask_code)
print("Written: app_flask.py")
print("\nFlask endpoints:")
print("  GET  /           — API info")
print("  GET  /health     — health check")
print("  POST /predict    — single prediction")
print("  POST /batch_predict — batch predictions")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: FASTAPI
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION 3: FASTAPI ===")
print("(Save as app_fastapi.py — Run: uvicorn app_fastapi:app --reload)")

fastapi_code = '''"""
FastAPI REST API for ML Model Serving
Run: pip install fastapi uvicorn  then  uvicorn app_fastapi:app --reload
Docs: http://localhost:8000/docs (auto-generated Swagger UI)
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, validator
from typing import List, Dict
import joblib
import numpy as np
import time

app = FastAPI(
    title="Iris Classifier API",
    description="ML model serving with FastAPI",
    version="1.0.0"
)

model = joblib.load("iris_model.joblib")
TARGET_NAMES = ["setosa", "versicolor", "virginica"]

# ── Pydantic schemas (request/response validation) ────────────────────────────
class PredictRequest(BaseModel):
    features: List[float]

    @validator("features")
    def validate_features(cls, v):
        if len(v) != 4:
            raise ValueError(f"Expected 4 features, got {len(v)}")
        return v

class PredictResponse(BaseModel):
    prediction:    str
    class_id:      int
    confidence:    float
    probabilities: Dict[str, float]
    latency_ms:    float

class BatchRequest(BaseModel):
    instances: List[List[float]]

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"service": "Iris Classifier API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    features = np.array(request.features).reshape(1, -1)
    t0 = time.time()
    pred_class = model.predict(features)[0]
    pred_proba = model.predict_proba(features)[0]
    latency_ms = (time.time() - t0) * 1000

    return PredictResponse(
        prediction    = TARGET_NAMES[pred_class],
        class_id      = int(pred_class),
        confidence    = float(pred_proba.max()),
        probabilities = dict(zip(TARGET_NAMES, pred_proba.tolist())),
        latency_ms    = round(latency_ms, 3)
    )

@app.post("/batch_predict")
def batch_predict(request: BatchRequest):
    instances = np.array(request.instances)
    preds = model.predict(instances)
    probas = model.predict_proba(instances)
    return {
        "predictions": [
            {"index": i, "prediction": TARGET_NAMES[p], "confidence": float(pr.max())}
            for i, (p, pr) in enumerate(zip(preds, probas))
        ],
        "count": len(preds)
    }
'''

with open('app_fastapi.py', 'w') as f:
    f.write(fastapi_code)
print("Written: app_fastapi.py")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: STREAMLIT APP
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION 4: STREAMLIT APP ===")
print("(Save as streamlit_app.py — Run: streamlit run streamlit_app.py)")

streamlit_code = '''"""
Streamlit ML Dashboard
Run: pip install streamlit  then  streamlit run streamlit_app.py
"""
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Load model once ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("iris_model.joblib")

model = load_model()
TARGET_NAMES = ["setosa", "versicolor", "virginica"]
FEATURE_NAMES = ["sepal length (cm)", "sepal width (cm)",
                 "petal length (cm)", "petal width (cm)"]

# ── Page layout ────────────────────────────────────────────────────────────────
st.title("🌸 Iris Flower Classifier")
st.markdown("Adjust the sliders to classify an iris flower.")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1, 0.1)
    sepal_width  = st.slider("Sepal Width (cm)",  2.0, 4.5, 3.5, 0.1)
with col2:
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4, 0.1)
    petal_width  = st.slider("Petal Width (cm)",  0.1, 2.5, 0.2, 0.1)

features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

if st.button("Predict"):
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]

    st.success(f"Predicted: **{TARGET_NAMES[pred]}** (confidence: {proba.max():.1%})")

    # Bar chart of probabilities
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(TARGET_NAMES, proba, color=["#4e79a7", "#f28e2b", "#59a14f"])
    ax.set_xlabel("Probability")
    ax.set_title("Class Probabilities")
    st.pyplot(fig)

# Feature importance
st.subheader("Feature Importance")
importances = model.named_steps["clf"].feature_importances_
fig2, ax2 = plt.subplots(figsize=(6, 3))
ax2.barh(FEATURE_NAMES, importances, color="steelblue")
ax2.set_xlabel("Importance")
st.pyplot(fig2)
'''

with open('streamlit_app.py', 'w') as f:
    f.write(streamlit_code)
print("Written: streamlit_app.py")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: SIMULATE API REQUESTS (no server needed)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION 5: API SIMULATION (without running server) ===")
print("\nSimulating request-response cycle locally:")

test_cases = [
    [5.1, 3.5, 1.4, 0.2],   # setosa
    [6.0, 2.9, 4.5, 1.5],   # versicolor
    [6.7, 3.1, 5.6, 2.4],   # virginica
    [5.5, 2.4, 3.7, 1.0],   # versicolor
    [7.7, 3.8, 6.7, 2.2],   # virginica
]

print(f"\n  {'Request':<30} {'Prediction':<14} {'Confidence':<12} {'Latency(ms)':<12}")
print(f"  {'-'*68}")
for features in test_cases:
    arr = np.array([features])
    t0 = time.time()
    pred = loaded_model.predict(arr)[0]
    proba = loaded_model.predict_proba(arr)[0]
    latency = (time.time() - t0) * 1000
    print(f"  {str(features):<30} {iris.target_names[pred]:<14} {proba.max():<12.4f} {latency:<12.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: DOCKER FILE STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION 6: DOCKER DEPLOYMENT ===")

dockerfile = """# Dockerfile for ML model serving
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app_flask.py .
COPY iris_model.joblib .
COPY model_metadata.json .

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s CMD curl -f http://localhost:5000/health || exit 1

CMD ["python", "app_flask.py"]
"""

requirements = """flask==3.0.0
fastapi==0.104.1
uvicorn==0.24.0
scikit-learn==1.3.2
numpy==1.26.2
pandas==2.1.3
joblib==1.3.2
"""

with open('Dockerfile', 'w') as f:
    f.write(dockerfile)
with open('requirements.txt', 'w') as f:
    f.write(requirements)

print("Written: Dockerfile")
print("Written: requirements.txt")
print("\nDocker commands:")
print("  docker build -t iris-api .")
print("  docker run -p 5000:5000 iris-api")
print("  docker ps")
print("  docker logs <container_id>")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: MLOPS CONCEPTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION 7: MLOPS — MONITORING & VERSIONING ===")
print("""
MLOps Pipeline:
  1. Data Ingestion    → versioned datasets (DVC, Delta Lake)
  2. Training          → tracked experiments (MLflow, W&B)
  3. Evaluation        → gated metrics (precision, recall, AUC)
  4. Model Registry    → versioned models (MLflow Registry)
  5. Deployment        → blue/green, canary, shadow
  6. Monitoring        → data drift, model drift, latency
  7. Retraining        → automated or triggered by alerts
""")

# Simulate model performance monitoring
print("Simulating model drift detection:")
np.random.seed(42)

# Baseline (training) distribution
baseline_mean = np.array([5.84, 3.06, 3.76, 1.20])
baseline_std  = np.array([0.83, 0.44, 1.77, 0.76])

print(f"\n{'Feature':<25} {'Baseline μ':<14} {'Live μ':<14} {'Drift?':<8}")
print(f"{'-'*61}")

for drift_scenario in ['No drift', 'Mild drift', 'Severe drift']:
    if drift_scenario == 'No drift':
        shift = np.array([0.0, 0.0, 0.0, 0.0])
    elif drift_scenario == 'Mild drift':
        shift = np.array([0.2, 0.1, 0.3, 0.05])
    else:
        shift = np.array([1.5, 0.8, 2.0, 0.6])

    live_mean = baseline_mean + shift
    print(f"\n{drift_scenario}:")
    for i, feat in enumerate(['sepal_length', 'sepal_width', 'petal_length', 'petal_width']):
        z = abs(live_mean[i] - baseline_mean[i]) / baseline_std[i]
        drift_flag = "DRIFT!" if z > 0.5 else "OK"
        print(f"  {feat:<23} {baseline_mean[i]:<14.2f} {live_mean[i]:<14.2f} {drift_flag:<8} (z={z:.2f})")

# Latency percentiles
print(f"\nLatency SLA monitoring (simulated):")
latencies = np.concatenate([np.random.normal(5, 1, 900),
                             np.random.normal(50, 10, 90),
                             np.random.normal(200, 30, 10)])
print(f"  p50:  {np.percentile(latencies, 50):.1f} ms")
print(f"  p90:  {np.percentile(latencies, 90):.1f} ms")
print(f"  p95:  {np.percentile(latencies, 95):.1f} ms")
print(f"  p99:  {np.percentile(latencies, 99):.1f} ms")
sla_ms = 100
violations = sum(1 for l in latencies if l > sla_ms)
print(f"  SLA violations (>{sla_ms}ms): {violations}/{len(latencies)} = {violations/len(latencies)*100:.1f}%")

print("\n" + "=" * 70)
print("MODULE 7 DEPLOYMENT IMPLEMENTATION COMPLETE")
print("Files created: iris_model.joblib, iris_model.pkl, model_metadata.json")
print("               app_flask.py, app_fastapi.py, streamlit_app.py")
print("               Dockerfile, requirements.txt")
print("=" * 70)
