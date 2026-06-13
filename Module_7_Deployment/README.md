# Module 7: Deployment of ML Models

Training a model is only half the job. Deployment makes your model available for real-world use — serving predictions to users and systems continuously.

---

## The ML Lifecycle

```
Data → Preprocess → Train → Evaluate → Deploy → Monitor → Retrain
                                           ↑                  ↓
                                           └──── Feedback ────┘
```

---

## Topics to Study

---

### Machine Learning Deployment — Overview

**Common deployment patterns:**

| Pattern | Description | Best For |
|---------|------------|---------|
| Batch Inference | Run predictions on large batches periodically | Daily reports, recommendations |
| Real-time API | Predict on demand via HTTP requests | Web apps, mobile apps |
| Edge Deployment | Run model on device (no internet) | IoT, phones |
| Streaming | Predict on continuous data streams | Fraud detection, monitoring |

---

### Deploy ML Model with Streamlit

Streamlit creates interactive web UIs for ML models with pure Python — no HTML/JS needed.

```bash
pip install streamlit
```

```python
# app.py
import streamlit as st
import pandas as pd
import joblib

# Load your trained model
model = joblib.load('model.pkl')

st.title('ML Prediction App')
st.write('Enter feature values to get a prediction.')

# Input widgets
feature1 = st.slider('Feature 1', min_value=0.0, max_value=10.0, value=5.0)
feature2 = st.number_input('Feature 2', value=3.0)
feature3 = st.selectbox('Category', options=['A', 'B', 'C'])

# Predict on button click
if st.button('Predict'):
    X_input = pd.DataFrame([[feature1, feature2, feature3]],
                            columns=['f1', 'f2', 'category'])
    prediction = model.predict(X_input)
    st.success(f'Prediction: {prediction[0]}')
```

```bash
streamlit run app.py
```

---

### Deploy ML Web App on Heroku

```bash
# Files needed:
# - app.py (your Streamlit or Flask app)
# - requirements.txt (dependencies)
# - Procfile (startup command)
# - runtime.txt (Python version)

# requirements.txt
streamlit==1.30.0
scikit-learn==1.3.0
pandas==2.0.0
joblib==1.3.2

# Procfile
web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0

# runtime.txt
python-3.11.0
```

```bash
# Deploy commands
heroku login
heroku create my-ml-app
git push heroku main
heroku open
```

---

### Create UIs with Gradio

Gradio is even simpler than Streamlit for quick ML demos.

```python
import gradio as gr
import joblib
import numpy as np

model = joblib.load('model.pkl')

def predict(sepal_length, sepal_width, petal_length, petal_width):
    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(X)[0]
    classes = ['setosa', 'versicolor', 'virginica']
    return classes[prediction]

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(4.0, 8.0, label='Sepal Length'),
        gr.Slider(2.0, 4.5, label='Sepal Width'),
        gr.Slider(1.0, 7.0, label='Petal Length'),
        gr.Slider(0.1, 2.5, label='Petal Width'),
    ],
    outputs=gr.Label(label='Predicted Species'),
    title='Iris Classifier'
)

demo.launch()
```

---

### Deploy ML Model with Flask (REST API)

Flask creates a lightweight REST API for your model.

```python
# flask_app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = np.array(data['features']).reshape(1, -1)
    prediction = model.predict(features)
    return jsonify({'prediction': int(prediction[0])})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

```bash
# Test with curl
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

---

### Deploying ML Models as API with FastAPI

FastAPI is modern, fast, and auto-generates API documentation.

```python
# fastapi_app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title='ML Model API')
model = joblib.load('model.pkl')

class PredictionRequest(BaseModel):
    features: list[float]

class PredictionResponse(BaseModel):
    prediction: int
    probability: float

@app.post('/predict', response_model=PredictionResponse)
def predict(request: PredictionRequest):
    X = np.array(request.features).reshape(1, -1)
    pred = model.predict(X)[0]
    prob = model.predict_proba(X).max()
    return PredictionResponse(prediction=int(pred), probability=float(prob))

@app.get('/health')
def health():
    return {'status': 'healthy'}
```

```bash
pip install fastapi uvicorn
uvicorn fastapi_app:app --reload --port 8000
# Auto docs at: http://localhost:8000/docs
```

---

### Saving and Loading Models

```python
import joblib
from sklearn.ensemble import RandomForestClassifier

# Save model
model = RandomForestClassifier()
model.fit(X_train, y_train)
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')  # also save the scaler!

# Load model
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# Always preprocess with the same scaler used during training
X_scaled = scaler.transform(X_new)
prediction = model.predict(X_scaled)
```

---

### MLOps

MLOps = DevOps practices applied to ML. Ensures models are deployed, monitored, and maintained efficiently.

**Key practices:**
- Version control for data AND models (DVC, MLflow)
- Automated retraining pipelines
- Model monitoring (data drift, performance drift)
- Feature stores
- Containerization with Docker

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000
CMD ["uvicorn", "fastapi_app:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

### CI/CD in MLOps

```yaml
# .github/workflows/ml_pipeline.yml
name: ML Pipeline

on: [push]

jobs:
  train-and-evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Train model
        run: python train.py
      - name: Evaluate model
        run: python evaluate.py
      - name: Deploy if tests pass
        run: python deploy.py
```

---

## Deployment Checklist

- [ ] Save your model AND scaler with joblib
- [ ] Build a simple Flask API with /predict and /health endpoints
- [ ] Test the API with curl or Postman
- [ ] Build a Streamlit or Gradio UI around your model
- [ ] Containerize your app with Docker
- [ ] Deploy to Heroku or a cloud service
- [ ] Monitor predictions for data drift
- [ ] Set up automated retraining when model degrades

---

## Notes

> Add your own notes here as you study this topic.
