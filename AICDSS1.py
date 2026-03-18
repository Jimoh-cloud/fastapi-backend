import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Optional, Dict
import httpx
from cryptography.fernet import Fernet
import logging

# FastAPI & Pydantic
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# SQLAlchemy
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON, Boolean, ForeignKey, Date, func
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship

# ML & SHAP
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import shap

# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Configuration from environment variables
# ----------------------------------------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_API_URL = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "https://your-backend.onrender.com")  # Update after deployment
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "CDSS Nigeria")

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./cdss.db")
ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY", Fernet.generate_key().decode())  # Must be set in production
cipher = Fernet(ENCRYPTION_KEY.encode() if isinstance(ENCRYPTION_KEY, str) else ENCRYPTION_KEY)

MODEL_PATH = "rf_model.pkl"

# ----------------------------------------------------------------------
# Database Setup
# ----------------------------------------------------------------------
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Patient(Base):
    __tablename__ = "patients"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=True)
    age = Column(Integer, nullable=False)
    gender = Column(String, nullable=False)
    phone = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    consent_given = Column(Boolean, default=False)
    visits = relationship("Visit", back_populates="patient")

class Visit(Base):
    __tablename__ = "visits"
    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"))
    symptoms = Column(JSON)
    vitals = Column(JSON)
    prediction = Column(String)
    probability = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)
    patient = relationship("Patient", back_populates="visits")
    disease_records = relationship("DiseaseRecord", back_populates="visit")

class DiseaseRecord(Base):
    __tablename__ = "disease_records"
    id = Column(Integer, primary_key=True, index=True)
    visit_id = Column(Integer, ForeignKey("visits.id"))
    disease_name = Column(String)
    probability = Column(Float)
    treatment = Column(String)
    visit = relationship("Visit", back_populates="disease_records")

class SurveillanceData(Base):
    __tablename__ = "surveillance_data"
    id = Column(Integer, primary_key=True, index=True)
    location = Column(String)
    disease = Column(String)
    frequency = Column(Integer)
    date = Column(Date)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ----------------------------------------------------------------------
# Pydantic Schemas
# ----------------------------------------------------------------------
class PredictionRequest(BaseModel):
    symptoms: List[str]
    age: int
    gender: str
    vitals: Dict[str, float]
    medical_history: Optional[List[str]] = []

class PredictionResponse(BaseModel):
    disease: str
    probability: float
    all_probabilities: Dict[str, float]

class ExplainRequest(BaseModel):
    symptoms: List[str]
    predicted_disease: str

class ExplainResponse(BaseModel):
    explanation: str
    treatment: str

class ChatRequest(BaseModel):
    message: str
    context: Optional[dict] = None

class ChatResponse(BaseModel):
    reply: str

class SurveillanceOut(BaseModel):
    location: str
    disease: str
    frequency: int
    date: date

class ShapContribution(BaseModel):
    feature: str
    value: float

class ShapExplanationResponse(BaseModel):
    contributions: List[ShapContribution]

# ----------------------------------------------------------------------
# ML Service with SHAP
# ----------------------------------------------------------------------
symptoms_pool = [
    'fever', 'headache', 'cough', 'fatigue', 'nausea', 'vomiting',
    'diarrhea', 'chest_pain', 'shortness_of_breath', 'abdominal_pain',
    'joint_pain', 'night_sweats', 'weight_loss', 'swelling', 'pale_skin',
    'high_bp', 'frequent_urination', 'blurred_vision', 'confusion'
]
diseases = [
    'Malaria', 'Typhoid', 'Tuberculosis', 'Pre-eclampsia', 'Anaemia',
    'Pneumonia', 'Diarrhea', 'Hypertension', 'Diabetes', 'Sepsis Risk'
]

def train_model():
    """Train a Random Forest model and return model, feature names, and explainer."""
    logger.info("Training model...")
    if os.path.exists("nigeria_health_2000.csv"):
        df = pd.read_csv("nigeria_health_2000.csv")
        logger.info("Loaded real dataset.")
    else:
        np.random.seed(42)
        n_samples = 2000
        data = []
        for _ in range(n_samples):
            age = np.random.randint(1, 90)
            gender = np.random.choice(['male', 'female'])
            temp = np.random.normal(37, 1.5)
            bp_sys = np.random.normal(120, 20)
            bp_dia = np.random.normal(80, 10)
            hr = np.random.normal(75, 15)
            disease = np.random.choice(diseases)

            symptoms = []
            if disease == 'Malaria':
                if np.random.rand() > 0.2: symptoms.append('fever')
                if np.random.rand() > 0.3: symptoms.append('headache')
            elif disease == 'Typhoid':
                if np.random.rand() > 0.1: symptoms.append('fever')
                if np.random.rand() > 0.3: symptoms.append('abdominal_pain')

            for sym in symptoms_pool:
                if np.random.rand() < 0.05 and sym not in symptoms:
                    symptoms.append(sym)

            row = {
                'age': age,
                'gender_male': 1 if gender == 'male' else 0,
                'gender_female': 1 if gender == 'female' else 0,
                'temperature': temp,
                'bp_systolic': bp_sys,
                'bp_diastolic': bp_dia,
                'heart_rate': hr,
                'disease': disease
            }
            for sym in symptoms_pool:
                row[f'symptom_{sym}'] = 1 if sym in symptoms else 0
            data.append(row)
        df = pd.DataFrame(data)
        logger.info("Generated synthetic dataset.")

    vital_cols = ['age', 'gender_male', 'gender_female', 'temperature',
                  'bp_systolic', 'bp_diastolic', 'heart_rate']
    symptom_cols = [f'symptom_{s}' for s in symptoms_pool]
    feature_cols = vital_cols + symptom_cols

    X = df[feature_cols]
    y = df['disease']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    logger.info("\n" + classification_report(y_test, y_pred))

    explainer = shap.TreeExplainer(rf)
    joblib.dump({
        'model': rf,
        'feature_names': feature_cols,
        'explainer': explainer
    }, MODEL_PATH)
    logger.info(f"Model, feature names, and explainer saved to {MODEL_PATH}")
    return rf, feature_cols, explainer

# Load or train model, handling both old and new formats
if os.path.exists(MODEL_PATH):
    data = joblib.load(MODEL_PATH)
    if isinstance(data, dict):
        model = data['model']
        feature_names = data['feature_names']
        explainer = data.get('explainer')
        if explainer is None:
            explainer = shap.TreeExplainer(model)
    else:
        # Old format: just the model
        model = data
        vital_cols = ['age', 'gender_male', 'gender_female', 'temperature',
                      'bp_systolic', 'bp_diastolic', 'heart_rate']
        symptom_cols = [f'symptom_{s}' for s in symptoms_pool]
        feature_names = vital_cols + symptom_cols
        explainer = shap.TreeExplainer(model)
    logger.info("Model loaded from disk.")
else:
    model, feature_names, explainer = train_model()

class MLService:
    def __init__(self, model, feature_names, explainer):
        self.model = model
        self.feature_names = feature_names
        self.explainer = explainer

    def preprocess(self, symptoms: List[str], age: int, gender: str, vitals: Dict):
        data = {name: 0 for name in self.feature_names}
        for sym in symptoms:
            sym_col = f'symptom_{sym}'
            if sym_col in data:
                data[sym_col] = 1
        data['age'] = age
        data['gender_male'] = 1 if gender.lower() == 'male' else 0
        data['gender_female'] = 1 if gender.lower() == 'female' else 0
        data['temperature'] = vitals.get('temperature', 37.0)
        data['bp_systolic'] = vitals.get('bp_systolic', 120)
        data['bp_diastolic'] = vitals.get('bp_diastolic', 80)
        data['heart_rate'] = vitals.get('heart_rate', 70)

        df = pd.DataFrame([data])
        df = df[self.feature_names]
        return df

    def predict(self, symptoms: List[str], age: int, gender: str, vitals: Dict):
        X = self.preprocess(symptoms, age, gender, vitals)
        pred = self.model.predict(X)[0]
        probs = self.model.predict_proba(X)[0]
        classes = self.model.classes_
        prob_dict = {cls: prob for cls, prob in zip(classes, probs)}
        return {
            'disease': pred,
            'probability': probs[list(classes).index(pred)],
            'all_probabilities': prob_dict
        }

    def explain_shap(self, symptoms: List[str], age: int, gender: str, vitals: Dict):
        X = self.preprocess(symptoms, age, gender, vitals)
        shap_values = self.explainer.shap_values(X)
        pred = self.model.predict(X)[0]
        class_idx = list(self.model.classes_).index(pred)

        # Handle different output structures
        if isinstance(shap_values, list):
            shap_values_class = shap_values[class_idx][0]
        elif hasattr(shap_values, 'values'):
            shap_values_class = shap_values.values[0]
        else:
            shap_values_class = shap_values[0]

        # Ensure it's a 1D array of scalars
        shap_values_class = np.array(shap_values_class).flatten()

        contributions = list(zip(self.feature_names, shap_values_class))
        contributions.sort(key=lambda x: abs(float(x[1])), reverse=True)
        return [{"feature": feat, "value": float(val)} for feat, val in contributions]

ml_service = MLService(model, feature_names, explainer)

# ----------------------------------------------------------------------
# DeepSeek via OpenRouter Service
# ----------------------------------------------------------------------
class DeepSeekService:
    def __init__(self):
        self.api_key = OPENROUTER_API_KEY
        self.api_url = OPENROUTER_API_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": OPENROUTER_SITE_URL,
            "X-Title": OPENROUTER_APP_NAME,
        }

    async def explain(self, symptoms: List[str], predicted_disease: str) -> str:
        prompt = f"""
        A patient presents with symptoms: {', '.join(symptoms)}. 
        The predicted disease is {predicted_disease}. 
        Provide a simple, empathetic explanation for the patient and the healthcare worker. 
        Include:
        - What this disease means
        - Common causes
        - Reassurance and next steps
        Use simple language suitable for low-literacy patients.
        """
        payload = {
            "model": "deepseek/deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 500
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(self.api_url, json=payload, headers=self.headers)
            resp.raise_for_status()
            data = resp.json()
            return data['choices'][0]['message']['content']

    async def treatment(self, disease: str) -> str:
        prompt = f"""
        Based on standard Nigerian clinical guidelines (e.g., Federal Ministry of Health), 
        provide a step-by-step treatment plan for {disease} in a primary healthcare setting. 
        Include:
        - First-line medications (with dosages for adults)
        - Supportive care
        - When to refer
        Keep it concise and practical.
        """
        payload = {
            "model": "deepseek/deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 600
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(self.api_url, json=payload, headers=self.headers)
            resp.raise_for_status()
            data = resp.json()
            return data['choices'][0]['message']['content']

    async def chat(self, message: str, context: dict = None) -> str:
        system_msg = "You are a helpful medical assistant for primary healthcare workers in Nigeria. Provide accurate, safe, and concise advice. If unsure, advise to consult a doctor."
        user_msg = message
        if context:
            user_msg = f"Context: {context}\n\nQuestion: {message}"
        payload = {
            "model": "deepseek/deepseek-chat",
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ],
            "temperature": 0.3,
            "max_tokens": 400
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(self.api_url, json=payload, headers=self.headers)
            resp.raise_for_status()
            data = resp.json()
            return data['choices'][0]['message']['content']

deepseek_service = DeepSeekService()

# ----------------------------------------------------------------------
# FastAPI App
# ----------------------------------------------------------------------
app = FastAPI(title="CDSS Nigeria", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------------------------
# API Endpoints
# ----------------------------------------------------------------------
@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, db: Session = Depends(get_db)):
    prediction = ml_service.predict(
        symptoms=request.symptoms,
        age=request.age,
        gender=request.gender,
        vitals=request.vitals
    )

    patient = Patient(
        name=cipher.encrypt(b"Anonymous").decode(),
        age=request.age,
        gender=request.gender,
        consent_given=True
    )
    db.add(patient)
    db.flush()

    visit = Visit(
        patient_id=patient.id,
        symptoms=request.symptoms,
        vitals=request.vitals,
        prediction=prediction['disease'],
        probability=prediction['probability']
    )
    db.add(visit)
    db.commit()

    return PredictionResponse(
        disease=prediction['disease'],
        probability=prediction['probability'],
        all_probabilities=prediction['all_probabilities']
    )

@app.post("/api/v1/explain", response_model=ExplainResponse)
async def explain(request: ExplainRequest):
    try:
        explanation = await deepseek_service.explain(request.symptoms, request.predicted_disease)
        treatment = await deepseek_service.treatment(request.predicted_disease)
        return ExplainResponse(explanation=explanation, treatment=treatment)
    except Exception as e:
        logger.error(f"DeepSeek API error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DeepSeek API error: {str(e)}")

@app.post("/api/v1/explain_shap", response_model=ShapExplanationResponse)
async def explain_shap(request: PredictionRequest):
    try:
        contributions = ml_service.explain_shap(
            symptoms=request.symptoms,
            age=request.age,
            gender=request.gender,
            vitals=request.vitals
        )
        return ShapExplanationResponse(contributions=contributions)
    except Exception as e:
        logger.error(f"SHAP explanation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SHAP explanation error: {str(e)}")

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        reply = await deepseek_service.chat(request.message, request.context)
        return ChatResponse(reply=reply)
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

@app.get("/api/v1/surveillance", response_model=List[SurveillanceOut])
async def get_surveillance(days: int = 30, db: Session = Depends(get_db)):
    since = datetime.now().date() - timedelta(days=days)
    results = db.query(
        SurveillanceData.location,
        SurveillanceData.disease,
        func.sum(SurveillanceData.frequency).label('frequency'),
        SurveillanceData.date
    ).filter(SurveillanceData.date >= since).group_by(
        SurveillanceData.location, SurveillanceData.disease, SurveillanceData.date
    ).all()
    return [SurveillanceOut(
        location=r.location,
        disease=r.disease,
        frequency=r.frequency,
        date=r.date
    ) for r in results]

@app.post("/api/v1/surveillance/seed")
async def seed_surveillance(db: Session = Depends(get_db)):
    from random import choice, randint
    locations = ["Lagos", "Kano", "Abuja", "Port Harcourt", "Ibadan"]
    for _ in range(20):
        sd = SurveillanceData(
            location=choice(locations),
            disease=choice(diseases),
            frequency=randint(1, 20),
            date=datetime.now().date() - timedelta(days=randint(0, 60))
        )
        db.add(sd)
    db.commit()
    return {"msg": "Surveillance data seeded"}

@app.get("/")
async def root():
    return {"message": "CDSS Nigeria API is running. Use /docs for documentation."}

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)