# cdss_app.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import logging
import httpx
import asyncio
import json
import re
from typing import Dict, Any, List, Optional
from datetime import datetime
import uvicorn
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ----------------------------
# Configuration
# ----------------------------
DATA_FILE = "synthetic_phc_dataset.csv"
MODEL_FILE = "rf_cdss_model.pkl"

# OpenRouter API Configuration
OPENROUTER_API_KEY = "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"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "deepseek/deepseek-chat"  # Using DeepSeek model via OpenRouter


# ----------------------------
# Lifespan Manager
# ----------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown"""
    logger.info("🚀 Starting Clinical Decision Support System...")

    # Initialize model and data
    global model
    model = await initialize_system()

    # Initialize HTTP client for API calls
    app.state.http_client = httpx.AsyncClient(
        timeout=30.0,
        limits=httpx.Limits(max_keepalive_connections=5, max_connections=10)
    )

    logger.info("✅ System initialized successfully")
    yield

    # Cleanup
    logger.info("🛑 Shutting down...")
    await app.state.http_client.aclose()


# ----------------------------
# Initialize FastAPI with lifespan
# ----------------------------
app = FastAPI(
    title="MedAI - Clinical Decision Support System",
    description="AI-powered clinical risk assessment with DeepSeek explainability",
    version="2.0.0",
    lifespan=lifespan
)

# Allow CORS for frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for frontend
try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception as e:
    logger.warning(f"Could not mount static directory: {e}")
    os.makedirs("static", exist_ok=True)

# Global model variable
model = None


# ----------------------------
# Data Models
# ----------------------------
class PatientData(BaseModel):
    """Patient clinical data input model"""
    age: int = Field(..., ge=0, le=120, description="Patient age (0-120 years)")
    sex: int = Field(..., ge=0, le=1, description="Sex: 0=Female, 1=Male")
    fever: int = Field(..., ge=0, le=1, description="Fever: 0=No, 1=Yes")
    cough: int = Field(..., ge=0, le=1, description="Cough: 0=No, 1=Yes")
    blood_pressure: int = Field(..., ge=0, le=2, description="BP: 0=Normal, 1=Elevated, 2=High")
    glucose: int = Field(..., ge=0, le=2, description="Glucose: 0=Normal, 1=Elevated, 2=High")

    @validator('age')
    def validate_age(cls, v):
        if v < 0 or v > 120:
            raise ValueError('Age must be between 0 and 120')
        return v

    class Config:
        schema_extra = {
            "example": {
                "age": 45,
                "sex": 1,
                "fever": 1,
                "cough": 0,
                "blood_pressure": 1,
                "glucose": 2
            }
        }


class PredictionResponse(BaseModel):
    """Prediction response model"""
    success: bool
    risk_prediction: int
    probability: float
    risk_score: float
    risk_factors: List[str]
    severity: str
    interpretation: str
    recommendation: Dict[str, str]
    explanation: Optional[Dict[str, str]] = None
    ai_model_used: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    deepseek_api: str
    timestamp: str
    version: str


class ModelInfoResponse(BaseModel):
    """Model information response"""
    model_type: str
    n_estimators: int
    max_depth: int
    feature_importance: Dict[str, float]
    n_classes: int
    explainability: str
    status: str


# ----------------------------
# Dataset Generation
# ----------------------------
def generate_dataset():
    """Generate synthetic patient data for training"""
    logger.info("📊 Generating synthetic dataset...")
    np.random.seed(42)
    N = 2000

    ages = np.random.randint(1, 80, N)
    sex = np.random.choice([0, 1], N)
    fever = np.random.choice([0, 1], N, p=[0.4, 0.6])
    cough = np.random.choice([0, 1], N, p=[0.5, 0.5])
    blood_pressure = np.random.choice([0, 1, 2], N, p=[0.5, 0.3, 0.2])
    glucose = np.random.choice([0, 1, 2], N, p=[0.6, 0.25, 0.15])

    def calculate_risk(fever_val, cough_val, bp_val, glucose_val):
        score = fever_val * 2 + cough_val + bp_val * 2 + glucose_val * 2
        return 1 if score >= 5 else 0

    risk = [calculate_risk(f, c, bp, g)
            for f, c, bp, g in zip(fever, cough, blood_pressure, glucose)]

    df = pd.DataFrame({
        "age": ages,
        "sex": sex,
        "fever": fever,
        "cough": cough,
        "blood_pressure": blood_pressure,
        "glucose": glucose,
        "risk_label": risk
    })

    # Add some clinical reality to the data
    # Older patients have slightly higher risk
    age_risk = (ages > 60).astype(int) * 0.3
    df['risk_label'] = (df['risk_label'] + age_risk > 0.5).astype(int)

    df.to_csv(DATA_FILE, index=False)
    logger.info(f"✅ Dataset created with {N} samples")
    return df


# ----------------------------
# Model Training
# ----------------------------
def train_model():
    """Train and evaluate Random Forest model"""
    logger.info("🤖 Training Random Forest model...")

    # Check if dataset exists
    if not os.path.exists(DATA_FILE):
        generate_dataset()

    # Load and prepare data
    df = pd.read_csv(DATA_FILE)
    X = df.drop("risk_label", axis=1)
    y = df["risk_label"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model with optimized parameters
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Calculate feature importance
    feature_names = ['age', 'sex', 'fever', 'cough', 'blood_pressure', 'glucose']
    feature_importance = dict(zip(feature_names, model.feature_importances_))

    logger.info(f"✅ Model Accuracy: {accuracy * 100:.2f}%")
    logger.info(f"📈 Feature Importance: {feature_importance}")

    # Save model
    joblib.dump(model, MODEL_FILE)
    logger.info("💾 Model saved successfully")

    return model, feature_importance, accuracy


# ----------------------------
# System Initialization
# ----------------------------
async def initialize_system():
    """Initialize dataset and model asynchronously"""
    try:
        if not os.path.exists(DATA_FILE):
            generate_dataset()

        if not os.path.exists(MODEL_FILE):
            model, _, _ = train_model()
        else:
            model = joblib.load(MODEL_FILE)
            logger.info("📦 Model loaded from disk")

        return model
    except Exception as e:
        logger.error(f"❌ Error initializing system: {str(e)}")
        raise


# ----------------------------
# Risk Factor Analysis
# ----------------------------
def analyze_risk_factors(patient: PatientData) -> List[str]:
    """Identify risk factors from patient data"""
    risk_factors = []

    # Age-based risk
    if patient.age > 60:
        risk_factors.append("advanced age (>60 years)")
    elif patient.age < 18:
        risk_factors.append("pediatric patient")

    # Symptom-based risk
    if patient.fever == 1:
        risk_factors.append("fever")
    if patient.cough == 1:
        risk_factors.append("cough")

    # Blood pressure risk
    if patient.blood_pressure == 1:
        risk_factors.append("elevated blood pressure")
    elif patient.blood_pressure == 2:
        risk_factors.append("high blood pressure (hypertension)")

    # Glucose risk
    if patient.glucose == 1:
        risk_factors.append("elevated glucose levels")
    elif patient.glucose == 2:
        risk_factors.append("high glucose levels (hyperglycemia)")

    return risk_factors


def determine_severity(prediction: int, probability: float) -> tuple:
    """Determine severity level and interpretation"""
    if prediction == 1:
        if probability > 0.8:
            return "critical", "🚨 CRITICAL: Immediate Medical Attention Required"
        else:
            return "high", "⚠️ HIGH RISK: Urgent Medical Evaluation Recommended"
    else:
        if probability < 0.2:
            return "low", "✅ LOW RISK: Routine Monitoring Only"
        else:
            return "moderate", "📋 MODERATE RISK: Follow-up Recommended Within 48 Hours"


# ----------------------------
# DeepSeek AI Integration
# ----------------------------
async def get_deepseek_explanation(
        patient: PatientData,
        prediction: int,
        probability: float,
        risk_factors: List[str],
        risk_score: float,
        http_client: httpx.AsyncClient
) -> Dict[str, str]:
    """
    Get AI-powered explanation from DeepSeek via OpenRouter
    """
    try:
        # Prepare clinical context
        sex_text = "Male" if patient.sex == 1 else "Female"

        # Map numerical values to clinical descriptions
        bp_map = {
            0: "Normal (systolic <120 mmHg)",
            1: "Elevated (systolic 120-129 mmHg)",
            2: "High (systolic ≥130 mmHg)"
        }

        glucose_map = {
            0: "Normal (<100 mg/dL)",
            1: "Elevated (100-125 mg/dL)",
            2: "High (≥126 mg/dL)"
        }

        fever_text = "Present (≥38°C)" if patient.fever == 1 else "Absent"
        cough_text = "Present" if patient.cough == 1 else "Absent"

        risk_level = "HIGH" if prediction == 1 else "LOW"

        # Create structured prompt for DeepSeek
        prompt = f"""You are a clinical decision support AI. Provide a detailed medical analysis based on the following patient data:

PATIENT CLINICAL DATA:
- Demographics: {patient.age}-year-old {sex_text}
- Vital Signs: Blood Pressure: {bp_map[patient.blood_pressure]}
- Laboratory: Glucose: {glucose_map[patient.glucose]}
- Symptoms: Fever: {fever_text}, Cough: {cough_text}

RISK ASSESSMENT RESULTS:
- Risk Classification: {risk_level} RISK
- Risk Score: {risk_score:.1f}% (0-100%)
- Probability: {probability * 100:.1f}%
- Identified Risk Factors: {', '.join(risk_factors) if risk_factors else 'None'}

Based on this clinical data, provide a comprehensive medical analysis in the following JSON format:

{{
    "summary": "A concise 2-3 sentence summary of the overall risk assessment, mentioning key patient characteristics",
    "key_factors": "Detailed explanation of the specific pathophysiological factors contributing to this risk level, referencing the patient's actual values",
    "recommendations": "Specific, actionable clinical recommendations including follow-up timeline, necessary tests, and interventions",
    "warnings": "Critical warnings and red flags, including specific symptoms that warrant immediate medical attention"
}}

Requirements:
- Use medical terminology but make it understandable
- Be specific to this patient's data, not generic
- Include numerical values where relevant
- Follow evidence-based guidelines
- Prioritize patient safety
"""

        # Make API call to OpenRouter
        response = await http_client.post(
            OPENROUTER_API_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": "MedAI - Clinical Decision Support"
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a senior clinical decision support AI specializing in internal medicine and risk stratification. Provide evidence-based, patient-specific analyses."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.3,  # Lower temperature for more consistent medical advice
                "max_tokens": 1500,
                "response_format": {"type": "json_object"}
            }
        )

        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']

            # Parse JSON response
            try:
                # Extract JSON if it's wrapped in markdown
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                    explanation_dict = json.loads(json_str)

                    # Validate and clean the response
                    return {
                        "summary": explanation_dict.get("summary",
                                                        generate_clinical_summary(patient, prediction, risk_score)),
                        "key_factors": explanation_dict.get("key_factors",
                                                            generate_key_factors_analysis(patient, risk_factors)),
                        "recommendations": explanation_dict.get("recommendations",
                                                                generate_clinical_recommendations(prediction,
                                                                                                  risk_factors)),
                        "warnings": explanation_dict.get("warnings", generate_clinical_warnings(patient, prediction))
                    }
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON response, using fallback")
                return generate_fallback_explanation(patient, prediction, risk_factors, risk_score)
        else:
            logger.error(f"OpenRouter API error: {response.status_code}")
            return generate_fallback_explanation(patient, prediction, risk_factors, risk_score)

    except Exception as e:
        logger.error(f"DeepSeek API error: {str(e)}")
        return generate_fallback_explanation(patient, prediction, risk_factors, risk_score)


# ----------------------------
# Clinical Content Generation
# ----------------------------
def generate_clinical_summary(patient: PatientData, prediction: int, risk_score: float) -> str:
    """Generate clinical summary based on patient data"""
    sex_text = "male" if patient.sex == 1 else "female"
    risk_text = "HIGH" if prediction == 1 else "LOW"

    summary = f"This {patient.age}-year-old {sex_text} patient presents with a {risk_text} clinical risk profile "
    summary += f"(risk score: {risk_score:.1f}%). "

    if patient.fever == 1 and patient.cough == 1:
        summary += "The presence of both fever and cough suggests a possible respiratory infection. "
    elif patient.fever == 1:
        summary += "The fever indicates an active inflammatory process. "
    elif patient.cough == 1:
        summary += "The cough may indicate respiratory involvement. "

    if patient.blood_pressure > 0 or patient.glucose > 0:
        summary += "Abnormal vital signs and laboratory values require attention."

    return summary


def generate_key_factors_analysis(patient: PatientData, risk_factors: List[str]) -> str:
    """Generate detailed analysis of key factors"""
    analysis = "Based on the clinical assessment, the following factors contribute to the risk profile:\n\n"

    if risk_factors:
        for factor in risk_factors:
            analysis += f"• {factor}\n"
    else:
        analysis += "No significant risk factors were identified in the current assessment.\n"

    # Add physiological context
    if patient.blood_pressure == 2:
        analysis += "\n⚠️ Hypertension requires management to prevent cardiovascular complications."
    if patient.glucose == 2:
        analysis += "\n⚠️ Hyperglycemia indicates need for diabetes screening and management."
    if patient.age > 60:
        analysis += "\n⚠️ Advanced age increases baseline cardiovascular and metabolic risks."

    return analysis


def generate_clinical_recommendations(prediction: int, risk_factors: List[str]) -> str:
    """Generate clinical recommendations based on risk level"""
    if prediction == 1:
        recs = "🔴 URGENT CLINICAL ACTION REQUIRED:\n\n"
        recs += "1. Immediate Evaluation: Patient requires urgent medical assessment within 24 hours\n"
        recs += "2. Diagnostic Tests: Consider CBC, BMP, ECG, and chest X-ray based on symptoms\n"
        recs += "3. Specialist Referral: Cardiology or Internal Medicine consultation recommended\n"
        recs += "4. Monitoring: Close monitoring of vital signs every 4-6 hours\n"

        if "hypertension" in str(risk_factors) or "high blood pressure" in str(risk_factors):
            recs += "\n5. Blood Pressure Management: Initiate or adjust antihypertensive therapy"
        if "hyperglycemia" in str(risk_factors) or "high glucose" in str(risk_factors):
            recs += "\n6. Glucose Control: Check HbA1c, consider diabetes management"
    else:
        recs = "🟢 ROUTINE CLINICAL MANAGEMENT:\n\n"
        recs += "1. Follow-up: Schedule routine follow-up within 1-2 weeks\n"
        recs += "2. Preventive Care: Continue regular health maintenance\n"
        recs += "3. Lifestyle Counseling: Reinforce healthy lifestyle modifications\n"
        recs += "4. Monitoring: Regular self-monitoring of symptoms\n"

        if risk_factors:
            recs += "\n⚠️ Address modifiable risk factors during follow-up"

    return recs


def generate_clinical_warnings(patient: PatientData, prediction: int) -> str:
    """Generate clinical warnings based on patient data"""
    warnings = "🚨 RED FLAGS AND WARNINGS:\n\n"

    if prediction == 1:
        warnings += "• Seek immediate medical attention if symptoms worsen\n"
        warnings += "• Do not delay care - this is a high-risk presentation\n"

        if patient.blood_pressure == 2:
            warnings += "• Hypertensive urgency: Seek care if BP >180/120 mmHg\n"
        if patient.glucose == 2:
            warnings += "• Hyperglycemic emergency: Watch for confusion, dehydration\n"
        if patient.fever == 1 and patient.cough == 1:
            warnings += "• Respiratory distress: Watch for shortness of breath\n"
    else:
        warnings += "• Monitor for new or worsening symptoms\n"
        warnings += "• Return to clinic if symptoms persist beyond 48 hours\n"
        warnings += "• Emergency warning signs: chest pain, severe headache, confusion\n"

    return warnings


def generate_fallback_explanation(
        patient: PatientData,
        prediction: int,
        risk_factors: List[str],
        risk_score: float
) -> Dict[str, str]:
    """Generate complete fallback explanation"""
    return {
        "summary": generate_clinical_summary(patient, prediction, risk_score),
        "key_factors": generate_key_factors_analysis(patient, risk_factors),
        "recommendations": generate_clinical_recommendations(prediction, risk_factors),
        "warnings": generate_clinical_warnings(patient, prediction)
    }


# ----------------------------
# API Endpoints
# ----------------------------
@app.get("/", response_class=JSONResponse)
async def root():
    """Root endpoint"""
    return {
        "name": "MedAI - Clinical Decision Support System",
        "version": "2.0.0",
        "description": "AI-powered clinical risk assessment with DeepSeek explainability",
        "endpoints": {
            "GET /": "This information",
            "GET /api/health": "System health check",
            "GET /api/model-info": "ML model information",
            "POST /api/predict": "Submit patient data for risk assessment"
        },
        "frontend": "/static/index.html",
        "docs": "/docs"
    }


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        deepseek_api="configured",
        timestamp=datetime.now().isoformat(),
        version="2.0.0"
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
async def model_info():
    """Get model information"""
    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        feature_names = ['age', 'sex', 'fever', 'cough', 'blood_pressure', 'glucose']
        feature_importance = dict(zip(feature_names, model.feature_importances_))

        return ModelInfoResponse(
            model_type="Random Forest Classifier",
            n_estimators=model.n_estimators,
            max_depth=model.max_depth or 8,
            feature_importance=feature_importance,
            n_classes=model.n_classes_,
            explainability="DeepSeek AI via OpenRouter",
            status="loaded"
        )
    except Exception as e:
        logger.error(f"Model info error: {str(e)}")
        raise HTTPException(status_code=500, detail="Could not retrieve model information")


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(patient: PatientData):
    """
    Predict patient risk and get AI-powered clinical explanation
    """
    try:
        # Validate model
        if model is None:
            raise HTTPException(status_code=503, detail="Model not initialized")

        # Prepare input
        input_df = pd.DataFrame([patient.dict()])

        # Make prediction
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        probability = float(probabilities[1])
        risk_score = probability * 100

        # Analyze risk factors
        risk_factors = analyze_risk_factors(patient)

        # Determine severity
        severity, interpretation = determine_severity(prediction, probability)

        # Get AI explanation (with timeout)
        try:
            explanation = await asyncio.wait_for(
                get_deepseek_explanation(
                    patient,
                    prediction,
                    probability,
                    risk_factors,
                    risk_score,
                    app.state.http_client
                ),
                timeout=25.0
            )
        except asyncio.TimeoutError:
            logger.warning("DeepSeek API timeout, using fallback")
            explanation = generate_fallback_explanation(patient, prediction, risk_factors, risk_score)

        # Prepare response
        return PredictionResponse(
            success=True,
            risk_prediction=prediction,
            probability=round(probability, 3),
            risk_score=round(risk_score, 1),
            risk_factors=risk_factors,
            severity=severity,
            interpretation=interpretation,
            recommendation={
                "follow_up": "within 24 hours" if prediction == 1 else "within 1 week",
                "priority": "high" if prediction == 1 else "low"
            },
            explanation=explanation,
            ai_model_used=OPENROUTER_MODEL if explanation != generate_fallback_explanation(patient, prediction,
                                                                                           risk_factors,
                                                                                           risk_score) else "fallback"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/api/explain")
async def explain_only(patient: PatientData):
    """
    Get explanation only for existing patient data
    """
    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model not initialized")

        # Make prediction
        input_df = pd.DataFrame([patient.dict()])
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        probability = float(probabilities[1])
        risk_score = probability * 100
        risk_factors = analyze_risk_factors(patient)

        # Get explanation
        explanation = await get_deepseek_explanation(
            patient,
            prediction,
            probability,
            risk_factors,
            risk_score,
            app.state.http_client
        )

        return {
            "success": True,
            "explanation": explanation,
            "ai_model_used": OPENROUTER_MODEL
        }
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


# ----------------------------
# Error Handlers
# ----------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc) if app.debug else None
        }
    )


# ----------------------------
# Run the application
# ----------------------------
if __name__ == "__main__":
    uvicorn.run(
        "cdss_app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )