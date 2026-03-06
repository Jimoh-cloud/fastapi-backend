from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import httpx
import json
import uuid
import re
import asyncio
from datetime import datetime, timedelta
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="DeepMind Physics Quiz API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# DeepSeek API configuration via OpenRouter
DEEPSEEK_API_KEY = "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"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Store active quizzes
active_quizzes: Dict[str, Dict[str, Any]] = {}


# Pydantic models
class QuizRequest(BaseModel):
    topic: str
    duration_minutes: int
    num_questions: int


class AnswerSubmission(BaseModel):
    quiz_id: str
    answers: List[Optional[int]]
    time_spent_seconds: int


# Topics data
TOPICS = [
    {"id": "mechanics", "name": "Mechanics"},
    {"id": "elasticity", "name": "Elasticity & Hooke's Law"},
    {"id": "waves", "name": "Waves & Oscillations"},
    {"id": "optics", "name": "Optics"},
    {"id": "thermodynamics", "name": "Thermodynamics"},
    {"id": "electricity", "name": "Electricity & Magnetism"},
    {"id": "modern_physics", "name": "Modern Physics"},
    {"id": "nuclear_physics", "name": "Nuclear Physics"},
    {"id": "fluid_mechanics", "name": "Fluid Mechanics"}
]


# ==================== Helper Functions ====================

def clean_deepseek_response(content: str) -> str:
    """Clean DeepSeek response to extract valid JSON"""
    # Remove markdown code blocks
    content = re.sub(r'```json\s*', '', content)
    content = re.sub(r'```\s*', '', content)

    # Remove any explanatory text before or after JSON
    # Find the first '[' and last ']'
    start_idx = content.find('[')
    end_idx = content.rfind(']')

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        content = content[start_idx:end_idx + 1]

    # Fix common JSON issues
    content = re.sub(r',\s*}', '}', content)  # Remove trailing commas in objects
    content = re.sub(r',\s*]', ']', content)  # Remove trailing commas in arrays

    return content.strip()


def validate_and_fix_questions(questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate and fix questions to ensure proper format"""
    valid_questions = []

    for i, q in enumerate(questions):
        try:
            # Ensure required fields exist
            if 'text' not in q:
                q['text'] = f"Question {i + 1}"
            if 'options' not in q:
                q['options'] = ["Option A", "Option B", "Option C", "Option D"]
            if 'correct' not in q:
                q['correct'] = 0
            if 'explanation' not in q:
                q['explanation'] = "No explanation provided."

            # Ensure options is a list of 4 strings
            if not isinstance(q['options'], list):
                q['options'] = ["Option A", "Option B", "Option C", "Option D"]
            elif len(q['options']) < 4:
                while len(q['options']) < 4:
                    q['options'].append(f"Option {chr(65 + len(q['options']))}")
            elif len(q['options']) > 4:
                q['options'] = q['options'][:4]

            # Fix correct answer format
            if isinstance(q['correct'], str):
                if q['correct'] in ['A', 'B', 'C', 'D']:
                    q['correct'] = ord(q['correct']) - ord('A')
                else:
                    try:
                        q['correct'] = int(q['correct'])
                    except:
                        q['correct'] = 0

            # Ensure correct is within range
            if not isinstance(q['correct'], int) or q['correct'] < 0 or q['correct'] > 3:
                q['correct'] = 0

            # Clean text
            q['text'] = str(q['text']).strip()
            q['explanation'] = str(q['explanation']).strip()
            q['options'] = [str(opt).strip() for opt in q['options']]

            valid_questions.append(q)

        except Exception as e:
            logger.error(f"Error validating question {i}: {str(e)}")
            # Add a default question as fallback
            valid_questions.append({
                'text': f"Sample Question {i + 1}",
                'options': ["Option A", "Option B", "Option C", "Option D"],
                'correct': 0,
                'explanation': "This is a sample question."
            })

    return valid_questions


# ==================== API Routes ====================

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse(
        content={
            "status": "ok",
            "timestamp": datetime.now().isoformat(),
            "message": "Server is running",
            "api_configured": bool(DEEPSEEK_API_KEY)
        },
        status_code=200
    )


@app.get("/api/topics")
async def get_topics():
    """Get all available physics topics"""
    return JSONResponse(content=TOPICS, status_code=200)


@app.post("/api/generate-quiz")
async def generate_quiz(request: QuizRequest):
    """Generate a new quiz using DeepSeek API"""
    try:
        logger.info(f"Generating quiz for topic: {request.topic}")

        # Get topic name
        topic_name = next((t["name"] for t in TOPICS if t["id"] == request.topic), request.topic)

        # Try to get questions from DeepSeek API
        try:
            questions = await generate_questions_from_deepseek(topic_name, request.num_questions)
            logger.info(f"Generated {len(questions)} questions from DeepSeek API")
            source = "deepseek"
        except Exception as e:
            logger.error(f"DeepSeek API failed: {str(e)}")
            questions = generate_sample_questions(topic_name, request.num_questions)
            source = "sample"

        # Ensure we have exactly the requested number of questions
        if len(questions) > request.num_questions:
            questions = questions[:request.num_questions]
        elif len(questions) < request.num_questions:
            # Add sample questions to reach the required count
            samples = generate_sample_questions(topic_name, request.num_questions - len(questions))
            questions.extend(samples)

        # Create quiz
        quiz_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        expires_at = (datetime.now() + timedelta(hours=2)).isoformat()

        quiz_data = {
            'id': quiz_id,
            'topic': topic_name,
            'duration_minutes': request.duration_minutes,
            'num_questions': len(questions),
            'questions': questions,
            'created_at': timestamp,
            'expires_at': expires_at,
            'start_time': timestamp,
            'source': source
        }

        active_quizzes[quiz_id] = quiz_data

        return JSONResponse(
            content={
                'quiz_id': quiz_id,
                'topic': topic_name,
                'duration_minutes': request.duration_minutes,
                'num_questions': len(questions),
                'questions': questions,
                'generated_at': timestamp,
                'expires_at': expires_at,
                'source': source
            },
            status_code=200
        )

    except Exception as e:
        logger.error(f"Quiz generation failed: {str(e)}")
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )


async def generate_questions_from_deepseek(topic: str, num_questions: int) -> List[Dict[str, Any]]:
    """Generate questions using DeepSeek API with proper response handling"""

    prompt = f"""Generate {num_questions} multiple choice physics questions about "{topic}" for WAEC/NECO/JAMB examinations.

Return a JSON array. Each question must have these exact fields:
- "text": the question text (use \\( \\) for LaTeX math)
- "options": array of 4 strings
- "correct": index of correct answer (0, 1, 2, or 3)
- "explanation": detailed explanation with LaTeX math

Example format:
[
  {{
    "text": "What is the SI unit of force?",
    "options": ["Joule", "Newton", "Watt", "Pascal"],
    "correct": 1,
    "explanation": "Newton is the SI unit of force, named after Sir Isaac Newton"
  }}
]

Make sure:
1. Questions are appropriate for high school physics
2. All options are plausible
3. Explanations are helpful
4. Use LaTeX for formulas: \\(E = mc^2\\), \\(F = ma\\), etc.

Return ONLY the JSON array. No other text, no markdown formatting."""

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "DeepMind Physics Quiz"
    }

    payload = {
        "model": "deepseek/deepseek-chat",
        "messages": [
            {"role": "system", "content": "You are a physics teacher. Always respond with valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 4000
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            logger.info("Sending request to DeepSeek API...")
            response = await client.post(OPENROUTER_URL, json=payload, headers=headers)

            if response.status_code != 200:
                error_text = await response.aread()
                logger.error(f"DeepSeek API error {response.status_code}: {error_text}")
                raise Exception(f"API returned status {response.status_code}")

            result = response.json()
            content = result['choices'][0]['message']['content']
            logger.info(f"Raw DeepSeek response received (length: {len(content)} chars)")

            # Clean the response
            cleaned_content = clean_deepseek_response(content)
            logger.info(f"Cleaned content: {cleaned_content[:200]}...")

            # Parse JSON
            try:
                questions = json.loads(cleaned_content)
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error: {e}")
                # Try to parse as plain text and extract JSON
                import ast
                try:
                    # Try to evaluate as Python literal
                    questions = ast.literal_eval(cleaned_content)
                except:
                    # If all else fails, create default questions
                    logger.error("Failed to parse DeepSeek response, using defaults")
                    return generate_sample_questions(topic, num_questions)

            # Validate and fix questions
            valid_questions = validate_and_fix_questions(questions)

            logger.info(f"Successfully validated {len(valid_questions)} questions")
            return valid_questions

    except httpx.TimeoutException:
        logger.error("DeepSeek API timeout after 60 seconds")
        raise Exception("DeepSeek API timeout")
    except Exception as e:
        logger.error(f"DeepSeek API error: {str(e)}")
        raise


def generate_sample_questions(topic: str, num_questions: int) -> List[Dict[str, Any]]:
    """Generate sample questions as fallback"""

    samples = [
        {
            "text": f"In {topic}, according to Hooke's law:",
            "options": [
                "Stress is proportional to strain",
                "Force is proportional to extension",
                "Strain is proportional to stress",
                "Force is proportional to strain"
            ],
            "correct": 1,
            "explanation": "Hooke's law states that force is proportional to extension within the elastic limit: \\(F \\propto e\\)"
        },
        {
            "text": "The SI unit of Young's modulus is:",
            "options": ["Newton (N)", "Newton per meter (N/m)", "Newton per square meter (N/m²)", "Joule (J)"],
            "correct": 2,
            "explanation": "Young's modulus = stress/strain. Stress has units \\(N/m^2\\), strain is dimensionless."
        },
        {
            "text": "A force of 20 N stretches a spring by 0.1 m. The spring constant is:",
            "options": ["2 N/m", "20 N/m", "200 N/m", "2000 N/m"],
            "correct": 2,
            "explanation": "\\(k = F/e = 20/0.1 = 200\\,\\text{N/m}\\)"
        },
        {
            "text": "The elastic limit is the point where:",
            "options": [
                "The material breaks",
                "Permanent deformation begins",
                "Hooke's law stops being valid",
                "The material yields"
            ],
            "correct": 1,
            "explanation": "Beyond the elastic limit, permanent deformation occurs when load is removed."
        },
        {
            "text": "Strain is defined as:",
            "options": [
                "Force per unit area",
                "Extension per unit length",
                "Force per unit length",
                "Energy per unit volume"
            ],
            "correct": 1,
            "explanation": "Strain = extension/original length. It is dimensionless."
        }
    ]

    # Return requested number of questions
    questions = []
    while len(questions) < num_questions:
        for q in samples:
            if len(questions) < num_questions:
                questions.append(q.copy())

    return questions[:num_questions]


@app.post("/api/submit-quiz")
async def submit_quiz(submission: AnswerSubmission):
    """Submit quiz answers and get results"""
    try:
        if submission.quiz_id not in active_quizzes:
            return JSONResponse(
                content={"error": "Quiz not found"},
                status_code=404
            )

        quiz = active_quizzes[submission.quiz_id]
        questions = quiz['questions']

        # Calculate results
        correct = 0
        results = []

        for i, (answer, question) in enumerate(zip(submission.answers, questions)):
            is_correct = answer is not None and answer == question['correct']
            if is_correct:
                correct += 1

            results.append({
                'question_number': i + 1,
                'user_answer': answer,
                'correct_answer': question['correct'],
                'is_correct': is_correct,
                'explanation': question['explanation']
            })

        # Calculate stats
        attempted = sum(1 for a in submission.answers if a is not None)
        skipped = len(questions) - attempted
        percentage = round((correct / len(questions)) * 100, 1)

        # Grade
        if percentage >= 75:
            grade = "A"
        elif percentage >= 65:
            grade = "B"
        elif percentage >= 50:
            grade = "C"
        elif percentage >= 40:
            grade = "D"
        else:
            grade = "F"

        minutes = submission.time_spent_seconds // 60
        seconds = submission.time_spent_seconds % 60

        return JSONResponse(
            content={
                'score': correct,
                'overall': len(questions),
                'percentage': percentage,
                'grade': grade,
                'attempted': attempted,
                'skipped': skipped,
                'time_spent_formatted': f"{minutes}m {seconds}s",
                'results': results
            },
            status_code=200
        )

    except Exception as e:
        logger.error(f"Submission error: {str(e)}")
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )


# Clean up expired quizzes
def cleanup_expired_quizzes():
    """Remove expired quizzes"""
    current_time = datetime.now()
    expired = []

    for quiz_id, quiz in active_quizzes.items():
        expires_at = datetime.fromisoformat(quiz['expires_at'])
        if current_time > expires_at:
            expired.append(quiz_id)

    for quiz_id in expired:
        del active_quizzes[quiz_id]
        logger.info(f"Removed expired quiz: {quiz_id}")


# Serve static files
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_frontend():
    """Serve the frontend"""
    return FileResponse("static/index.html")


@app.get("/{full_path:path}")
async def catch_all(full_path: str):
    """Catch-all route"""
    return FileResponse("static/index.html")


# Cleanup expired quizzes periodically
@app.on_event("startup")
async def startup_event():
    asyncio.create_task(periodic_cleanup())


async def periodic_cleanup():
    while True:
        await asyncio.sleep(3600)  # Run every hour
        cleanup_expired_quizzes()


if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 70)
    print("🧠 DeepMind Physics Quiz Server")
    print("=" * 70)
    print(f"\n🔑 DeepSeek API Key: {'✅ Present' if DEEPSEEK_API_KEY else '❌ Missing'}")
    print(f"🌐 OpenRouter URL: {OPENROUTER_URL}")
    print(f"\n📡 Server starting on port 8000")
    print(f"🌐 Open http://localhost:8000 in your browser")
    print("\n📝 If DeepSeek fails, sample questions will be used automatically")
    print("=" * 70 + "\n")


    # Test DeepSeek connection on startup
    async def test_connection():
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}"}
                response = await client.get("https://openrouter.ai/api/v1/auth/key", headers=headers)
                if response.status_code == 200:
                    print("✅ DeepSeek API key is valid")
                else:
                    print("❌ DeepSeek API key is invalid")
        except:
            print("⚠️ Could not verify DeepSeek API key")


    asyncio.run(test_connection())
    uvicorn.run(app, host="0.0.0.0", port=8000)