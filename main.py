import asyncio
import json
import os
import sys
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from functools import wraps

from fastapi import FastAPI, HTTPException, Depends, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, ConfigDict, Field
from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    ForeignKey, DateTime, Text, Table, and_
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, Session
from sqlalchemy.exc import IntegrityError, SQLAlchemyError, OperationalError
from sqlalchemy.sql import func

# ---------- Configuration ----------
# Use a NEW database file – the old one remains untouched
DATABASE_URL = "sqlite:///./deepmind_portal_new.db"
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
CORS_ORIGINS = ["*"]

# ---------- Configure Logging ----------
logging.basicConfig(
    level=logging.INFO if ENVIRONMENT == "production" else logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('app.log')
    ]
)
logger = logging.getLogger(__name__)

# ---------- Database Setup ----------
connect_args = {"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_size=20,
    max_overflow=40,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=ENVIRONMENT == "development"
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Association table for student-course enrollment
student_course = Table(
    'student_course',
    Base.metadata,
    Column('student_id', Integer, ForeignKey('students.id', ondelete="CASCADE")),
    Column('course_id', Integer, ForeignKey('courses.id', ondelete="CASCADE"))
)


# ---------- Database Models ----------
class Student(Base):
    __tablename__ = "students"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password = Column(String, nullable=False)
    created_at = Column(DateTime, server_default=func.now(), index=True)
    updated_at = Column(DateTime, onupdate=func.now())
    enrolled_courses = relationship("Course", secondary=student_course, backref="students")


class Admin(Base):
    __tablename__ = "admins"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password = Column(String, nullable=False)
    created_at = Column(DateTime, server_default=func.now())


class Course(Base):
    __tablename__ = "courses"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now())


class PaymentVerification(Base):
    __tablename__ = "payment_verifications"
    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String, default="pending", index=True)
    requested_at = Column(DateTime, server_default=func.now(), index=True)
    approved_at = Column(DateTime, nullable=True)
    student = relationship("Student")
    course = relationship("Course")


class Schedule(Base):
    __tablename__ = "schedules"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    date = Column(String, nullable=False, index=True)
    time = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now())


class Assignment(Base):
    __tablename__ = "assignments"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    google_form_link = Column(String, nullable=False)
    posted_at = Column(DateTime, server_default=func.now(), index=True)


class Performance(Base):
    __tablename__ = "performances"
    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    marks = Column(Float, nullable=True)
    grade = Column(String, nullable=True)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


# ---------- Simple retry decorator ----------
def retry(max_attempts=3, delay=1):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    logger.warning(f"Attempt {attempt + 1}/{max_attempts} failed: {e}")
                    if attempt == max_attempts - 1:
                        raise
                    time.sleep(delay * (attempt + 1))
            return None

        return wrapper

    return decorator


# ---------- Lifespan ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Creating database tables...")
    Base.metadata.create_all(bind=engine)

    # Seed initial data
    db = SessionLocal()
    try:
        # Create default courses if none exist
        if not db.query(Course).first():
            logger.info("Creating default courses...")
            courses = [
                Course(name="Science", description="Explore physics, chemistry, and biology"),
                Course(name="Mathematics", description="Algebra, Calculus, and Geometry"),
                Course(name="Computer Science", description="Programming, Algorithms, and Data Structures"),
                Course(name="English", description="Literature, Grammar, and Writing"),
                Course(name="History", description="World History and Civilization")
            ]
            db.add_all(courses)
            db.commit()

        # Create default admin if none exists
        admin_email = "admin@deepmind.com"
        if not db.query(Admin).filter(Admin.email == admin_email).first():
            logger.info("Creating default admin...")
            hashed = CryptContext(schemes=["bcrypt"], deprecated="auto").hash("admin123")
            db.add(Admin(email=admin_email, password=hashed))
            db.commit()

        # Create a test student
        student_email = "student@test.com"
        if not db.query(Student).filter(Student.email == student_email).first():
            logger.info("Creating test student...")
            hashed = CryptContext(schemes=["bcrypt"], deprecated="auto").hash("student123")
            db.add(Student(email=student_email, password=hashed))
            db.commit()

        logger.info("Database initialization complete!")
    except Exception as e:
        logger.error(f"Error seeding database: {e}")
        db.rollback()
    finally:
        db.close()

    yield

    logger.info("Shutting down application...")


# ---------- FastAPI App ----------
app = FastAPI(
    title="DeepMind Academy Portal",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if ENVIRONMENT != "production" else None,
    redoc_url="/redoc" if ENVIRONMENT != "production" else None
)

# ---------- CORS ----------
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600
)


# ---------- Exception Handlers ----------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": "Validation error", "errors": exc.errors()},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.warning(f"HTTP exception: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please try again later."},
    )


# ---------- Security & JWT ----------
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token", auto_error=False)


def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)


def get_password_hash(password):
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_student(token: str = Depends(oauth2_scheme), db: Session = Depends(lambda: SessionLocal())):
    credentials_exception = HTTPException(
        status_code=401,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"}
    )
    if not token:
        raise credentials_exception
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
    except JWTError as e:
        logger.warning(f"JWT error: {e}")
        raise credentials_exception
    student = db.query(Student).filter(Student.email == email).first()
    if student is None:
        raise credentials_exception
    return student


async def get_current_admin(token: str = Depends(oauth2_scheme), db: Session = Depends(lambda: SessionLocal())):
    credentials_exception = HTTPException(
        status_code=401,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"}
    )
    if not token:
        raise credentials_exception
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    admin = db.query(Admin).filter(Admin.email == email).first()
    if admin is None:
        raise credentials_exception
    return admin


def get_db():
    db = SessionLocal()
    try:
        yield db
    except SQLAlchemyError as e:
        logger.error(f"Database error: {e}")
        db.rollback()
        raise
    finally:
        db.close()


# ---------- Pydantic Models ----------
class StudentSignUp(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=50)


class StudentSignIn(BaseModel):
    email: EmailStr
    password: str


class AdminSignIn(BaseModel):
    email: EmailStr
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str
    expires_in: int = ACCESS_TOKEN_EXPIRE_MINUTES * 60


class CourseOut(BaseModel):
    id: int
    name: str
    description: Optional[str] = None


class CourseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)


class PaymentRequest(BaseModel):
    course_id: int


class PaymentVerificationOut(BaseModel):
    id: int
    student_email: str
    course_name: str
    requested_at: datetime
    model_config = ConfigDict(from_attributes=True)


class ScheduleIn(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    time: str = Field(pattern=r"^\d{2}:\d{2}$")
    description: Optional[str] = Field(None, max_length=500)


class ScheduleOut(ScheduleIn):
    id: int
    model_config = ConfigDict(from_attributes=True)


class AssignmentIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    google_form_link: str = Field(pattern=r"^https?://.*")


class AssignmentOut(AssignmentIn):
    id: int
    posted_at: datetime
    model_config = ConfigDict(from_attributes=True)


class PerformanceOut(BaseModel):
    student_email: str
    course_name: str
    marks: Optional[float] = None
    grade: Optional[str] = None


class StudentOut(BaseModel):
    id: int
    email: str


class GradeIn(BaseModel):
    student_id: int
    course_id: int
    marks: float = Field(gt=0, le=100)
    grade: str = Field(min_length=1, max_length=2)


class StudentGradeOut(BaseModel):
    course_name: str
    marks: Optional[float] = None
    grade: Optional[str] = None


class PasswordChange(BaseModel):
    old_password: str
    new_password: str = Field(min_length=6, max_length=50)


class MessageResponse(BaseModel):
    message: str
    success: bool = True


# ---------- Authentication Endpoints ----------
@app.post("/auth/student/signup", response_model=Token)
def student_signup(student: StudentSignUp, db: Session = Depends(get_db)):
    try:
        existing = db.query(Student).filter(Student.email == student.email).first()
        if existing:
            raise HTTPException(status_code=400, detail="Email already registered")
        hashed = get_password_hash(student.password)
        new_student = Student(email=student.email, password=hashed)
        db.add(new_student)
        db.commit()
        db.refresh(new_student)
        access_token = create_access_token(data={"sub": new_student.email, "role": "student"})
        logger.info(f"New student registered: {student.email}")
        return {"access_token": access_token, "token_type": "bearer", "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60}
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="Registration failed")
    except Exception as e:
        db.rollback()
        logger.error(f"Signup error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/auth/student/signin", response_model=Token)
def student_signin(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    try:
        student = db.query(Student).filter(Student.email == form_data.username).first()
        if not student or not verify_password(form_data.password, student.password):
            raise HTTPException(status_code=401, detail="Incorrect email or password")
        access_token = create_access_token(data={"sub": student.email, "role": "student"})
        logger.info(f"Student signed in: {student.email}")
        return {"access_token": access_token, "token_type": "bearer", "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Signin error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/auth/admin/signin", response_model=Token)
def admin_signin(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    try:
        admin = db.query(Admin).filter(Admin.email == form_data.username).first()
        if not admin or not verify_password(form_data.password, admin.password):
            raise HTTPException(status_code=401, detail="Incorrect email or password")
        access_token = create_access_token(data={"sub": admin.email, "role": "admin"})
        logger.info(f"Admin signed in: {admin.email}")
        return {"access_token": access_token, "token_type": "bearer", "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Admin signin error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------- Public Endpoints ----------
@app.get("/courses", response_model=List[CourseOut])
def list_courses(db: Session = Depends(get_db)):
    try:
        return db.query(Course).order_by(Course.name).all()
    except Exception as e:
        logger.error(f"Error listing courses: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch courses")


@app.get("/schedule", response_model=List[ScheduleOut])
def get_schedule(db: Session = Depends(get_db)):
    try:
        return db.query(Schedule).order_by(Schedule.date, Schedule.time).all()
    except Exception as e:
        logger.error(f"Error fetching schedule: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch schedule")


@app.get("/assignments", response_model=List[AssignmentOut])
def get_assignments(db: Session = Depends(get_db)):
    try:
        return db.query(Assignment).order_by(Assignment.posted_at.desc()).all()
    except Exception as e:
        logger.error(f"Error fetching assignments: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch assignments")


@app.get("/ping")
def ping():
    return {"message": "pong", "status": "ok", "timestamp": datetime.now().isoformat(), "version": "1.0.0"}


@app.get("/health")
def health_check():
    try:
        db = SessionLocal()
        db.execute("SELECT 1")
        db.close()
        return {"status": "healthy", "database": "connected", "timestamp": datetime.now().isoformat()}
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(status_code=503,
                            content={"status": "unhealthy", "database": "disconnected", "error": str(e),
                                     "timestamp": datetime.now().isoformat()})


# ---------- Student Endpoints ----------
@app.post("/payment/request", response_model=MessageResponse)
def request_payment(req: PaymentRequest, current_student: Student = Depends(get_current_student),
                    db: Session = Depends(get_db)):
    try:
        course = db.query(Course).filter(Course.id == req.course_id).first()
        if not course:
            raise HTTPException(status_code=404, detail="Course not found")
        if course in current_student.enrolled_courses:
            raise HTTPException(status_code=400, detail="Already enrolled in this course")
        existing = db.query(PaymentVerification).filter(
            and_(
                PaymentVerification.student_id == current_student.id,
                PaymentVerification.course_id == req.course_id,
                PaymentVerification.status == "pending"
            )
        ).first()
        if existing:
            raise HTTPException(status_code=400, detail="Payment request already pending")
        verification = PaymentVerification(student_id=current_student.id, course_id=req.course_id, status="pending")
        db.add(verification)
        db.commit()
        logger.info(f"Payment request created: Student {current_student.id} for Course {req.course_id}")
        return {"message": "Verification request sent successfully", "success": True}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Payment request error: {e}")
        raise HTTPException(status_code=500, detail="Failed to create payment request")


@app.get("/student/courses", response_model=List[CourseOut])
def get_my_courses(current_student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    try:
        return current_student.enrolled_courses
    except Exception as e:
        logger.error(f"Error fetching student courses: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch enrolled courses")


@app.post("/student/courses/{course_id}/drop", response_model=MessageResponse)
def drop_course(course_id: int, current_student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    try:
        course = db.query(Course).filter(Course.id == course_id).first()
        if not course:
            raise HTTPException(status_code=404, detail="Course not found")
        if course not in current_student.enrolled_courses:
            raise HTTPException(status_code=400, detail="Not enrolled in this course")
        current_student.enrolled_courses.remove(course)
        db.commit()
        logger.info(f"Course dropped: Student {current_student.id} dropped Course {course_id}")
        return {"message": "Course dropped successfully", "success": True}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Drop course error: {e}")
        raise HTTPException(status_code=500, detail="Failed to drop course")


@app.get("/student/grades", response_model=List[StudentGradeOut])
def get_my_grades(current_student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    try:
        performances = db.query(Performance).filter(Performance.student_id == current_student.id).all()
        result = []
        for perf in performances:
            course = db.query(Course).filter(Course.id == perf.course_id).first()
            if course:
                result.append({"course_name": course.name, "marks": perf.marks, "grade": perf.grade})
        return result
    except Exception as e:
        logger.error(f"Error fetching grades: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch grades")


@app.post("/student/change-password", response_model=MessageResponse)
def change_password(pwd_change: PasswordChange, current_student: Student = Depends(get_current_student),
                    db: Session = Depends(get_db)):
    try:
        if not verify_password(pwd_change.old_password, current_student.password):
            raise HTTPException(status_code=400, detail="Incorrect old password")
        current_student.password = get_password_hash(pwd_change.new_password)
        db.commit()
        logger.info(f"Password changed for student: {current_student.email}")
        return {"message": "Password changed successfully", "success": True}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Password change error: {e}")
        raise HTTPException(status_code=500, detail="Failed to change password")


# ---------- Admin Endpoints ----------
@app.get("/admin/verifications", response_model=List[PaymentVerificationOut])
def get_pending_verifications(current_admin: Admin = Depends(get_current_admin), db: Session = Depends(get_db)):
    try:
        verifications = db.query(PaymentVerification).filter(PaymentVerification.status == "pending").all()
        return [
            {"id": v.id, "student_email": v.student.email, "course_name": v.course.name, "requested_at": v.requested_at}
            for v in verifications]
    except Exception as e:
        logger.error(f"Error fetching verifications: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch verifications")


@app.post("/admin/verify/{request_id}", response_model=MessageResponse)
def approve_verification(request_id: int, current_admin: Admin = Depends(get_current_admin),
                         db: Session = Depends(get_db)):
    try:
        verification = db.query(PaymentVerification).filter(PaymentVerification.id == request_id).first()
        if not verification:
            raise HTTPException(status_code=404, detail="Verification request not found")
        if verification.status == "approved":
            raise HTTPException(status_code=400, detail="Request already approved")
        verification.status = "approved"
        verification.approved_at = datetime.now()
        student = verification.student
        course = verification.course
        if course not in student.enrolled_courses:
            student.enrolled_courses.append(course)
        db.commit()
        logger.info(f"Verification approved: Request {request_id} by admin {current_admin.email}")
        return {"message": "Payment verified and enrollment completed", "success": True}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Verification approval error: {e}")
        raise HTTPException(status_code=500, detail="Failed to approve verification")


@app.get("/admin/analytics", response_model=List[PerformanceOut])
def get_analytics(current_admin: Admin = Depends(get_current_admin), db: Session = Depends(get_db)):
    try:
        performances = db.query(Performance).all()
        result = []
        for perf in performances:
            student = db.query(Student).filter(Student.id == perf.student_id).first()
            course = db.query(Course).filter(Course.id == perf.course_id).first()
            if student and course:
                result.append({"student_email": student.email, "course_name": course.name, "marks": perf.marks,
                               "grade": perf.grade})
        return result
    except Exception as e:
        logger.error(f"Error fetching analytics: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch analytics")


@app.post("/admin/schedule", response_model=ScheduleOut)
def add_schedule(schedule: ScheduleIn, current_admin: Admin = Depends(get_current_admin),
                 db: Session = Depends(get_db)):
    try:
        new_schedule = Schedule(**schedule.model_dump())
        db.add(new_schedule)
        db.commit()
        db.refresh(new_schedule)
        logger.info(f"Schedule added: {schedule.title} by admin {current_admin.email}")
        return new_schedule
    except Exception as e:
        db.rollback()
        logger.error(f"Add schedule error: {e}")
        raise HTTPException(status_code=500, detail="Failed to add schedule")


@app.post("/admin/assignment", response_model=AssignmentOut)
def add_assignment(assignment: AssignmentIn, current_admin: Admin = Depends(get_current_admin),
                   db: Session = Depends(get_db)):
    try:
        new_assignment = Assignment(**assignment.model_dump())
        db.add(new_assignment)
        db.commit()
        db.refresh(new_assignment)
        logger.info(f"Assignment added: {assignment.title} by admin {current_admin.email}")
        return new_assignment
    except Exception as e:
        db.rollback()
        logger.error(f"Add assignment error: {e}")
        raise HTTPException(status_code=500, detail="Failed to add assignment")


@app.get("/admin/students", response_model=List[StudentOut])
def list_students(current_admin: Admin = Depends(get_current_admin), db: Session = Depends(get_db)):
    try:
        return db.query(Student).order_by(Student.id).all()
    except Exception as e:
        logger.error(f"Error listing students: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch students")


@app.get("/admin/students/{student_id}/courses", response_model=List[CourseOut])
def get_student_courses(student_id: int, current_admin: Admin = Depends(get_current_admin),
                        db: Session = Depends(get_db)):
    try:
        student = db.query(Student).filter(Student.id == student_id).first()
        if not student:
            raise HTTPException(status_code=404, detail="Student not found")
        return student.enrolled_courses
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching student courses: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch student courses")


@app.post("/admin/courses", response_model=CourseOut)
def create_course(course: CourseCreate, current_admin: Admin = Depends(get_current_admin),
                  db: Session = Depends(get_db)):
    try:
        existing = db.query(Course).filter(Course.name == course.name).first()
        if existing:
            raise HTTPException(status_code=400, detail="Course already exists")
        new_course = Course(name=course.name, description=course.description)
        db.add(new_course)
        db.commit()
        db.refresh(new_course)
        logger.info(f"Course created: {course.name} by admin {current_admin.email}")
        return new_course
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="Course already exists")
    except Exception as e:
        db.rollback()
        logger.error(f"Create course error: {e}")
        raise HTTPException(status_code=500, detail="Failed to create course")


@app.delete("/admin/courses/{course_id}", response_model=MessageResponse)
def delete_course(course_id: int, current_admin: Admin = Depends(get_current_admin), db: Session = Depends(get_db)):
    try:
        course = db.query(Course).filter(Course.id == course_id).first()
        if not course:
            raise HTTPException(status_code=404, detail="Course not found")
        if course.students:
            raise HTTPException(status_code=400, detail="Cannot delete course with enrolled students")
        db.delete(course)
        db.commit()
        logger.info(f"Course deleted: ID {course_id} by admin {current_admin.email}")
        return {"message": "Course deleted successfully", "success": True}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Delete course error: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete course")


@app.post("/admin/grades", response_model=MessageResponse)
def set_grade(grade: GradeIn, current_admin: Admin = Depends(get_current_admin), db: Session = Depends(get_db)):
    try:
        student = db.query(Student).filter(Student.id == grade.student_id).first()
        if not student:
            raise HTTPException(status_code=404, detail="Student not found")
        course = db.query(Course).filter(Course.id == grade.course_id).first()
        if not course:
            raise HTTPException(status_code=404, detail="Course not found")
        if course not in student.enrolled_courses:
            raise HTTPException(status_code=400, detail="Student not enrolled in this course")
        perf = db.query(Performance).filter(
            and_(Performance.student_id == grade.student_id, Performance.course_id == grade.course_id)
        ).first()
        if perf:
            perf.marks = grade.marks
            perf.grade = grade.grade
        else:
            perf = Performance(student_id=grade.student_id, course_id=grade.course_id, marks=grade.marks,
                               grade=grade.grade)
            db.add(perf)
        db.commit()
        logger.info(f"Grade set: Student {grade.student_id}, Course {grade.course_id} by admin {current_admin.email}")
        return {"message": "Grade saved successfully", "success": True}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Set grade error: {e}")
        raise HTTPException(status_code=500, detail="Failed to save grade")


# ---------- Run ----------
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8001))
    uvicorn.run("deepmind:app", host="0.0.0.0", port=port, reload=ENVIRONMENT == "development", log_level="info")
