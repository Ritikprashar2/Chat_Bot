from io import BytesIO
import logging
from fastapi import FastAPI, Form, HTTPException, Request, Depends, status, APIRouter, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional, List, AsyncGenerator, Dict, Any
import json
import os
import asyncio
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
import spacy
from langchain.llms.base import LLM
from sse_starlette.sse import EventSourceResponse
import httpx
from fastapi.security.api_key import APIKeyHeader
import requests
from fastapi.encoders import jsonable_encoder
import re
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from datetime import datetime, date, timedelta
import uuid
from filelock import FileLock
from enum import Enum
from fastapi import UploadFile, File, HTTPException, status
import pandas as pd
from zoneinfo import ZoneInfo
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse



# --------------------- #
#       Logging         #
# --------------------- #

logging.basicConfig(
    level=logging.DEBUG,  # Set to DEBUG for detailed logs; change to INFO in production
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("newapi")

# --------------------- #
#       FastAPI App     #
# --------------------- #

app = FastAPI(
    title="B2B Portal Chatbot API",
    description="An AI-powered chatbot for B2B portals with payment gateways and multiple API integrations.",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------- #
#      Authentication   #
# --------------------- #

API_KEY_HEADER = APIKeyHeader(name='X-API-KEY', auto_error=False)

# Mock API keys for demonstration
API_KEYS = {
    "admin-key-123": "admin",
    "merchant-key-456": "merchant"
}

def get_api_key(api_key_header: Optional[str] = Depends(API_KEY_HEADER)) -> str:
    if not api_key_header:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API key missing."
        )
    role = API_KEYS.get(api_key_header)
    if not role:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key."
        )
    return role

# --------------------- #
#      Pydantic Models  #
# --------------------- #

class CategoryEnum(str, Enum):
    admin = "admin"
    merchant = "merchant"
    both = "both"

class ChatRequest(BaseModel):
    user_id: str = Field(..., example="user_12345")
    session_id: Optional[str] = Field(None, description="Unique identifier for the session")
    user_input: str = Field(..., example="How do I edit API credentials?")
    context: Optional[str] = Field("", description="Conversation history to maintain context")
    temperature: Optional[float] = Field(
        0.7, ge=0.0, le=1.0, description="Controls the randomness of the AI's responses"
    )
    max_tokens: Optional[int] = Field(
        150, ge=1, le=1000, description="Maximum number of tokens in the response"
    )

class AnswerSuggestion(BaseModel):
    answer: str
    score: float

class RelatedQuestion(BaseModel):
    question: str
    answer: str

class ChatResponse(BaseModel):
    answers: List[AnswerSuggestion] = Field(..., description="List of possible answers")
    related_questions: List[RelatedQuestion] = Field(..., description="List of related questions")
    sentiment: dict = Field(..., description="Sentiment analysis of the user input")

class ChatResponseWithSession(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    answers: List[AnswerSuggestion] = Field(..., description="List of possible answers")
    related_questions: List[RelatedQuestion] = Field(..., description="List of related questions")
    sentiment: dict = Field(..., description="Sentiment analysis of the user input")
    session_id: str

class FAQEntry(BaseModel):
    question: str
    answer: str

class FAQCreate(FAQEntry):
    pass

class FAQUpdate(BaseModel):
    category: Optional[str] = None
    question: Optional[str] = None
    answer: Optional[str] = None

class FAQResponse(BaseModel):
    id: int
    category: str
    question: str
    answer: str
    @validator('question', 'answer', pre=True, always=True)
    def convert_to_string(cls, v):
        if not isinstance(v, str):
            return str(v)
        return v

class FAQCreateWithCategory(BaseModel):
    category: CategoryEnum = Field(..., example="admin")
    question: str = Field(..., example="How do I edit API credentials?")
    answer: str = Field(..., example="You can edit API credentials by navigating to the settings page.")

class FAQUpdateWithCategory(BaseModel):
    category: Optional[CategoryEnum] = Field(None, example="admin")
    question: Optional[str] = Field(None, example="How do I edit API credentials?")
    answer: Optional[str] = Field(None, example="You can edit API credentials by navigating to the settings page.")

class OperationSuccessResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    id: Optional[int] = Field(None, description="ID of the FAQ")
   
class BulkOperation(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    id: Optional[int] = Field(None, description="ID of the FAQ")
    role: str = Field(..., description="Role of the user performing the operation")
    category: str = Field(..., description="FAQ categories used for this bulk upload")  # Changed to str


class FAQListResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    faqs: List[FAQResponse]

class OperationErrorResponse(BaseModel):
    statusCode: int = Field(0, description="0 for error")
    message: str

class StartSessionRequest(BaseModel):
    user_id: str = Field(..., example="user_12345")
    user_info: Dict[str, Any] = Field(
        ..., 
        description="Full user info JSON. This will include userType and other fields."
    )


class StartSessionResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    session_id: str

class EndSessionRequest(BaseModel):
    user_id: str = Field(..., example="user_12345")
    session_id: str = Field(..., example="existing-session-id")

class EndSessionResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    session_id: str
    end_time: datetime

class UserListResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    users: List[str]

class UserLogEntry(BaseModel):
    timestamp: str
    session_id: str
    question: str
    answer: str

class UserLogResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    user_id: str
    logs: List[UserLogEntry]

class Interaction(BaseModel):
    timestamp: datetime
    question: str
    answer: str


class GroupedUserListResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    # Example structure: {"Retailer": ["user1", "user2"], "Distributor": ["user3"], "nousertype": ["userX"]}
    usersByType: Dict[str, List[str]]

class UserInfo(BaseModel):
    userName: str = Field(..., example="john_doe")
    userTypeID: int = Field(..., example=6)
    userType: str = Field(..., example="Retailer")

class UserListSingleResponse(BaseModel):
    statusCode: int = Field(1, description="1 for success")
    message: str
    users: List[UserInfo]


# --------------------- #
#  Updated Session Model
# --------------------- #
class Session(BaseModel):
    session_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    interactions: List[Interaction] = []
    role: str = "merchant"
    user_info: Dict[str, Any] = Field(default_factory=dict)  # <--- Add this line


class LogFilter(BaseModel):
    start_date: Optional[date] = Field(None, description="Start date in YYYY-MM-DD format")
    end_date: Optional[date] = Field(None, description="End date in YYYY-MM-DD format")

# --------------------- #
#      SemanticMatcher  #
# --------------------- #

class SemanticMatcher:
    def __init__(self, faqs_files: Dict[str, str]):
        self.faqs_files = faqs_files
        self.faqs = {}
        self.questions = {}
        self.answers = {}
        self.embeddings = {}
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        # Load spacy only once here
        self.nlp = spacy.load("en_core_web_sm")

        self.load_faqs()

    def load_faqs(self):
        for category, file_path in self.faqs_files.items():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    self.faqs[category] = json.load(f)
                logger.info(f"Loaded FAQs for category '{category}' from {file_path}")
            except FileNotFoundError:
                logger.error(f"FAQs file not found: {file_path}")
                self.faqs[category] = []
            except json.JSONDecodeError as e:
                logger.error(f"Error decoding JSON from {file_path}: {e}")
                self.faqs[category] = []

            self.questions[category] = []
            self.answers[category] = []
            for faq in self.faqs[category]:
                if 'question' in faq:
                    self.questions[category].append(faq['question'])
                    self.answers[category].append(faq['answer'])
                elif 'questions' in faq:
                    for question in faq['questions']:
                        self.questions[category].append(question)
                        self.answers[category].append(faq['answer'])
                else:
                    logger.warning(
                        f"FAQ entry in '{category}' missing 'question' or 'questions' key and will be skipped."
                    )

            if not self.questions[category]:
                logger.warning(f"No valid questions found in '{self.faqs_files[category]}' for category '{category}'.")

            if self.questions[category]:
                self.embeddings[category] = self.model.encode(self.questions[category], convert_to_tensor=False)
                logger.info(f"Computed embeddings for category '{category}'.")
            else:
                self.embeddings[category] = []

    def reload_faqs(self):
        self.load_faqs()

    def get_best_matches(self, user_input: str, categories: List[str], top_k: int = 1, threshold: float = 0.7) -> List[Dict[str, Any]]:
        user_embedding = self.model.encode([user_input], convert_to_tensor=False)
        best_matches = []

        for category in categories:
            embeddings = self.embeddings.get(category)
            if embeddings is None or len(embeddings) == 0:
                logger.debug(f"No embeddings found for category '{category}'. Skipping.")
                continue

            similarities = cosine_similarity(user_embedding, embeddings)[0]
            top_indices = similarities.argsort()[-top_k:][::-1]

            for idx in top_indices:
                if similarities[idx] >= threshold:
                    best_matches.append({
                        'category': category,
                        'question': self.questions[category][idx],
                        'answer': self.answers[category][idx],
                        'score': float(similarities[idx])
                    })

        best_matches = sorted(best_matches, key=lambda x: x['score'], reverse=True)[:top_k]
        logger.debug(f"Best matches: {best_matches}")
        return best_matches

    def get_related_questions(
        self,
        user_input: str,
        categories: List[str],
        exclude_question: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict[str, str]]:
        doc = self.nlp(user_input.lower())

        entities = set([ent.text for ent in doc.ents])
        nouns = set([chunk.text for chunk in doc.noun_chunks])
        keywords = entities.union(nouns)

        generic_words = {
            'what', 'how', 'why', 'where', 'when', 'who', 'which',
            'do', 'does', 'did', 'can', 'could', 'would', 'should'
        }
        keywords = {word for word in keywords if word not in generic_words}

        related = []
        seen_answers = set()

        for category in categories:
            for faq in self.faqs.get(category, []):
                faq_questions = [faq['question']] if 'question' in faq else faq.get('questions', [])
                for question in faq_questions:
                    # Exclusion logic
                    if exclude_question and question.strip().lower() == exclude_question.strip().lower():
                        logger.debug(f"Excluding question: {question}")
                        continue

                    answer = faq.get('answer', "")
                    if answer in seen_answers:
                        continue

                    faq_doc = self.nlp(question.lower())
                    faq_entities = set([ent.text for ent in faq_doc.ents])
                    faq_nouns = set([chunk.text for chunk in faq_doc.noun_chunks])
                    faq_keywords = faq_entities.union(faq_nouns)

                    if keywords.intersection(faq_keywords):
                        related.append({
                            'category': category,
                            'question': question,
                            'answer': answer
                        })
                        seen_answers.add(answer)
                        if len(related) >= top_k:
                            break
                if len(related) >= top_k:
                    break

        logger.debug(f"Related questions after exclusion: {related}")
        return related

# --------------------- #
#      SentimentAnalyzer
# --------------------- #

class SentimentAnalyzer:
    def __init__(self):
        pass

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        if polarity > 0:
            sentiment = "Positive"
        elif polarity < 0:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        sentiment_result = {
            "polarity": polarity,
            "subjectivity": subjectivity,
            "sentiment": sentiment
        }
        logger.debug(f"Sentiment analysis result: {sentiment_result}")
        return sentiment_result

# --------------------- #
#         OllamaLLM     #
# --------------------- #

class OllamaLLM(LLM):
    model_name: str = Field(default="llama3")
    base_url: str = Field(default="http://127.0.0.1:11434/api/generate")
    max_tokens: int = Field(default=150)
    temperature: float = Field(default=0.7)

    def _call(self, prompt: str, stop: Optional[list] = None) -> str:
        try:
            endpoint = f"{self.base_url}/api/generate"
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature
            }
            logger.debug(f"Sending request to Ollama at {endpoint} with payload: {payload}")

            response = requests.post(endpoint, json=payload, stream=True)
            print(response)
            logger.debug(f"Received response: {response.status_code}")

            if response.status_code == 200:
                generated_text = ""
                for line in response.iter_lines():
                    if line:
                        line_data = json.loads(line.decode('utf-8'))
                        logger.debug(f"Received line data: {line_data}")
                        generated_text += line_data.get('response', '')
                        if line_data.get('done', False):
                            break
                logger.info("Successfully retrieved response from Ollama.")
                return generated_text.strip()
            else:
                logger.error(f"Ollama API Error {response.status_code}: {response.text}")
                return "I'm sorry, I'm unable to generate a response at the moment."
        except requests.exceptions.ConnectionError:
            logger.error("Ollama server is not running or not accessible.")
            return "I'm sorry, I'm unable to connect to the AI service right now."
        except Exception as e:
            logger.exception(f"Unexpected error while contacting Ollama: {e}")
            return "An unexpected error occurred while generating the response."

    @property
    def _llm_type(self):
        return "ollama"

    def invoke(self, prompt: str) -> str:
        return self._call(prompt)

# --------------------- #
#   Initialize Services #
# --------------------- #

SESSION_DIR = "user_sessions"

if not os.path.exists(SESSION_DIR):
    os.makedirs(SESSION_DIR)

matcher = SemanticMatcher(faqs_files={
    "admin": "data/faqs_admin.json",
    "merchant": "data/faqs_merchant.json"
})

sentiment_analyzer = SentimentAnalyzer()
ollama_llm = OllamaLLM(
    model_name='llama3.2',
    base_url='http://localhost:11434',
    max_tokens=150,
    temperature=0.7
)

def reload_matcher():
    global matcher
    matcher = SemanticMatcher(faqs_files={
        "admin": "data/faqs_admin.json",
        "merchant": "data/faqs_merchant.json"
    })

# --------------------- #
#         Routers       #
# --------------------- #

chat_router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)

stream_chat_router = APIRouter(
    prefix="/chat-stream",
    tags=["Chat Stream"]
)

faq_router = APIRouter(
    prefix="/faqs",
    tags=["FAQ Management"]
)

sessions_router = APIRouter(
    prefix="/sessions",
    tags=["Session Management"]
)

admin_router = APIRouter(
    prefix="/admin",
    tags=["Admin"]
)

def save_faqs_to_file(category):
    file_path = f"data/faqs_{category}.json"
    faqs_list = matcher.faqs[category]
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(faqs_list, f, ensure_ascii=False, indent=4)

# --------------------- #
#      Exception Handlers
# --------------------- #

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=OperationErrorResponse(
            statusCode=0,
            message=exc.detail
        ).dict()
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    error_details = "; ".join([f"{err['loc'][-1]}: {err['msg']}" for err in exc.errors()])
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=OperationErrorResponse(
            statusCode=0,
            message=f"Validation error: {error_details}"
        ).dict()
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=OperationErrorResponse(
            statusCode=0,
            message="Internal Server Error"
        ).dict()
    )

# --------------------- #
#      Session Management
# --------------------- #

def generate_session_id() -> str:
    return str(uuid.uuid4())

def load_user_sessions(user_id: str) -> List[Session]:
    user_file = os.path.join(SESSION_DIR, f"user_{user_id}.json")
    lock = FileLock(user_file + ".lock")
    with lock:
        if not os.path.exists(user_file):
            return []
        with open(user_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Convert each session dict to a Session model (with default role if missing)
            sessions = []
            for session_data in data:
                if "role" not in session_data:
                    session_data["role"] = "merchant"  # or "admin" if you prefer
                sessions.append(Session(**session_data))
            return sessions

def save_user_sessions(user_id: str, sessions: List[Session]) -> None:
    user_file = os.path.join(SESSION_DIR, f"user_{user_id}.json")
    lock = FileLock(user_file + ".lock")
    with lock:
        # Convert sessions to dict for JSON
        data = []
        for s in sessions:
            data.append(s.dict())
        with open(user_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, default=str, indent=4)

# ---------- UPDATED: Start New Session with Role ---------- #
def start_new_session(user_id: str, role: str) -> Session:
    sessions = load_user_sessions(user_id)

    # End any existing active session
    active_sessions = [s for s in sessions if s.end_time is None]
    for active_session in active_sessions:
        active_session.end_time = datetime.now(ZoneInfo('Asia/Kolkata'))
        logger.info(f"Ended previous session {active_session.session_id} for user {user_id}.")

    # Create a new session with the provided role
    new_session = Session(
        session_id=generate_session_id(),
        start_time=datetime.now(ZoneInfo('Asia/Kolkata')),
        interactions=[],
        role=role  # store the role who created this session
    )
    sessions.append(new_session)
    save_user_sessions(user_id, sessions)
    logger.info(f"Started new session {new_session.session_id} for user {user_id} with role '{role}'.")
    return new_session

def end_session(user_id: str, session_id: str) -> Optional[Session]:
    sessions = load_user_sessions(user_id)
    for session in sessions:
        if session.session_id == session_id and session.end_time is None:
            session.end_time = datetime.now(ZoneInfo('Asia/Kolkata'))
            save_user_sessions(user_id, sessions)
            return session
    return None

def append_interaction(user_id: str, session_id: str, question: str, answer: str) -> bool:
    try:
        logger.debug(f"Attempting to append interaction for user_id: {user_id}, session_id: {session_id}")
        sessions = load_user_sessions(user_id)
        for session in sessions:
            if session.session_id == session_id and session.end_time is None:
                interaction = Interaction(
                    timestamp=datetime.now(ZoneInfo('Asia/Kolkata')),
                    question=question,
                    answer=answer
                )
                session.interactions.append(interaction)
                save_user_sessions(user_id, sessions)
                logger.debug(f"Successfully appended interaction to session_id: {session_id}")
                return True
        logger.error(f"No active session found for user_id: {user_id}, session_id: {session_id}")
        return False
    except Exception as e:
        logger.exception(f"Failed to append interaction: {e}")
        return False

def log_interaction(
    user_id: str,
    session_id: str,
    question: str,
    answer: str,
    user_type: Optional[str] = None,
    user_name: Optional[str] = None  # <-- new
) -> None:
    log_dir = "user_interactions"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    user_file = os.path.join(log_dir, f"user_{user_id}.json")
    lock = FileLock(user_file + ".lock")

    interaction = {
        "timestamp":datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(),
        "session_id": session_id,
        "question": question,
        "answer": answer,
        "user_type": user_type,     # <-- store user type
        "user_name": user_name      # <-- store user name
    }

    with lock:
        if os.path.exists(user_file):
            with open(user_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = []

        data.append(interaction)

        with open(user_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)



@sessions_router.post("/start", response_model=StartSessionResponse)
def start_session_endpoint(request: StartSessionRequest, api_role: str = Depends(get_api_key)):
    user_id = request.user_id
    new_session = start_new_session(user_id, api_role)

    # --- Extract desired fields ---
    extracted_info = {}
    extracted_info["userName"] = request.user_info.get("userName", user_id)
    extracted_info["userType"] = request.user_info.get("userType", "nousertype")
    extracted_info["userTypeID"] = request.user_info.get("userTypeID", 0)

    # Ensure userName is not empty:
    if not extracted_info["userName"]:
        extracted_info["userName"] = user_id

    new_session.user_info = extracted_info

    # Overwrite session data in JSON
    sessions = load_user_sessions(user_id)
    for s in sessions:
        if s.session_id == new_session.session_id:
            s.user_info = extracted_info
            break
    save_user_sessions(user_id, sessions)

    return StartSessionResponse(
        statusCode=1,
        message="Session started successfully. userName, userType, and userTypeID are stored.",
        session_id=new_session.session_id
    )



@sessions_router.post("/end", response_model=EndSessionResponse, status_code=status.HTTP_200_OK)
def end_session_endpoint(request: EndSessionRequest, api_role: str = Depends(get_api_key)):
    user_id = request.user_id
    session_id = request.session_id
    ended_session = end_session(user_id, session_id)
    if not ended_session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found or already ended."
        )
    return EndSessionResponse(
        statusCode=1,
        message="Session ended successfully.",
        session_id=session_id,
        end_time=ended_session.end_time
    )

# --------------------- #
#      FAQ Management
# --------------------- #

def is_duplicate_question(category: str, question: str) -> bool:
    """
    Check if the question already exists in the specified category.
    """
    existing_questions = matcher.questions.get(category, [])
    return question.strip().lower() in (q.strip().lower() for q in existing_questions)

def find_duplicate_questions(category: str, questions: List[str]) -> List[str]:
    """
    Find and return a list of duplicate questions within a category.
    """
    existing_questions = matcher.questions.get(category, [])
    existing_set = set(q.strip().lower() for q in existing_questions)
    duplicates = [q for q in questions if q.strip().lower() in existing_set]
    return duplicates




@faq_router.get("/", response_model=FAQListResponse)
def get_faqs(api_role: str = Depends(get_api_key), category: Optional[str] = None):
    if category and api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this category."
        )

    categories = ["admin", "merchant"] if api_role == "admin" else ["merchant"]

    if category:
        if category not in categories:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Category not found or access denied."
            )
        categories = [category]

    faqs_response = []
    for cat in categories:
        faqs = matcher.faqs.get(cat, [])
        for idx, faq in enumerate(faqs, start=1):
            if 'question' in faq:
                question_text = faq['question']
            elif 'questions' in faq and len(faq['questions']) > 0:
                question_text = faq['questions'][0]
            else:
                logger.warning(f"No question data found in FAQ entry at category '{cat}', index {idx}")
                continue

            answer_text = faq.get('answer', "No answer provided")

            faqs_response.append(FAQResponse(
                id=idx,
                category=cat,
                question=question_text,
                answer=answer_text
            ))

    return FAQListResponse(
        statusCode=1,
        message="FAQs retrieved successfully.",
        faqs=faqs_response
    )

@faq_router.post("/", response_model=OperationSuccessResponse, status_code=status.HTTP_201_CREATED)
def create_faq(entry: FAQCreateWithCategory, api_role: str = Depends(get_api_key)):
    if api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins can create FAQs."
        )

    # Determine target categories
    if entry.category == CategoryEnum.both:
        target_categories = ["admin", "merchant"]
    else:
        target_categories = [entry.category.value]

    # Collect duplicate questions
    duplicates = []
    for category in target_categories:
        if is_duplicate_question(category, entry.question):
            duplicates.append(category)

    if duplicates:
        duplicate_categories = ', '.join(duplicates)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Duplicate question detected in category(ies): {duplicate_categories}."
        )

    # If no duplicates, proceed to add the FAQ
    for category in target_categories:
        if category not in matcher.faqs:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid category: {category}."
            )

        faqs = matcher.faqs.get(category, [])
        new_faq = {
            "question": entry.question,
            "answer": entry.answer
        }
        faqs.append(new_faq)
        matcher.faqs[category] = faqs

        matcher.questions[category].append(entry.question)
        matcher.answers[category].append(entry.answer)
        matcher.embeddings[category] = matcher.model.encode(matcher.questions[category], convert_to_tensor=False)

        save_faqs_to_file(category)

    # Reload FAQs after creation
    reload_matcher()

    return OperationSuccessResponse(
        message="FAQ created successfully.",
        id=len(matcher.questions[target_categories[0]])  # ID based on first category
    )


@faq_router.put("/{faq_id}", response_model=OperationSuccessResponse)
def update_faq(faq_id: int, entry: FAQUpdateWithCategory, api_role: str = Depends(get_api_key)):
    if api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins can update FAQs."
        )

    if not entry.category or entry.category.value not in matcher.faqs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or missing category."
        )

    category = entry.category.value if entry.category else None
    faqs = matcher.faqs.get(category, [])
    if faq_id < 1 or faq_id > len(faqs):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="FAQ not found."
        )

    if entry.question:
        faqs[faq_id - 1]['question'] = entry.question
        matcher.questions[category][faq_id - 1] = entry.question

    if entry.answer:
        faqs[faq_id - 1]['answer'] = entry.answer
        matcher.answers[category][faq_id - 1] = entry.answer

    if entry.question:
        matcher.embeddings[category] = matcher.model.encode(
            matcher.questions[category],
            convert_to_tensor=False
        )

    save_faqs_to_file(category)
    reload_matcher()

    return OperationSuccessResponse(
        message="FAQ updated successfully.",
        id=faq_id
    )

@faq_router.delete("/{category}/{faq_id}", response_model=OperationSuccessResponse, status_code=status.HTTP_200_OK)
def delete_faq(category: str, faq_id: int, api_role: str = Depends(get_api_key)):
    if api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins can delete FAQs."
        )

    if category not in matcher.faqs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid category."
        )

    faqs = matcher.faqs.get(category, [])
    if faq_id < 1 or faq_id > len(faqs):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="FAQ not found."
        )

    faqs.pop(faq_id - 1)
    matcher.faqs[category] = faqs
    matcher.questions[category].pop(faq_id - 1)
    matcher.answers[category].pop(faq_id - 1)

    if matcher.questions[category]:
        matcher.embeddings[category] = matcher.model.encode(matcher.questions[category], convert_to_tensor=False)
    else:
        matcher.embeddings[category] = []

    save_faqs_to_file(category)
    reload_matcher()

    return OperationSuccessResponse(
        message="FAQ deleted successfully.",
        id=faq_id
    )


# --------------------- #
#      Bulk Upload Endpoint
# --------------------- #

def append_excel_to_faq_json(
    excel_file_data, 
    existing_json_path: str
) -> List[Dict]:
    """
    Reads Excel file data (in-memory), converts to JSON records,
    and appends them to an existing JSON file. Returns the updated list.
    """

    # Read the Excel file from an in-memory stream:
    try:
        df = pd.read_excel(excel_file_data)
    except Exception as e:
        raise ValueError(f"Error reading Excel file: {e}")

    # We expect columns like 'question' and 'answer' in the Excel
    if not all(col in df.columns for col in ['question', 'answer']):
        raise ValueError("Excel file must contain 'question' and 'answer' columns.")

    new_data = df.to_dict(orient='records')

    # Load existing JSON data (if file doesn't exist, start with an empty list)
    if os.path.exists(existing_json_path):
        try:
            with open(existing_json_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                if not isinstance(existing_data, list):
                    raise ValueError("Existing JSON file must contain a list of FAQs.")
        except json.JSONDecodeError as e:
            raise ValueError(f"Error decoding JSON from {existing_json_path}: {e}")
        except Exception as e:
            raise ValueError(f"Error reading JSON file {existing_json_path}: {e}")
    else:
        existing_data = []

    # Append new records
    existing_data.extend(new_data)

    # Write the combined data back to the same JSON file
    try:
        with open(existing_json_path, 'w', encoding='utf-8') as f:
            json.dump(existing_data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        raise ValueError(f"Error writing JSON file {existing_json_path}: {e}")

    return existing_data

@faq_router.post("/bulk-upload-excel", response_model=BulkOperation, status_code=status.HTTP_201_CREATED)
async def bulk_upload_excel_for_faq(
    category: CategoryEnum = Form(...),      # Accept category as a form field
    file: UploadFile = File(...),            # Accept file upload
    api_role: str = Depends(get_api_key)
):
    """
    Upload an Excel file containing FAQs (with 'question' and 'answer' columns).
    Append to the existing FAQs for the chosen category or for both categories.
    Only accessible by admins.
    """
    if api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins can bulk upload FAQs."
        )

    # Determine target categories: admin, merchant, or both
    if category == CategoryEnum.both:
        target_categories = ["admin", "merchant"]
    else:
        target_categories = [category.value]

    # Read the entire file content once to allow multiple reads
    try:
        file_contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {e}"
        )

    # List to keep track of processed categories
    processed_categories = []
    duplicate_entries = {}  # Dictionary to store duplicates per category

    # Iterate over each category and process
    for cat in target_categories:
        if cat not in matcher.faqs_files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or unsupported category '{cat}'."
            )

        existing_json_path = matcher.faqs_files[cat]

        # Create a fresh BytesIO stream for this iteration
        excel_file_data_for_this_round = BytesIO(file_contents)

        try:
            # Read the Excel file using pandas
            df = pd.read_excel(excel_file_data_for_this_round)

            # We expect columns like 'question' and 'answer' in the Excel
            if not all(col in df.columns for col in ['question', 'answer']):
                raise ValueError("Excel file must contain 'question' and 'answer' columns.")

            new_faqs = df.to_dict(orient='records')

            # Separate duplicates from unique FAQs
            questions = [faq['question'] for faq in new_faqs]
            duplicates = find_duplicate_questions(cat, questions)
            unique_faqs = [faq for faq in new_faqs if faq['question'].strip().lower() not in (q.strip().lower() for q in duplicates)]

            if duplicates:
                duplicate_entries[cat] = duplicates

            # Append unique FAQs
            faqs = matcher.faqs.get(cat, [])
            for faq in unique_faqs:
                faqs.append({
                    "question": faq['question'],
                    "answer": faq['answer']
                })
                matcher.questions[cat].append(faq['question'])
                matcher.answers[cat].append(faq['answer'])

            matcher.faqs[cat] = faqs
            matcher.embeddings[cat] = matcher.model.encode(matcher.questions[cat], convert_to_tensor=False)

            save_faqs_to_file(cat)
            processed_categories.append(cat)

        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"An error occurred while processing category '{cat}': {e}"
            )

    # After updating JSON files for each category, reload the matcher
    reload_matcher()

    # Prepare the response message
    message_parts = [f"Bulk FAQ entries added successfully for categories '{', '.join(processed_categories)}'."]
    if duplicate_entries:
        for cat, duplicates in duplicate_entries.items():
            message_parts.append(f"Skipped {len(duplicates)} duplicate(s) in category '{cat}': {', '.join(duplicates)}.")

    return BulkOperation(
        statusCode=1,
        message=' '.join(message_parts),
        role=api_role,
        category=', '.join(processed_categories)  # Return categories as a comma-separated string
    )


# --------------------- #
#         Chat
# --------------------- #

async def stream_text_in_word_chunks(request: Request, text: str, content_streamed_ref: dict):
    tokens = re.findall(r'\S+|\n', text)
    i = 0
    total_tokens = len(tokens)

    while i < total_tokens:
        if await request.is_disconnected():
            return

        if tokens[i] == '\n':
            yield f"data:[NEWLINE]\n\n"
            content_streamed_ref['value'] = True
            i += 1
            await asyncio.sleep(0.3)
            continue

        remaining_tokens = total_tokens - i
        chunk_size = min(max(3, remaining_tokens), 6)

        chunk_words = []
        while i < total_tokens and tokens[i] != '\n' and len(chunk_words) < chunk_size:
            chunk_words.append(tokens[i])
            i += 1

        if chunk_words:
            chunk = ' '.join(chunk_words).strip()
            yield f"data:{chunk}\n\n"
            content_streamed_ref['value'] = True
            await asyncio.sleep(0.3)

@stream_chat_router.get("/", summary="Stream AI Chatbot Responses Incrementally")
async def chat_stream(
    user_input: str,
    request: Request,
    user_id: str,
    session_id: str = Query(..., description="Session ID is mandatory"),
    api_role: str = Depends(get_api_key)
):
    if not user_input.strip():
        raise HTTPException(status_code=400, detail="User input cannot be empty.")

    async def event_generator() -> AsyncGenerator[str, None]:
        content_streamed = {'value': False}
        try:
            # ---------------------
            # Validate Session
            # ---------------------
            sessions = load_user_sessions(user_id)
            active_session = next((s for s in sessions if s.session_id == session_id and s.end_time is None), None)
            if not active_session:
                yield "data:[ERROR]: Session not found or already ended.\n\n"
                return

            # ---------------------
            # Check Role Consistency
            # ---------------------
            if active_session.role != api_role:
                mismatch_msg = "INVALID SESSION ID."
                yield f"data:{mismatch_msg}\n\n"
                yield "data:[END]\n\n"
                return

            logger.info(
                f"Streaming response for user input: {user_input}, "
                f"user_id: {user_id}, session_id: {session_id}, role: {api_role}"
            )

            # ---------------------
            # Sentiment Analysis
            # ---------------------
            sentiment = sentiment_analyzer.analyze_sentiment(user_input)
            logger.debug(f"Sentiment Analysis: {sentiment}")

            # ---------------------
            # FAQ Matching
            # ---------------------
            accessible_categories = ["admin", "merchant"] if api_role == "admin" else ["merchant"]
            all_categories = ["admin", "merchant"]

            all_matches = matcher.get_best_matches(
                user_input=user_input,
                categories=all_categories,
                top_k=1,
                threshold=0.7
            )
            logger.debug(f"All matches found: {all_matches}")

            matches = matcher.get_best_matches(
                user_input=user_input,
                categories=accessible_categories,
                top_k=1,
                threshold=0.7
            )
            logger.debug(f"Accessible matches found: {matches}")

            answer_text = ""

            # Merchant asked an admin-only question
            if api_role == "merchant" and not matches and any(m['category'] == 'admin' for m in all_matches):
                answer_text = (
                    "I'm sorry, but it seems admin privileges are needed "
                    "to proceed with this question. Please try something else."
                )
                yield f"data:{answer_text}\n\n"
                yield "data:[END]\n\n"

            else:
                best_match_question = None
                if matches:
                    # FAQ-based answer (send in one piece)
                    best_match = matches[0]
                    answer_text = best_match['answer']
                    best_match_question = best_match['question']

                    logger.info(f"FAQ-based answer found. Sending in one piece: {answer_text}")
                    
                    yield f"data:{answer_text}\n\n"
                    content_streamed['value'] = True

                else:
                    # Fallback to LLM, streamed
                    logger.info("No matches found. Falling back to Ollama.")
                    # yield f"data:[AI]\n\n"
                    ai_mode_announced = False
                    async with httpx.AsyncClient() as client:
                        payload = {
                            "model": ollama_llm.model_name,
                            "prompt": user_input,
                            "max_tokens": ollama_llm.max_tokens,
                            "temperature": ollama_llm.temperature
                        }
                        headers = {'Content-Type': 'application/json'}
                        await asyncio.sleep(0.3)
                        try:
                            async with client.stream(
                                "POST",
                                f"{ollama_llm.base_url}/api/generate",
                                json=payload,
                                headers=headers,
                                timeout=60.0
                            ) as response:
                                if response.status_code != 200:
                                    error_body = (await response.aread()).decode("utf-8", errors="replace")
                                    logger.error(f"Ollama API Error {response.status_code}: {error_body}")
                                    answer_text = (
                                        "I'm unable to reach the AI service right now. "
                                        "Please try again shortly or ask a more specific FAQ question."
                                    )
                                    async for wchunk in stream_text_in_word_chunks(request, answer_text, content_streamed):
                                        yield wchunk
                                else:
                                    buffer = ''
                                    sentence_end_regex = re.compile(r'([.!?]\s)')
                                    ollama_response_completed = False
                                    answer_chunks = []

                                    async for line in response.aiter_lines():
                                        if await request.is_disconnected():
                                            logger.debug("Client disconnected during streaming.")
                                            return
                                        if not line:
                                            continue

                                        try:
                                            line_data = json.loads(line)
                                            if line_data.get("error"):
                                                logger.error(f"Ollama stream error: {line_data['error']}")
                                                answer_text = (
                                                    "The AI service returned an internal error while streaming. "
                                                    "Please try again in a moment."
                                                )
                                                async for wchunk in stream_text_in_word_chunks(request, answer_text, content_streamed):
                                                    yield wchunk
                                                break

                                            text = line_data.get('response', '')
                                            done = line_data.get('done', False)

                                            if text:
                                                if not ai_mode_announced:
                                                    yield f"data:[AI]\n\n"
                                                    ai_mode_announced = True
                                                buffer += text
                                                answer_chunks.append(text)

                                                sentences = []
                                                while True:
                                                    match = sentence_end_regex.search(buffer)
                                                    if match:
                                                        end_idx = match.end()
                                                        sentence = buffer[:end_idx]
                                                        buffer = buffer[end_idx:]
                                                        sentences.append(sentence)
                                                    else:
                                                        break
                                                for sentence in sentences:
                                                    sentence_parts = sentence.split('\n')
                                                    for part in sentence_parts:
                                                        if part.strip() == '':
                                                            yield f"data:[NEWLINE]\n\n"
                                                            await asyncio.sleep(0.3)
                                                        else:
                                                            async for wchunk in stream_text_in_word_chunks(
                                                                request,
                                                                part,
                                                                content_streamed
                                                            ):
                                                                yield wchunk

                                                if len(buffer) > 1000:
                                                    buffer = buffer[-500:]

                                            if done:
                                                if buffer.strip():
                                                    sentence_parts = buffer.strip().split('\n')
                                                    for part in sentence_parts:
                                                        if part.strip() == '':
                                                            yield f"data:[NEWLINE]\n\n"
                                                            await asyncio.sleep(0.3)
                                                        else:
                                                            async for wchunk in stream_text_in_word_chunks(
                                                                request,
                                                                part,
                                                                content_streamed
                                                            ):
                                                                yield wchunk
                                                buffer = ''
                                                ollama_response_completed = True
                                                break
                                        except json.JSONDecodeError:
                                            pass

                                    answer_text = ''.join(answer_chunks).strip()
                                    if not ollama_response_completed and not content_streamed['value']:
                                        content_streamed['value'] = True

                        except httpx.RequestError as e:
                            logger.error(f"HTTPX RequestError: {e}")
                            answer_text = (
                                "I'm unable to connect to the AI service right now. "
                                "Please make sure Ollama is running on localhost:11434 and try again."
                            )
                            async for wchunk in stream_text_in_word_chunks(request, answer_text, content_streamed):
                                yield wchunk

                # ----- RELATED QUESTIONS -----
                if matches:
                    related_qs = matcher.get_related_questions(
                        user_input=user_input,
                        categories=accessible_categories,
                        exclude_question=best_match_question,
                        top_k=5
                    )
                else:
                    related_qs = matcher.get_related_questions(
                        user_input=user_input,
                        categories=accessible_categories,
                        top_k=5
                    )

                if content_streamed['value']:
                    if related_qs:
                        yield "data:[RELATED_QUESTIONS_START]\n\n"
                        for related in related_qs:
                            if await request.is_disconnected():
                                logger.debug("Client disconnected during streaming.")
                                return
                            related_data = json.dumps({
                                'question': related['question'],
                                'answer': related['answer']
                            })
                            yield f"data:{related_data}\n\n"
                            await asyncio.sleep(0.1)
                        yield "data:[RELATED_QUESTIONS_END]\n\n"
                    else:
                        logger.info("No related questions found.")
                else:
                    if not content_streamed['value']:
                        yield "data:I'm sorry, I couldn't find an answer to your question.\n\n"
                        content_streamed['value'] = True

                # ----- Log Interaction -----
                if answer_text:
                    #
                    # <<<<<<<<<<<<<<<<<< NEW LINE >>>>>>>>>>>>>>>>>>>>
                    #
                    user_type = active_session.user_info.get("userType", None)
                    log_interaction(user_id, session_id, user_input, answer_text, user_type=user_type)

                yield "data:[END]\n\n"

        except Exception as e:
            logger.exception(f"Error in event_generator: {e}")
            yield f"data:[ERROR]: {str(e)}\n\n"

    return EventSourceResponse(event_generator(), media_type="text/event-stream")

# --------------------- #
#        Root Endpoint  #
# --------------------- #

@app.get("/")
def read_root():
    return {"statusCode": 1, "message": "Chat Bot API Working"}

# --------------------- #
#        Admin Router
# --------------------- #

@admin_router.get("/users", response_model=UserListSingleResponse)
def list_users(
    api_role: str = Depends(get_api_key),
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD format"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD format")
):
    """
    Returns a list of users who have at least one log entry in the range [start_date, end_date].
    If neither start_date nor end_date is provided, no filtering by date is performed,
    but we still hide any users who have zero logs overall.
    """
    if api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this resource."
        )

    session_dir = "user_sessions"
    if not os.path.exists(session_dir):
        # If there are no session files at all, return an empty list.
        return UserListSingleResponse(
            statusCode=1,
            message="No users found.",
            users=[]
        )

    users_list = []

    # We'll check each user_*.json in user_sessions to get basic user info
    for filename in os.listdir(session_dir):
        if not (filename.startswith("user_") and filename.endswith(".json")):
            continue

        user_id = filename.replace("user_", "").replace(".json", "")
        sessions = load_user_sessions(user_id)

        # Skip if the user has no sessions
        if not sessions:
            continue

        # --- Retrieve the userName, userType, userTypeID from the latest session ---
        latest_session = sessions[-1]
        user_name = latest_session.user_info.get("userName", user_id)
        user_type = latest_session.user_info.get("userType", "nousertype")
        user_type_id = latest_session.user_info.get("userTypeID", 0)

        if not user_name:
            user_name = user_id

        # --- Now see if there are any logs in user_interactions within [start_date, end_date] ---
        log_file_path = os.path.join("user_interactions", f"user_{user_id}.json")
        if not os.path.exists(log_file_path):
            # This user has no logs at all => skip
            continue

        # Read logs and check if any fall into the requested date range
        try:
            with open(log_file_path, "r", encoding="utf-8") as f:
                logs_data = json.load(f)
        except Exception as e:
            # If there's an error reading logs (invalid JSON, etc.), skip
            logger.error(f"Error reading log file {log_file_path}: {e}")
            continue

        has_log_in_range = False
        for entry in logs_data:
            try:
                entry_timestamp = datetime.fromisoformat(entry["timestamp"])
            except ValueError:
                # Malformed timestamp => ignore
                continue

            entry_date = entry_timestamp.date()

            # If start_date is provided, skip entries before it
            if start_date and entry_date < start_date:
                continue
            # If end_date is provided, skip entries after it
            if end_date and entry_date > end_date:
                continue

            # If we get here, the entry is in-range
            has_log_in_range = True
            break

        if has_log_in_range:
            # The user has at least one log in the specified range
            users_list.append(UserInfo(
                userName=user_name,
                userType=user_type,
                userTypeID=user_type_id
            ))

    if not users_list:
        return UserListSingleResponse(
            statusCode=0,
            message="No users found with logs in the specified date range.",
            users=[]
        )

    return UserListSingleResponse(
        statusCode=1,
        message="Users retrieved successfully.",
        users=users_list
    )

@admin_router.get("/users/{user_id}/logs", response_model=UserLogResponse)
def get_user_logs(
    user_id: str,
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD format"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD format"),
    api_role: str = Depends(get_api_key)
):
    """
    Returns logs for a specific user between start_date and end_date.
    If no logs are found, returns statusCode=0 and "No logs found."
    """
    if api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this resource."
        )

    log_file_path = os.path.join("user_interactions", f"user_{user_id}.json")

    # If there's no log file at all for this user
    if not os.path.exists(log_file_path):
        return UserLogResponse(
            statusCode=0,
            message="No logs found.",
            user_id=user_id,
            logs=[]
        )

    # Load logs from file
    try:
        with open(log_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON format in file: {log_file_path}")
        return UserLogResponse(
            statusCode=0,
            message="No logs found.",
            user_id=user_id,
            logs=[]
        )
    except Exception as e:
        logger.error(f"Error reading file {log_file_path}: {e}")
        return UserLogResponse(
            statusCode=0,
            message="No logs found.",
            user_id=user_id,
            logs=[]
        )

    filtered_logs = []
    for entry in data:
        # Validate the timestamp format
        try:
            entry_timestamp = datetime.fromisoformat(entry["timestamp"])
        except ValueError:
            logger.error(f"Invalid timestamp in entry: {entry}")
            continue

        entry_date = entry_timestamp.date()

        # Filter by start_date and end_date if provided
        if start_date and entry_date < start_date:
            continue
        if end_date and entry_date > end_date:
            continue

        # Convert to Pydantic model to ensure consistency
        try:
            log_entry = UserLogEntry(**entry)
            filtered_logs.append(log_entry)
        except Exception as e:
            logger.error(f"Error parsing log entry: {e}")
            continue

    # --------------- NEW CHECK ---------------
    # If no logs are found after filtering, return statusCode=0
    if not filtered_logs:
        return UserLogResponse(
            statusCode=0,
            message="No logs found.",
            user_id=user_id,
            logs=[]
        )

    # Otherwise, return the logs with statusCode=1
    return UserLogResponse(
        statusCode=1,
        message="User logs retrieved successfully.",
        user_id=user_id,
        logs=filtered_logs
    )

@admin_router.get("/logs", response_model=UserLogResponse)
def get_all_users_logs(date: Optional[str] = None, api_role: str = Depends(get_api_key)):
    if api_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this resource."
        )

    log_dir = "user_interactions"
    if not os.path.exists(log_dir):
        return UserLogResponse(
            statusCode=1,
            message="No logs found.",
            user_id="all",
            logs=[]
        )

    filter_date = None
    if date:
        try:
            filter_date = datetime.fromisoformat(date).date()
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid date format. Use YYYY-MM-DD."
            )

    all_logs = []
    for fname in os.listdir(log_dir):
        if fname.startswith("user_") and fname.endswith(".json"):
            user_file = os.path.join(log_dir, fname)
            with open(user_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for entry in data:
                entry_timestamp = datetime.fromisoformat(entry['timestamp'])
                if filter_date is None or entry_timestamp.date() == filter_date:
                    all_logs.append(UserLogEntry(**entry))
    return UserLogResponse(
        statusCode=1,
        message="All user logs retrieved successfully.",
        user_id="all",
        logs=all_logs
    )


# --------------------- #
#    Include Routers
# --------------------- #
app.include_router(stream_chat_router)
app.include_router(faq_router)
app.include_router(sessions_router)
app.include_router(admin_router)
