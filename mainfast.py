
import uuid
import logging
from contextlib import asynccontextmanager

from config import validate_config, get_database_url
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from agent.agent import root_agent


# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

APP_NAME = "banking_operations_copilot"




# --------------------------------------------------
# ADK session management
# --------------------------------------------------

DB_URL = get_database_url()

session_service = DatabaseSessionService(
    db_url=DB_URL
)

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service
)

# --------------------------------------------------
# Application startup and shutdown
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Banking Operations Copilot API")

    validate_config()
    logger.info("Configuration validation successful")

    await session_service.prepare_tables()
    logger.info("Persistent session database initialized")

    yield

    logger.info("Shutting down Banking Operations Copilot API")

app = FastAPI(
    title="Enterprise Banking Operations Copilot",
    description="API for the banking operations AI agent",
    version="1.0.0",
    lifespan=lifespan
)
# --------------------------------------------------
# Request schema and validation
# --------------------------------------------------

class ChatRequest(BaseModel):

    user_id: str = Field(
        min_length=1,
        max_length=100
    )

    question: str = Field(
        min_length=1,
        max_length=4000
    )

    session_id: str | None = Field(
        default=None,
        max_length=100
    )

    @field_validator("user_id", "question")
    @classmethod
    def reject_whitespace_only(cls, value):
        value = value.strip()

        if not value:
            raise ValueError(
                "This field cannot contain only whitespace."
            )

        return value


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
async def root():

    return {
        "message": "Banking Operations Copilot API is running"
    }


# --------------------------------------------------
# Liveness endpoint
# --------------------------------------------------

@app.get("/health")
async def health():

    return {
        "status": "healthy"
    }


# --------------------------------------------------
# Readiness endpoint
# --------------------------------------------------

@app.get("/ready")
async def readiness():

    if runner is None or session_service is None:

        logger.error(
            "Application dependencies are not initialized"
        )

        raise HTTPException(
            status_code=503,
            detail="Application is not ready to accept requests."
        )

    return {
        "status": "ready",
        "checks": {
            "adk_runner": "initialized",
            "session_service": "initialized"
        }
    }


# --------------------------------------------------
# Chat endpoint
# --------------------------------------------------

@app.post("/chat")
async def chat(request: ChatRequest):

    # 1. Generate or reuse session ID
    session_id = request.session_id or str(uuid.uuid4())

    # 2. Session lookup and creation
    try:

        existing_session = await session_service.get_session(
            app_name=APP_NAME,
            user_id=request.user_id,
            session_id=session_id
        )

        if existing_session is None:

            await session_service.create_session(
                app_name=APP_NAME,
                user_id=request.user_id,
                session_id=session_id
            )

    except Exception:

        logger.exception("ADK session management failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to initialize your chat session. Please try again."
        )

    # 3. Convert user question into ADK message
    message = types.Content(
        role="user",
        parts=[
            types.Part(text=request.question)
        ]
    )

    # 4. Execute ADK agent
    final_response = ""

    try:

        async for event in runner.run_async(
            user_id=request.user_id,
            session_id=session_id,
            new_message=message
        ):

            # Log ADK tool calls and responses
            if event.content:

                for part in event.content.parts or []:

                    if part.function_call:

                        logger.info(
                            "ADK tool call: %s",
                            part.function_call.name
                        )

                    if part.function_response:

                        logger.info(
                            "ADK tool response: %s",
                            part.function_response.name
                        )

            # Capture final agent response
            if event.is_final_response() and event.content:

                for part in event.content.parts or []:

                    if part.text:
                        final_response += part.text

    except Exception:

        logger.exception("ADK agent execution failed")

        raise HTTPException(
            status_code=500,
            detail="The banking assistant is temporarily unable to process your request."
        )

    # 5. Handle empty agent response
    if not final_response.strip():

        logger.warning(
            "ADK agent returned an empty response"
        )

        final_response = (
            "I couldn't generate a response at this time. "
            "Please try again."
        )

    # 6. Return API response
    return {
        "user_id": request.user_id,
        "session_id": session_id,
        "question": request.question,
        "answer": final_response
    }
    