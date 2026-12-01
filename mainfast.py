
import uuid

from fastapi import FastAPI
from pydantic import BaseModel

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent.agent import root_agent


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

APP_NAME = "banking_operations_copilot"

app = FastAPI(
    title="Enterprise Banking Operations Copilot",
    description="API for the banking operations AI agent",
    version="1.0.0"
)


# --------------------------------------------------
# ADK session management
# --------------------------------------------------

session_service = InMemorySessionService()

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service
)


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class ChatRequest(BaseModel):
    user_id: str
    question: str
    session_id: str | None = None


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
async def root():
    return {
        "message": "Banking Operations Copilot API is running"
    }


# --------------------------------------------------
# Health check endpoint
# --------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# Chat endpoint
# --------------------------------------------------

@app.post("/chat")
async def chat(request: ChatRequest):

    # Generate or reuse session ID
    session_id = request.session_id or str(uuid.uuid4())

    # Check whether session already exists
    existing_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=request.user_id,
        session_id=session_id
    )

    # Create session if it doesn't exist
    if existing_session is None:
        await session_service.create_session(
            app_name=APP_NAME,
            user_id=request.user_id,
            session_id=session_id
        )

    # Convert user question into ADK message
    message = types.Content(
        role="user",
        parts=[
            types.Part(text=request.question)
        ]
    )

    # --------------------------------------------------
    # Execute ADK agent
    # --------------------------------------------------

    final_response = ""

    async for event in runner.run_async(
        user_id=request.user_id,
        session_id=session_id,
        new_message=message
    ):

        # Log ADK tool calls and responses
        if event.content:

            for part in event.content.parts or []:

                if part.function_call:
                    print(
                        f"[ADK TOOL CALL] {part.function_call.name}",
                        flush=True
                    )

                if part.function_response:
                    print(
                        f"[ADK TOOL RESPONSE] {part.function_response.name}",
                        flush=True
                    )

        # Capture final agent response
        if event.is_final_response() and event.content:

            for part in event.content.parts or []:

                if part.text:
                    final_response += part.text

    # --------------------------------------------------
    # Return API response
    # --------------------------------------------------

    return {
        "user_id": request.user_id,
        "session_id": session_id,
        "question": request.question,
        "answer": final_response
    }
