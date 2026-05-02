"""
FastAPI Backend Server
REST API endpoints and WebSocket for real-time agent interaction.
"""

import json
import logging
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Header, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import settings
from core.agent import Agent
from core.memory import MemoryManager
from tools.shell import ShellTool
from tools.files import FileTool
from tools.web import WebTool
from tools.code import CodeTool
from tools.n8n import N8nTool
from api.websocket import ConnectionManager, WebSocketHandler

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agent-core")


# ── Global State ──

agent: Agent = None
connection_manager: ConnectionManager = None
ws_handler: WebSocketHandler = None


# ── Pydantic Models ──

class MessageRequest(BaseModel):
    content: str
    session_id: Optional[str] = None


class MessageResponse(BaseModel):
    success: bool
    response: str
    task_id: Optional[str] = None
    execution_time_ms: Optional[int] = None
    retry_count: Optional[int] = None
    error: Optional[str] = None


class StatusResponse(BaseModel):
    initialized: bool
    running: bool
    memory: Dict
    router: Dict
    available_tools: List[str]


class FeedbackRequest(BaseModel):
    task_id: str
    rating: int
    comment: Optional[str] = None


# ── Auth Dependency ──

async def verify_api_key(x_api_key: str = Header(None, alias="X-API-Key")):
    """Verify API key from header."""
    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="API key required. Set X-API-Key header.",
        )
    if x_api_key != settings.API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key.",
        )
    return x_api_key


# ── App Initialization ──

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize and cleanup agent."""
    global agent, connection_manager, ws_handler

    logger.info(f"Starting {settings.APP_NAME} v{settings.VERSION}")

    # Initialize agent
    agent = Agent()

    # Initialize LLM client if API key is configured
    llm_client = None
    if settings.DEEPSEEK_API_KEY:
        try:
            from openai import AsyncOpenAI
            llm_client = AsyncOpenAI(
                api_key=settings.DEEPSEEK_API_KEY,
                base_url=settings.DEEPSEEK_BASE_URL,
            )
            logger.info("DeepSeek LLM client initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize LLM client: {e}")

    await agent.initialize(llm_client=llm_client)

    # Register tools
    tools = {
        "shell": ShellTool(),
        "files": FileTool(),
        "web": WebTool(),
        "code": CodeTool(),
        "n8n": N8nTool(),
    }
    agent.register_tools(tools)
    logger.info(f"Registered {len(tools)} tools: {', '.join(tools.keys())}")

    # Initialize WebSocket handler
    connection_manager = ConnectionManager()
    ws_handler = WebSocketHandler(agent, connection_manager)

    logger.info(f"{settings.APP_NAME} started successfully")
    yield

    # Cleanup
    logger.info("Shutting down...")
    for tool in tools.values():
        if hasattr(tool, "close"):
            try:
                await tool.close()
            except Exception:
                pass


# ── Create FastAPI App ──

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="Production-Grade AI Agent Core with memory, planning, and tool execution",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST Endpoints ──

@app.get("/", tags=["System"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": settings.APP_NAME,
        "version": settings.VERSION,
        "status": "running",
        "docs": "/docs",
        "websocket": "/ws",
    }


@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "agent_initialized": agent._initialized if agent else False,
        "websocket_connections": connection_manager.get_connection_count() if connection_manager else 0,
    }


@app.post("/message", response_model=MessageResponse, tags=["Agent"])
async def send_message(
    request: MessageRequest,
    api_key: str = Depends(verify_api_key),
):
    """
    Send a message to the agent and get a response.
    
    For real-time streaming, use the WebSocket endpoint instead.
    """
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Message content cannot be empty")

    logger.info(f"Processing message: {request.content[:100]}...")

    result = await agent.process(
        user_input=request.content,
        session_id=request.session_id,
    )

    return MessageResponse(
        success=result["success"],
        response=result["response"],
        task_id=result.get("task_id"),
        execution_time_ms=result.get("execution_time_ms"),
        retry_count=result.get("retry_count"),
        error=result.get("error"),
    )


@app.post("/message/stream", tags=["Agent"])
async def send_message_stream(
    request: MessageRequest,
    api_key: str = Depends(verify_api_key),
):
    """
    Send a message and get streaming response via Server-Sent Events.
    """
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    from fastapi.responses import StreamingResponse

    async def event_stream():
        events = []

        async def collect_events(msg: Dict):
            events.append(msg)

        agent.on_stream(collect_events)

        # Process in background
        import asyncio
        task = asyncio.create_task(
            agent.process(
                user_input=request.content,
                session_id=request.session_id,
            )
        )

        # Stream events as they come
        last_count = 0
        while not task.done() or last_count < len(events):
            while last_count < len(events):
                event = events[last_count]
                last_count += 1
                yield f"data: {json.dumps(event)}\n\n"
            await asyncio.sleep(0.05)

        # Send final result
        result = task.result()
        yield f"data: {json.dumps({'event': 'complete', 'data': result})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/history", tags=["Memory"])
async def get_history(
    limit: int = Query(20, ge=1, le=100),
    status: Optional[str] = Query(None),
    api_key: str = Depends(verify_api_key),
):
    """Get task execution history."""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    history = await agent.memory.episodic.get_task_history(
        limit=limit,
        status=status,
    )
    return {"history": history, "count": len(history)}


@app.get("/memory/search", tags=["Memory"])
async def search_memory(
    query: str = Query(..., min_length=1),
    n_results: int = Query(5, ge=1, le=20),
    api_key: str = Depends(verify_api_key),
):
    """Search long-term memory for relevant information."""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    results = await agent.memory.long_term.search(
        query=query,
        n_results=n_results,
    )
    return {"query": query, "results": results, "count": len(results)}


@app.get("/preferences", tags=["Memory"])
async def get_preferences(
    api_key: str = Depends(verify_api_key),
):
    """Get all stored user preferences."""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    preferences = await agent.memory.episodic.get_all_preferences()
    return {"preferences": preferences}


@app.post("/feedback", tags=["Memory"])
async def submit_feedback(
    request: FeedbackRequest,
    api_key: str = Depends(verify_api_key),
):
    """Submit feedback for a task execution."""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    if request.rating < 1 or request.rating > 5:
        raise HTTPException(status_code=400, detail="Rating must be between 1 and 5")

    success = await agent.memory.episodic.store_feedback(
        task_id=request.task_id,
        rating=request.rating,
        comment=request.comment,
    )

    if success:
        return {"message": "Feedback submitted successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to store feedback")


@app.get("/tools", tags=["Tools"])
async def list_tools(
    api_key: str = Depends(verify_api_key),
):
    """List all available tools and their capabilities."""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    tools = agent.router.get_all_tool_info()
    return {"tools": tools, "count": len(tools)}


@app.get("/status", response_model=StatusResponse, tags=["System"])
async def get_status(
    api_key: str = Depends(verify_api_key),
):
    """Get agent status and statistics."""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    status_data = await agent.get_status()
    return StatusResponse(
        initialized=status_data["initialized"],
        running=status_data["running"],
        memory=status_data["memory"],
        router=status_data["router"],
        available_tools=status_data["available_tools"],
    )


@app.post("/clear", tags=["Memory"])
async def clear_context(
    api_key: str = Depends(verify_api_key),
):
    """Clear the current conversation context."""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    await agent.clear_context()
    return {"message": "Conversation context cleared"}


# ── WebSocket Endpoint ──

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time agent interaction."""
    if ws_handler:
        await ws_handler.handle_connection(websocket)
    else:
        await websocket.close(code=1011, reason="Agent not initialized")


# ── Main Entry Point ──

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
