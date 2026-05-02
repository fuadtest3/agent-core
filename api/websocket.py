"""
WebSocket Handler
Real-time bidirectional communication for streaming agent responses.
"""

import json
import asyncio
from typing import Dict, Any, Optional
from datetime import datetime

from fastapi import WebSocket, WebSocketDisconnect, status

from config import settings


class ConnectionManager:
    """Manages WebSocket connections and message broadcasting."""

    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self._connection_counter = 0

    async def connect(self, websocket: WebSocket) -> str:
        """Accept a new WebSocket connection and return a connection ID."""
        await websocket.accept()
        self._connection_counter += 1
        connection_id = f"conn_{self._connection_counter}_{datetime.utcnow().timestamp()}"
        self.active_connections[connection_id] = websocket
        return connection_id

    def disconnect(self, connection_id: str):
        """Remove a WebSocket connection."""
        self.active_connections.pop(connection_id, None)

    async def send_message(self, connection_id: str, message: Dict):
        """Send a JSON message to a specific connection."""
        websocket = self.active_connections.get(connection_id)
        if websocket:
            try:
                await websocket.send_json(message)
            except Exception:
                self.disconnect(connection_id)

    async def broadcast(self, message: Dict):
        """Broadcast a message to all active connections."""
        disconnected = []
        for conn_id, websocket in self.active_connections.items():
            try:
                await websocket.send_json(message)
            except Exception:
                disconnected.append(conn_id)

        for conn_id in disconnected:
            self.disconnect(conn_id)

    async def send_stream_event(
        self,
        connection_id: str,
        event: str,
        data: Any,
    ):
        """Send a streaming event to a connection."""
        await self.send_message(connection_id, {
            "event": event,
            "data": data,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def get_connection_count(self) -> int:
        """Get the number of active connections."""
        return len(self.active_connections)


class WebSocketHandler:
    """
    Handles WebSocket connections for real-time agent interaction.
    Manages authentication, message routing, and streaming.
    """

    def __init__(self, agent: Any, connection_manager: ConnectionManager):
        self.agent = agent
        self.manager = connection_manager
        self._auth_tokens: Dict[str, str] = {}

    def set_auth_token(self, connection_id: str, token: str):
        """Set authentication token for a connection."""
        self._auth_tokens[connection_id] = token

    def verify_auth(self, connection_id: str) -> bool:
        """Verify if a connection is authenticated."""
        token = self._auth_tokens.get(connection_id)
        return token == settings.API_KEY

    async def handle_connection(self, websocket: WebSocket):
        """
        Handle a WebSocket connection lifecycle.
        Authenticates, processes messages, and streams responses.
        """
        connection_id = await self.manager.connect(websocket)

        try:
            # Send welcome message
            await self.manager.send_message(connection_id, {
                "event": "connected",
                "data": {
                    "connection_id": connection_id,
                    "message": "Connected to Agent Core. Send 'auth' event with your API key to authenticate.",
                },
                "timestamp": datetime.utcnow().isoformat(),
            })

            authenticated = False

            while True:
                # Receive message
                data = await websocket.receive_text()

                try:
                    message = json.loads(data)
                except json.JSONDecodeError:
                    await self.manager.send_message(connection_id, {
                        "event": "error",
                        "data": {"error": "Invalid JSON"},
                    })
                    continue

                event = message.get("event", "")
                payload = message.get("data", {})

                # Handle authentication
                if event == "auth":
                    token = payload.get("token", "")
                    if token == settings.API_KEY:
                        authenticated = True
                        self.set_auth_token(connection_id, token)
                        await self.manager.send_message(connection_id, {
                            "event": "authenticated",
                            "data": {"message": "Authentication successful"},
                        })
                    else:
                        await self.manager.send_message(connection_id, {
                            "event": "error",
                            "data": {"error": "Invalid API key"},
                        })
                    continue

                # Require authentication for other events
                if not authenticated:
                    await self.manager.send_message(connection_id, {
                        "event": "error",
                        "data": {"error": "Authentication required. Send auth event first."},
                    })
                    continue

                # Handle agent events
                if event == "message":
                    # Process user message through agent
                    user_input = payload.get("content", "")
                    if not user_input:
                        await self.manager.send_message(connection_id, {
                            "event": "error",
                            "data": {"error": "Empty message"},
                        })
                        continue

                    # Register streaming callback for this connection
                    async def stream_callback(msg: Dict):
                        await self.manager.send_message(connection_id, msg)

                    self.agent.on_stream(stream_callback)

                    # Process the message
                    try:
                        result = await self.agent.process(
                            user_input=user_input,
                            session_id=connection_id,
                        )

                        # Send final result
                        await self.manager.send_message(connection_id, {
                            "event": "result",
                            "data": result,
                        })
                    except Exception as e:
                        await self.manager.send_message(connection_id, {
                            "event": "error",
                            "data": {"error": str(e)},
                        })

                elif event == "ping":
                    await self.manager.send_message(connection_id, {
                        "event": "pong",
                        "data": {"timestamp": datetime.utcnow().isoformat()},
                    })

                elif event == "clear":
                    await self.agent.clear_context()
                    await self.manager.send_message(connection_id, {
                        "event": "cleared",
                        "data": {"message": "Conversation context cleared"},
                    })

                elif event == "status":
                    status = await self.agent.get_status()
                    await self.manager.send_message(connection_id, {
                        "event": "status",
                        "data": status,
                    })

        except WebSocketDisconnect:
            pass
        except Exception as e:
            try:
                await self.manager.send_message(connection_id, {
                    "event": "error",
                    "data": {"error": f"Connection error: {str(e)}"},
                })
            except Exception:
                pass
        finally:
            self.manager.disconnect(connection_id)
