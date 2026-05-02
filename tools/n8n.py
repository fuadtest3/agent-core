"""
n8n Workflow Trigger Tool
Triggers n8n workflows via webhook API with payload support.
"""

import json
from typing import Dict, List, Optional, Any

import httpx

from config import settings


class N8nTool:
    """
    Triggers n8n workflows via webhook API.
    Supports passing payload data and receiving workflow results.
    """

    def __init__(self):
        self.name = "n8n"
        self.description = "Trigger n8n workflows via webhook API"
        self.capabilities = [
            "trigger_workflow",
            "run_automation",
            "webhook_call",
        ]
        self.input_schema = {
            "type": "object",
            "properties": {
                "workflow": {
                    "type": "string",
                    "description": "Workflow name or webhook path",
                },
                "payload": {
                    "type": "object",
                    "description": "Data to send to the workflow",
                    "default": {},
                },
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "DELETE"],
                    "description": "HTTP method",
                    "default": "POST",
                },
                "webhook_url": {
                    "type": "string",
                    "description": "Override webhook URL (optional)",
                },
            },
            "required": ["workflow"],
        }
        self._client = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            headers = {"Content-Type": "application/json"}
            if settings.N8N_API_KEY:
                headers["X-API-Key"] = settings.N8N_API_KEY
            self._client = httpx.AsyncClient(
                timeout=30,
                headers=headers,
            )
        return self._client

    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Trigger an n8n workflow.
        
        Args:
            input_data: Dict with workflow name, payload, method
            
        Returns:
            Dict with workflow execution results
        """
        workflow = input_data.get("workflow", "")
        payload = input_data.get("payload", {})
        method = input_data.get("method", "POST").upper()
        webhook_url = input_data.get("webhook_url", "")

        if not workflow and not webhook_url:
            return {
                "success": False,
                "error": "Either 'workflow' name or 'webhook_url' is required",
                "output": None,
            }

        # Build webhook URL
        if not webhook_url:
            if settings.N8N_WEBHOOK_URL:
                base_url = settings.N8N_WEBHOOK_URL.rstrip("/")
                webhook_url = f"{base_url}/{workflow.lstrip('/')}"
            else:
                return {
                    "success": False,
                    "error": "n8n webhook URL not configured. Set N8N_WEBHOOK_URL in .env",
                    "output": None,
                }

        client = await self._get_client()

        try:
            # Make the request
            if method == "GET":
                response = await client.get(webhook_url, params=payload)
            elif method == "POST":
                response = await client.post(webhook_url, json=payload)
            elif method == "PUT":
                response = await client.put(webhook_url, json=payload)
            elif method == "DELETE":
                response = await client.delete(webhook_url)
            else:
                return {
                    "success": False,
                    "error": f"Unsupported method: {method}",
                    "output": None,
                }

            # Parse response
            try:
                response_data = response.json()
            except (json.JSONDecodeError, ValueError):
                response_data = response.text

            return {
                "success": response.is_success,
                "output": {
                    "status_code": response.status_code,
                    "data": response_data,
                    "headers": dict(response.headers),
                },
                "error": response.text if not response.is_success else None,
            }

        except httpx.TimeoutException:
            return {
                "success": False,
                "error": "n8n workflow timed out",
                "output": None,
            }
        except httpx.RequestError as e:
            return {
                "success": False,
                "error": f"n8n request failed: {str(e)}",
                "output": None,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"n8n error: {str(e)}",
                "output": None,
            }

    async def close(self):
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
