"""
Tool Router - Routes user intents to the correct tool with validation.
Handles tool discovery, capability matching, and execution dispatch.
"""

import json
import time
from typing import Dict, List, Optional, Any, Callable, Awaitable
from datetime import datetime

from config import settings


class ToolRouter:
    """
    Routes requests to appropriate tools based on intent analysis.
    Maintains registry of available tools and their capabilities.
    """

    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._tool_instances: Dict[str, Any] = {}
        self._execution_history: List[Dict] = []

    def register_tool(
        self,
        name: str,
        instance: Any,
        description: str,
        capabilities: List[str],
        input_schema: Dict,
    ) -> None:
        """Register a tool with the router."""
        self._tools[name] = {
            "name": name,
            "description": description,
            "capabilities": capabilities,
            "input_schema": input_schema,
            "registered_at": datetime.utcnow().isoformat(),
        }
        self._tool_instances[name] = instance

    def get_available_tools(self) -> List[str]:
        """Get list of registered tool names."""
        return list(self._tools.keys())

    def get_tool_info(self, name: str) -> Optional[Dict]:
        """Get information about a specific tool."""
        return self._tools.get(name)

    def get_all_tool_info(self) -> List[Dict]:
        """Get information about all registered tools."""
        return list(self._tools.values())

    async def route_and_execute(
        self,
        tool_name: str,
        tool_input: Any,
        timeout: Optional[int] = None,
    ) -> Dict:
        """
        Route a request to the appropriate tool and execute it.
        Returns standardized result with status, output, and metadata.
        """
        start_time = time.time()

        # Validate tool exists
        if tool_name not in self._tools:
            return self._error_result(
                f"Tool '{tool_name}' not found. Available: {', '.join(self.get_available_tools())}",
                start_time,
            )

        tool_instance = self._tool_instances[tool_name]
        tool_info = self._tools[tool_name]

        # Validate input against schema
        validation_error = self._validate_input(tool_info["input_schema"], tool_input)
        if validation_error:
            return self._error_result(validation_error, start_time)

        try:
            # Execute the tool
            if hasattr(tool_instance, "execute") and callable(tool_instance.execute):
                if timeout:
                    import asyncio
                    result = await asyncio.wait_for(
                        tool_instance.execute(tool_input),
                        timeout=timeout,
                    )
                else:
                    result = await tool_instance.execute(tool_input)
            else:
                result = await tool_instance(tool_input)

            execution_time = time.time() - start_time

            # Record execution
            record = {
                "tool": tool_name,
                "input": str(tool_input)[:200],
                "success": True,
                "execution_time_ms": int(execution_time * 1000),
                "timestamp": datetime.utcnow().isoformat(),
            }
            self._execution_history.append(record)

            return {
                "success": True,
                "output": result,
                "tool": tool_name,
                "execution_time_ms": int(execution_time * 1000),
                "error": None,
            }

        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = str(e)

            record = {
                "tool": tool_name,
                "input": str(tool_input)[:200],
                "success": False,
                "error": error_msg[:500],
                "execution_time_ms": int(execution_time * 1000),
                "timestamp": datetime.utcnow().isoformat(),
            }
            self._execution_history.append(record)

            return {
                "success": False,
                "output": None,
                "tool": tool_name,
                "execution_time_ms": int(execution_time * 1000),
                "error": error_msg,
            }

    def _validate_input(self, schema: Dict, input_data: Any) -> Optional[str]:
        """Validate input against the tool's schema."""
        if not schema:
            return None

        required = schema.get("required", [])
        properties = schema.get("properties", {})

        if isinstance(input_data, dict):
            for field in required:
                if field not in input_data:
                    return f"Missing required field: '{field}'"

            for key, value in input_data.items():
                if key in properties:
                    prop_type = properties[key].get("type", "string")
                    if prop_type == "string" and not isinstance(value, str):
                        return f"Field '{key}' must be a string"
                    elif prop_type == "integer" and not isinstance(value, int):
                        return f"Field '{key}' must be an integer"
                    elif prop_type == "array" and not isinstance(value, list):
                        return f"Field '{key}' must be an array"

        return None

    def _error_result(self, error: str, start_time: float) -> Dict:
        """Create a standardized error result."""
        return {
            "success": False,
            "output": None,
            "tool": None,
            "execution_time_ms": int((time.time() - start_time) * 1000),
            "error": error,
        }

    async def find_tool_for_task(self, task_description: str) -> Optional[str]:
        """
        Use LLM or heuristic to find the best tool for a task.
        Returns the tool name or None.
        """
        task_lower = task_description.lower()

        # Heuristic matching
        tool_keywords = {
            "shell": [
                "run", "execute", "command", "terminal", "bash", "shell",
                "install", "update", "upgrade", "start", "stop", "restart",
                "تشغيل", "أمر", "نفذ", "ثبت",
            ],
            "files": [
                "read", "write", "file", "create file", "edit", "search",
                "find", "list directory", "delete file", "copy", "move",
                "اقرأ", "اكتب", "ملف", "بحث", "أنشئ",
            ],
            "web": [
                "search", "google", "browse", "scrape", "fetch", "download",
                "website", "url", "http", "api", "weather", "news",
                "بحث", "تصفح", "حمل", "موقع",
            ],
            "code": [
                "code", "python", "javascript", "script", "program",
                "calculate", "compute", "transform", "analyze",
                "برنامج", "كود", "احسب", "حلل",
            ],
            "n8n": [
                "workflow", "automation", "n8n", "trigger", "integrate",
                "سير عمل", "أتمتة", "تكامل",
            ],
        }

        scores = {}
        for tool, keywords in tool_keywords.items():
            if tool in self._tools:
                scores[tool] = sum(
                    1 for kw in keywords if kw in task_lower
                )

        if scores:
            best_tool = max(scores, key=scores.get)
            if scores[best_tool] > 0:
                return best_tool

        # Default to shell if available
        if "shell" in self._tools:
            return "shell"

        return None

    def get_execution_stats(self) -> Dict:
        """Get execution statistics."""
        total = len(self._execution_history)
        if total == 0:
            return {"total": 0, "success_rate": 0, "avg_time_ms": 0}

        successes = sum(1 for r in self._execution_history if r["success"])
        avg_time = sum(r["execution_time_ms"] for r in self._execution_history) / total

        return {
            "total": total,
            "success_rate": round(successes / total * 100, 2),
            "avg_time_ms": round(avg_time, 2),
            "by_tool": self._get_stats_by_tool(),
        }

    def _get_stats_by_tool(self) -> Dict:
        """Get execution stats grouped by tool."""
        stats = {}
        for record in self._execution_history:
            tool = record["tool"]
            if tool not in stats:
                stats[tool] = {"calls": 0, "successes": 0, "total_time_ms": 0}
            stats[tool]["calls"] += 1
            if record["success"]:
                stats[tool]["successes"] += 1
            stats[tool]["total_time_ms"] += record["execution_time_ms"]

        for tool in stats:
            s = stats[tool]
            s["success_rate"] = round(s["successes"] / s["calls"] * 100, 2) if s["calls"] > 0 else 0
            s["avg_time_ms"] = round(s["total_time_ms"] / s["calls"], 2) if s["calls"] > 0 else 0

        return stats
