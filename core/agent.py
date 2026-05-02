"""
Main Agent Loop
Implements the Plan → Execute → Reflect → Store cycle with self-correction.
Orchestrates memory, planning, routing, and tool execution.
"""

import asyncio
import json
import re
import time
from typing import Dict, List, Optional, Any, AsyncGenerator, Callable
from datetime import datetime

from config import settings
from core.memory import MemoryManager
from core.planner import Planner
from core.router import ToolRouter


class Agent:
    """
    Main AI Agent that orchestrates the complete agent loop.
    
    Flow:
    1. Receive user input (Arabic or English)
    2. Build context from all memory tiers
    3. Create execution plan
    4. Route to appropriate tool
    5. Execute with timeout
    6. Reflect on outcome
    7. Retry with 3x3 strategy:
       - 3 attempts per approach with exponential backoff
       - 3 different approaches before giving up
       - After 9 total attempts: escalate to human with full context report
    8. Store results in memory
    9. Return response
    """

    def __init__(self):
        self.memory = MemoryManager()
        self.planner = Planner()
        self.router = ToolRouter()
        self._llm_client = None
        self._initialized = False
        self._running = False
        self._stream_callbacks: List[Callable] = []

    async def initialize(self, llm_client: Any = None):
        """Initialize the agent with all subsystems."""
        if self._initialized:
            return

        self._llm_client = llm_client
        self.planner.llm_client = llm_client

        # Initialize memory systems
        await self.memory.initialize()

        self._initialized = True

    def register_tools(self, tools: Dict[str, Any]):
        """Register tools with the router."""
        for name, tool_instance in tools.items():
            if hasattr(tool_instance, 'name') and hasattr(tool_instance, 'description'):
                self.router.register_tool(
                    name=tool_instance.name,
                    instance=tool_instance,
                    description=tool_instance.description,
                    capabilities=getattr(tool_instance, 'capabilities', []),
                    input_schema=getattr(tool_instance, 'input_schema', {}),
                )

    def on_stream(self, callback: Callable):
        """Register a streaming callback for real-time output."""
        self._stream_callbacks.append(callback)

    async def _stream(self, event: str, data: Any):
        """Send streaming event to all registered callbacks."""
        message = {"event": event, "data": data, "timestamp": datetime.utcnow().isoformat()}
        for callback in self._stream_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(message)
                else:
                    callback(message)
            except Exception:
                pass

    async def process(
        self,
        user_input: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process a user input through the complete agent loop.
        
        Args:
            user_input: The user's request (Arabic or English)
            session_id: Optional session identifier
            
        Returns:
            Dict with final result, metadata, and execution trace
        """
        if not self._initialized:
            return {
                "success": False,
                "response": "Agent not initialized. Call initialize() first.",
                "error": "Not initialized",
            }

        self._running = True
        start_time = time.time()
        retry_count = 0
        execution_trace = []

        try:
            # Step 1: Store user input in memory
            await self._stream("thinking", "Processing your request...")
            await self.memory.store_conversation("user", user_input)

            # Step 2: Build context from all memory tiers
            await self._stream("thinking", "Retrieving relevant context...")
            context = await self.memory.get_context_for_llm(user_input)

            # Step 3: Store task in episodic memory
            task_id = await self.memory.episodic.store_task(
                user_input=user_input,
                session_id=session_id or self.memory.short_term.session_id,
            )

            # Step 4: Create execution plan
            await self._stream("thinking", "Creating execution plan...")
            available_tools = self.router.get_available_tools()
            plan = await self.planner.create_plan(user_input, context, available_tools)

            await self._stream("plan", plan)

            # Step 5: Execute plan with 3x3 retry strategy
            # 3 attempts per approach × 3 approaches = 9 max, then escalate
            result = None
            error = None
            approach_count = 0
            attempts_this_approach = 0
            escalation_report = None

            while retry_count <= settings.MAX_RETRIES:
                await self._stream(
                    "executing",
                    {
                        "retry": retry_count,
                        "approach": approach_count + 1,
                        "attempt_in_approach": attempts_this_approach + 1,
                        "plan": plan,
                    },
                )

                # Apply exponential backoff between retries
                if retry_count > 0:
                    backoff = min(2 ** attempts_this_approach, 30)  # 1s, 2s, 4s, 8s... max 30s
                    await self._stream("thinking", f"Waiting {backoff}s before retry (attempt {attempts_this_approach + 1}/3, approach {approach_count + 1}/3)...")
                    await asyncio.sleep(backoff)

                # Execute each step in the plan
                steps = plan.get("steps", [])
                step_results = []

                for step in steps:
                    tool_name = step.get("tool", "")
                    tool_input = step.get("input", "")

                    # Find the best tool if not specified
                    if not tool_name or tool_name not in self.router.get_available_tools():
                        tool_name = await self.router.find_tool_for_task(str(tool_input))
                        if not tool_name:
                            tool_name = "shell"

                    # Normalize tool input based on tool type
                    normalized_input = self._normalize_tool_input(tool_name, tool_input)

                    await self._stream(
                        "step",
                        {
                            "step": step.get("step", 1),
                            "tool": tool_name,
                            "input": str(tool_input)[:200],
                            "approach": approach_count + 1,
                            "attempt": attempts_this_approach + 1,
                        },
                    )

                    # Execute via router
                    step_result = await self.router.route_and_execute(
                        tool_name=tool_name,
                        tool_input=normalized_input,
                        timeout=settings.SHELL_TIMEOUT,
                    )

                    step_results.append(step_result)

                    # Determine actual tool success (router success + tool internal success)
                    tool_output = step_result.get("output", {})
                    if isinstance(tool_output, dict):
                        actual_success = tool_output.get("success", step_result["success"])
                    else:
                        actual_success = step_result["success"]

                    # Populate execution trace
                    execution_trace.append({
                        "step": step.get("step", 1),
                        "tool": tool_name,
                        "input": str(tool_input)[:200],
                        "output": tool_output,
                        "success": actual_success,
                        "error": step_result.get("error") or (tool_output.get("error") if isinstance(tool_output, dict) else None),
                    })

                    if not actual_success:
                        error = step_result.get("error") or (tool_output.get("error", "Step failed") if isinstance(tool_output, dict) else "Step failed")
                        break

                # Determine overall result using actual tool success
                def _get_actual_success(r):
                    out = r.get("output", {})
                    if isinstance(out, dict):
                        return out.get("success", r["success"])
                    return r["success"]

                all_success = all(_get_actual_success(r) for r in step_results)
                if all_success:
                    result = self._format_success_result(step_results, plan)
                    error = None
                    break
                else:
                    error = step_results[-1].get("error", "Unknown error") if step_results else "No steps executed"

                # Reflect on failure
                reflection = await self.planner.reflect(plan, result, error)
                await self._stream("reflection", reflection)

                # Update task in memory
                await self.memory.episodic.update_task(
                    task_id=task_id,
                    status="failed" if retry_count >= settings.MAX_RETRIES else "retrying",
                    error=error,
                    retry_count=retry_count,
                )

                # Decide whether to retry using 3x3 strategy
                should_retry, correction, action = await self.planner.should_retry(
                    retry_count=retry_count,
                    approach_count=approach_count,
                    attempts_this_approach=attempts_this_approach,
                    reflection=reflection,
                )

                if action == "stop":
                    break

                if action == "escalate":
                    # Build escalation report for human intervention
                    escalation_report = self._build_escalation_report(
                        user_input=user_input,
                        plan=plan,
                        error=error,
                        retry_count=retry_count,
                        approach_count=approach_count,
                        attempts_this_approach=attempts_this_approach,
                        step_results=step_results,
                        reflection=reflection,
                    )
                    await self._stream("escalation", escalation_report)
                    break

                if action == "new_approach":
                    approach_count += 1
                    attempts_this_approach = 0
                    await self._stream("thinking", f"Switching to approach {approach_count + 1}/3...")

                if action == "retry":
                    attempts_this_approach += 1

                # Apply correction
                if correction and correction.get("modified_steps"):
                    plan["steps"] = correction["modified_steps"]
                    await self._stream("correcting", correction)

                retry_count += 1

            # Step 6: Final reflection
            final_reflection = await self.planner.reflect(plan, result, error)
            await self._stream("reflection", final_reflection)

            # Step 7: Store results in memory
            response = self._build_response(result, error, plan)

            await self.memory.store_conversation(
                "assistant",
                response,
                metadata={"task_id": task_id, "success": error is None},
            )

            # Update task status
            await self.memory.episodic.update_task(
                task_id=task_id,
                status="completed" if error is None else "failed",
                tool_used=", ".join(s.get("tool", "") for s in plan.get("steps", [])),
                tool_output=str(result)[:1000] if result else None,
                error=error,
                retry_count=retry_count,
            )

            # Learn from the outcome
            if error is None:
                await self.memory.episodic.learn_behavior(
                    pattern=user_input[:100],
                    action=plan.get("steps", [{}])[0].get("tool", "shell"),
                    success=True,
                )

            execution_time = time.time() - start_time

            await self._stream("complete", {
                "success": error is None,
                "execution_time_ms": int(execution_time * 1000),
                "retries": retry_count,
            })

            return {
                "success": error is None,
                "response": response,
                "task_id": task_id,
                "execution_time_ms": int(execution_time * 1000),
                "retry_count": retry_count,
                "plan": plan,
                "error": error,
                "trace": execution_trace,
            }

        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"Agent error: {str(e)}"

            await self._stream("error", {"error": error_msg})

            return {
                "success": False,
                "response": f"I encountered an error: {str(e)}",
                "task_id": task_id if 'task_id' in dir() else None,
                "execution_time_ms": int(execution_time * 1000),
                "retry_count": retry_count,
                "error": error_msg,
                "trace": execution_trace,
            }
        finally:
            self._running = False

    def _build_escalation_report(
        self,
        user_input: str,
        plan: Dict,
        error: Optional[str],
        retry_count: int,
        approach_count: int,
        attempts_this_approach: int,
        step_results: List[Dict],
        reflection: Dict,
    ) -> Dict:
        """
        Build a comprehensive escalation report when all 3x3 retry attempts fail.
        This report is sent to the human operator with full context.
        """
        return {
            "type": "escalation",
            "severity": "human_intervention_required",
            "summary": f"Agent exhausted all {approach_count + 1} approaches ({retry_count + 1} total attempts) and requires human intervention.",
            "original_request": user_input,
            "attempts_summary": {
                "total_retries": retry_count,
                "approaches_tried": approach_count + 1,
                "max_attempts_per_approach": 3,
                "max_approaches": 3,
                "strategy": "3x3 (3 attempts × 3 approaches = 9 max, then escalate)",
            },
            "last_plan_attempted": {
                "thought": plan.get("thought", ""),
                "steps": plan.get("steps", []),
                "expected_outcome": plan.get("expected_outcome", ""),
            },
            "last_error": error,
            "last_step_results": [
                {
                    "success": r.get("success"),
                    "tool": r.get("tool"),
                    "error": r.get("error"),
                    "output_preview": str(r.get("output", ""))[:300],
                }
                for r in step_results[-3:]  # Last 3 step results
            ],
            "failure_analysis": reflection.get("analysis", "No analysis available"),
            "recommendation": "This task requires manual intervention. Consider:\n"
                              "1. Checking if required resources/services are available\n"
                              "2. Providing more specific instructions\n"
                              "3. Breaking the task into smaller sub-tasks\n"
                              "4. Checking API keys and permissions",
            "timestamp": datetime.utcnow().isoformat(),
        }

    def _format_success_result(self, step_results: List[Dict], plan: Dict) -> str:
        """Format successful results into a readable response."""
        outputs = []
        for i, result in enumerate(step_results):
            # Router returns: {"success": True, "output": <tool_return_dict>, ...}
            # Tool return dict has: stdout, stderr, return_code at top level
            output = result.get("output", {})
            if isinstance(output, dict):
                # The router wraps tool output: output = {"success": True, "output": <actual_result>, "error": None}
                # Unwrap nested output if present
                actual_output = output.get("output", output)
                if isinstance(actual_output, dict):
                    output = actual_output
                
                # Check for title (web tool fetch) - check before content
                title = output.get("title", "")
                if title and isinstance(title, str) and title.strip():
                    outputs.append(f"Title: {title.strip()[:500]}")
                    continue
                # Check for stdout at top level of tool return (shell, code tools)
                stdout = output.get("stdout", "")
                if stdout and isinstance(stdout, str) and stdout.strip():
                    outputs.append(stdout.strip()[:2000])
                    continue
                # Check for content (file tool read)
                content = output.get("content", "")
                if content and isinstance(content, str) and content.strip():
                    outputs.append(content.strip()[:2000])
                    continue
                # Check for results (web tool search)
                results = output.get("results", "")
                if results and isinstance(results, str) and results.strip():
                    outputs.append(results.strip()[:2000])
                    continue
                # Check for message (file tool write)
                message = output.get("message", "")
                if message and isinstance(message, str) and message.strip():
                    outputs.append(message.strip()[:2000])
                    continue
                # Fallback: any non-empty string value
                for key in ["output", "data", "text"]:
                    val = output.get(key)
                    if val and isinstance(val, str) and val.strip():
                        outputs.append(val.strip()[:2000])
                        break
            elif isinstance(output, str) and output.strip():
                outputs.append(output.strip()[:2000])

        # If we have outputs, join them
        if outputs:
            return "\n".join(outputs)

        # Fallback: use plan reasoning or user input as context
        steps = plan.get("steps", [])
        if steps:
            reasoning = steps[0].get("reasoning", "")
            if reasoning:
                return f"Task completed. {reasoning}"
            tool_input = steps[0].get("input", "")
            if tool_input:
                return f"Task completed. Processed: {str(tool_input)[:200]}"

        return "Task completed successfully."


    def _build_response(self, result: Any, error: Optional[str], plan: Dict) -> str:
        """Build the final response string."""
        if error:
            return f"I was unable to complete this task after multiple attempts.\n\nError: {error}\n\nI've tried different approaches but couldn't succeed. Would you like me to try a different method?"

        if result:
            return str(result)

        return "Task completed successfully."

    async def get_status(self) -> Dict:
        """Get agent status and statistics."""
        return {
            "initialized": self._initialized,
            "running": self._running,
            "memory": await self.memory.get_stats(),
            "router": self.router.get_execution_stats(),
            "plans": self.planner.get_plan_summary(),
            "available_tools": self.router.get_available_tools(),
        }

    @staticmethod
    def _extract_content_from_string(input_str: str) -> str:
        """
        Extract file content from natural language file creation instructions.
        Uses multiple strategies to handle various phrasings:
        - Quoted text: write 'Hello World' to file.txt
        - Keyword-based: with content Hello World, containing Hello World
        - Verb-based: write/save/put X to file
        - Colon-based: content: Hello World
        """
        # Strategy 1: Extract text between quotes (single or double)
        # This is the most reliable indicator of actual content
        quoted = re.findall(r'"([^"]*)"', input_str) + re.findall(r"'([^']*)'", input_str)
        if quoted:
            # Filter: skip matches that look like filenames (ending with extension)
            non_file_matches = [
                m for m in quoted 
                if not re.search(r'\.\w{1,5}$', m.strip())
                and len(m.strip()) > 0
            ]
            if non_file_matches:
                return max(non_file_matches, key=len).strip()

        # Strategy 2: Keywords like "with content X", "containing X", "with text X",
        # "that says X", "the text X", "saying X"
        kw_match = re.search(
            r'(?:content|containing|with content|with text|that says|the text|the content|saying)\s+'
            r'["\']?(.+?)["\']?(?:\s*$|\.\s*$|,|\s+(?:to|in|into|on|at)\s+\S+\.\w+)',
            input_str, re.IGNORECASE
        )
        if kw_match:
            content = kw_match.group(1).strip().strip('"').strip("'")
            if content:
                return content

        # Strategy 3: Verb-based "write/save/put/add/echo X to/in/into file Y"
        verb_match = re.search(
            r'(?:write|save|put|add|insert|echo|store|set)\s+["\']?(.+?)["\']?\s+(?:to|in|into|on|at)\s',
            input_str, re.IGNORECASE
        )
        if verb_match:
            candidate = verb_match.group(1).strip().strip('"').strip("'")
            # Make sure it's not just a filename/path (no content chars like spaces)
            if candidate and not re.match(r'^[\w.\-/]+$', candidate):
                return candidate

        # Strategy 4: Content after colon "content: X" or "text: X"
        colon_match = re.search(
            r'(?:content|text|data|value)[:\s]\s*(.+?)(?:\s*$|\.\s*$)',
            input_str, re.IGNORECASE
        )
        if colon_match:
            return colon_match.group(1).strip().strip('"').strip("'")

        return ""

    def _normalize_tool_input(self, tool_name: str, tool_input: Any) -> Any:
        """
        Normalize tool input to the correct format based on tool type.
        Handles cases where the plan provides input as a string but the tool expects a dict.
        """
        if isinstance(tool_input, dict):
            return tool_input

        # Convert string input to dict based on tool type
        input_str = str(tool_input)
        
        if tool_name == "shell":
            return {"command": input_str}
        elif tool_name == "code":
            # Check if it looks like Python code
            if any(kw in input_str for kw in ["print", "for ", "while ", "def ", "import ", "class ", "if ", "try:"]):
                return {"language": "python", "code": input_str}
            return {"language": "python", "code": input_str}
        elif tool_name == "files":
            # Detect write/create operations from string input
            create_keywords = ["create", "write", "make", "new", "أنشئ", "اكتب", "إنشاء"]
            if any(kw in input_str.lower() for kw in create_keywords):
                # Try to extract filename
                filename = "test.txt"
                name_match = re.search(r'(?:called|named)\s+["\']?([^"\'\s]+(?:\.[^"\'\s]+)?)["\']?', input_str, re.IGNORECASE)
                if name_match:
                    filename = name_match.group(1)
                file_match = re.search(r'(\S+\.\w+)', input_str)
                if file_match and not name_match:
                    filename = file_match.group(1)
                
                # Extract content using multi-strategy approach
                content = self._extract_content_from_string(input_str)
                
                return {"operation": "write", "path": filename, "content": content}
            return {"operation": "list", "path": input_str}
        elif tool_name == "web":
            # Extract URL from string if present
            url_match = re.search(r'https?://[^\s]+', input_str)
            if url_match:
                return {"operation": "fetch", "url": url_match.group(0)}
            # Handle "google.com" style URLs without protocol
            domain_match = re.search(r'([a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?)', input_str)
            if domain_match:
                url = domain_match.group(1)
                if not url.startswith("http"):
                    url = "https://" + url
                return {"operation": "fetch", "url": url}
            return {"operation": "fetch", "url": input_str}
        elif tool_name == "n8n":
            return {"workflow": input_str}
        else:
            return {"command": input_str}

    async def clear_context(self):
        """Clear the current conversation context."""
        self.memory.short_term.clear()
        self.planner.plan_history.clear()
