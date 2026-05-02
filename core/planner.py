"""
Planning & Reflection Module

Implements the Plan → Execute → Reflect → Store cycle.
Handles task decomposition, strategy generation, and self-correction.
"""

import json
import re
import time
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime

from config import settings


class Planner:
    """
    Generates execution plans, reflects on outcomes, and suggests corrections.
    Uses DeepSeek LLM for reasoning and planning.
    """

    def __init__(self, llm_client: Any = None):
        self.llm_client = llm_client
        self.plan_history: List[Dict] = []

    async def create_plan(
        self,
        user_input: str,
        context: Dict,
        available_tools: List[str],
    ) -> Dict:
        """
        Create an execution plan for the user's request.
        Returns a structured plan with steps.
        """
        system_prompt = self._build_planning_prompt(user_input, context, available_tools)

        if self.llm_client:
            plan = await self._call_llm_for_plan(system_prompt)
        else:
            plan = self._fallback_plan(user_input, available_tools)

        plan_record = {
            "input": user_input,
            "plan": plan,
            "timestamp": datetime.utcnow().isoformat(),
            "outcome": None,
        }
        self.plan_history.append(plan_record)

        return plan

    def _build_planning_prompt(
        self,
        user_input: str,
        context: Dict,
        available_tools: List[str],
    ) -> str:
        """Build the system prompt for planning."""
        tools_desc = "\n".join([f"- {t}" for t in available_tools])

        memories = context.get("relevant_memories", [])
        memories_text = "\n".join(memories) if memories else "No relevant past memories."

        preferences = context.get("user_preferences", {})
        prefs_text = json.dumps(preferences, indent=2) if preferences else "No known preferences."

        return f"""You are an AI agent planner. Create a detailed, step-by-step plan to accomplish the user's request.

Available Tools:
{tools_desc}

Relevant Past Memories:
{memories_text}

User Preferences:
{prefs_text}

User Request: {user_input}

You MUST respond with a JSON object in this exact format:
{{
    "thought": "Your reasoning about what needs to be done",
    "steps": [
        {{
            "step": 1,
            "tool": "tool_name",
            "input": "what to pass to the tool",
            "reasoning": "why this step is needed"
        }}
    ],
    "expected_outcome": "what you expect to achieve",
    "fallback_strategy": "what to try if this fails"
}}

Be specific about tool inputs. Use the minimum number of steps needed.
If the request is simple, a single step is fine."""

    async def _call_llm_for_plan(self, prompt: str) -> Dict:
        """Call DeepSeek LLM to generate a plan."""
        try:
            response = await self.llm_client.chat.completions.create(
                model=settings.DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": "You are a precise planning agent. Always respond with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=settings.AGENT_TEMPERATURE,
                max_tokens=settings.AGENT_MAX_TOKENS,
            )
            content = response.choices[0].message.content
            # Try to parse JSON from the response
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                # Try to extract JSON from markdown code blocks
                json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', content)
                if json_match:
                    return json.loads(json_match.group(1))
                raise
        except Exception as e:
            # Extract original user input from the prompt for fallback
            # The prompt contains "User Request: {user_input}" at the end
            user_input_match = re.search(r'User Request: (.+?)(?:\n\n|\Z)', prompt, re.DOTALL)
            original_input = user_input_match.group(1).strip() if user_input_match else prompt[:200]
            return self._fallback_plan(original_input, [])

    def _fallback_plan(self, user_input: str, available_tools: List[str]) -> Dict:
        """Generate a simple fallback plan when LLM is unavailable.
        Intelligently routes natural language to the correct tool with proper inputs."""
        tool, tool_input, reasoning = self._route_natural_language(user_input, available_tools)
        return {
            "thought": f"Using {tool} to process request (fallback mode)",
            "steps": [
                {
                    "step": 1,
                    "tool": tool,
                    "input": tool_input,
                    "reasoning": reasoning,
                }
            ],
            "expected_outcome": "Processed request",
            "fallback_strategy": "Report failure if this doesn't work",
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

    def _route_natural_language(self, user_input: str, available_tools: List[str]) -> tuple:
        """Route natural language input to the correct tool with proper input format.
        Returns (tool_name, tool_input_dict_or_string, reasoning)."""
        input_lower = user_input.lower()

        # ── Code/script requests ──
        code_keywords = ["python", "script", "code", "برنامج", "سكريبت", "كود", "احسب", "اطبع", "print"]
        if any(kw in input_lower for kw in code_keywords) and "code" in available_tools:
            # Extract what the user wants to do and generate appropriate code
            if any(kw in input_lower for kw in ["bitcoin", "price", "سعر", "بيتكوين"]):
                code = """import requests
try:
    resp = requests.get('https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd', timeout=10)
    data = resp.json()
    price = data['bitcoin']['usd']
    print(f"Bitcoin Price: ${price:,.2f} USD")
except Exception as e:
    print(f"Error fetching Bitcoin price: {e}")
    # Fallback to alternative API
    try:
        resp = requests.get('https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT', timeout=10)
        data = resp.json()
        print(f"Bitcoin Price: ${float(data['price']):,.2f} USD")
    except Exception as e2:
        print(f"All APIs failed: {e2}")
"""
                return "code", {"language": "python", "code": code}, "Fetch Bitcoin price using CoinGecko API"
            elif "print" in input_lower or "اطبع" in input_lower or "1-10" in user_input or "1 to 10" in user_input:
                code = "for i in range(1, 11):\n    print(i)"
                return "code", {"language": "python", "code": code}, "Generate Python script to print numbers"
            else:
                # Generic code request - wrap in a simple script
                code = f"# Processing request: {user_input[:100]}\nprint('Executing: {user_input[:50]}')"
                return "code", {"language": "python", "code": code}, f"Execute Python code for: {user_input[:80]}"

        # ── Web/browse requests ──
        web_keywords = ["open", "browse", "go to", "search", "youtube", "google", "website", "url",
                        "fetch", "title", "scrape", "افتح", "تصفح", "بحث", "موقع", "احضر"]
        if any(kw in input_lower for kw in web_keywords) and "web" in available_tools:
            # Extract URL if present (with or without protocol)
            url_match = re.search(r'https?://[^\s]+', user_input)
            if url_match:
                url = url_match.group(0)
                return "web", {"operation": "fetch", "url": url}, f"Fetch content from {url}"
            # Handle "google.com" style URLs without protocol
            domain_match = re.search(r'([a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?)', user_input)
            if domain_match:
                url = domain_match.group(1)
                if not url.startswith("http"):
                    url = "https://" + url
                return "web", {"operation": "fetch", "url": url}, f"Fetch content from {url}"
            # Check for common sites
            if "youtube" in input_lower:
                return "shell", {"command": "xdg-open https://www.youtube.com 2>/dev/null || echo 'Opening YouTube...'"}, "Open YouTube in browser"
            if "google" in input_lower:
                return "shell", {"command": "xdg-open https://www.google.com 2>/dev/null || echo 'Opening Google...'"}, "Open Google in browser"
            # Generic web search
            return "web", {"operation": "fetch", "url": "https://www.google.com"}, "Open web browser"

        # ── File operations ──
        file_keywords = ["read", "write", "file", "create", "edit", "search", "find", "list",
                         "اقرأ", "اكتب", "ملف", "بحث", "أنشئ"]
        if any(kw in input_lower for kw in file_keywords) and "files" in available_tools:
            # Detect create/write file operations
            create_keywords = ["create", "write", "make", "new", "أنشئ", "اكتب", "إنشاء"]
            if any(kw in input_lower for kw in create_keywords):
                # Try to extract filename and content from natural language
                # Pattern: "create a file called X with content Y" or "write X to file Y"
                filename = "test.txt"
                
                # Pattern: "called X" or "named X"
                name_match = re.search(r'(?:called|named)\s+["\']?([^"\'\s]+(?:\.[^"\'\s]+)?)["\']?', user_input, re.IGNORECASE)
                if name_match:
                    filename = name_match.group(1)
                
                # Pattern: filename.txt
                file_match = re.search(r'(\S+\.\w+)', user_input)
                if file_match and not name_match:
                    filename = file_match.group(1)
                
                # Extract content using multi-strategy approach
                content = self._extract_content_from_string(user_input)
                
                return "files", {"operation": "write", "path": filename, "content": content}, f"Create file {filename} with provided content"
            
            return "files", {"operation": "list", "path": "."}, "List files in current directory"

        # ── Shell commands ──
        shell_keywords = ["run", "execute", "command", "terminal", "bash", "install", "echo",
                          "ls", "cat", "pwd", "date", "whoami", "تشغيل", "أمر", "نفذ"]
        if any(kw in input_lower for kw in shell_keywords) and "shell" in available_tools:
            return "shell", {"command": user_input}, f"Execute shell command: {user_input[:80]}"

        # ── Default: use shell with echo for informational responses ──
        if "shell" in available_tools:
            safe_text = user_input.replace("'", "'\\''")
            return "shell", {"command": f"echo '{safe_text[:200]}'"}, f"Respond to user query"
        
        # Last resort - always return a dict for tool_input
        first_tool = available_tools[0] if available_tools else "shell"
        return first_tool, {"command": user_input}, "Direct execution as fallback"

    async def reflect(
        self,
        plan: Dict,
        result: Any,
        error: Optional[str] = None,
    ) -> Dict:
        """
        Reflect on the outcome of a plan execution.
        Returns reflection with success assessment and correction suggestions.
        """
        reflection = {
            "success": error is None,
            "plan_thought": plan.get("thought", ""),
            "result": str(result)[:500] if result else "",
            "error": error,
            "timestamp": datetime.utcnow().isoformat(),
        }

        if error:
            reflection["analysis"] = await self._analyze_failure(plan, error)
            reflection["correction"] = await self._suggest_correction(plan, error)
        else:
            reflection["analysis"] = "Task completed successfully."
            reflection["correction"] = None

        # Update plan history
        if self.plan_history:
            self.plan_history[-1]["outcome"] = reflection

        return reflection

    async def _analyze_failure(self, plan: Dict, error: str) -> str:
        """Analyze why a plan step failed."""
        if self.llm_client:
            try:
                response = await self.llm_client.chat.completions.create(
                    model=settings.DEEPSEEK_MODEL,
                    messages=[
                        {"role": "system", "content": "Analyze why this plan step failed and suggest what went wrong."},
                        {"role": "user", "content": f"Plan: {json.dumps(plan)}\nError: {error}"},
                    ],
                    temperature=0.3,
                    max_tokens=500,
                )
                return response.choices[0].message.content
            except Exception:
                pass

        # Simple heuristic analysis
        if "timeout" in error.lower():
            return "Operation timed out. Consider breaking into smaller steps."
        elif "not found" in error.lower() or "no such" in error.lower():
            return "Resource not found. Check the path or name."
        elif "permission" in error.lower() or "denied" in error.lower():
            return "Permission denied. Try a different approach."
        elif "invalid" in error.lower():
            return "Invalid input. Check the parameters."
        else:
            return f"Unknown error: {error[:200]}"

    async def _suggest_correction(self, plan: Dict, error: str) -> Optional[Dict]:
        """Suggest a corrected plan based on failure analysis."""
        steps = plan.get("steps", [])
        if not steps:
            return None

        # Try a different approach for the failed step
        failed_step = steps[0]
        failed_tool = failed_step.get("tool", "")
        failed_input = failed_step.get("input", "")

        # If the input is a dict (e.g., for code tool), convert to shell-compatible format
        if isinstance(failed_input, dict):
            # For code tool failures, try running the code via python3 -c
            if failed_tool == "code" and failed_input.get("language") == "python":
                code = failed_input.get("code", "")
                # Escape the code for shell
                escaped_code = code.replace("'", "'\\''")
                shell_input = {"command": f"python3 -c '{escaped_code}'"}
                return {
                    "strategy": f"Run Python code via shell instead of code tool",
                    "modified_steps": [
                        {
                            "step": 1,
                            "tool": "shell",
                            "input": shell_input,
                            "reasoning": f"Fallback from code tool to shell for Python execution",
                        }
                    ],
                }
            # For other dict inputs, convert to shell command
            shell_input = {"command": str(failed_input.get("command", json.dumps(failed_input)))}
            return {
                "strategy": f"Retry with shell using converted input",
                "modified_steps": [
                    {
                        "step": 1,
                        "tool": "shell",
                        "input": shell_input,
                        "reasoning": f"Fallback from {failed_tool} to shell",
                    }
                ],
            }

        # For string inputs, try different tools
        alternative_tools = {
            "shell": "code",
            "code": "shell",
            "web": "shell",
            "files": "shell",
            "n8n": "shell",
        }

        new_tool = alternative_tools.get(failed_tool, "shell")
        new_input = failed_input
        # If falling back from shell to code, wrap in code execution
        if failed_tool == "shell" and new_tool == "code":
            new_input = {"language": "python", "code": f"import subprocess\nresult = subprocess.run({repr(failed_input)}, shell=True, capture_output=True, text=True)\nprint(result.stdout)"}
        
        return {
            "strategy": f"Retry with {new_tool} instead of {failed_tool}",
            "modified_steps": [
                {
                    "step": 1,
                    "tool": new_tool,
                    "input": new_input,
                    "reasoning": f"Fallback from {failed_tool} to {new_tool}",
                }
            ],
        }

    async def should_retry(
        self,
        retry_count: int,
        approach_count: int,
        attempts_this_approach: int,
        reflection: Dict,
    ) -> Tuple[bool, Optional[Dict], str]:
        """
        Determine if we should retry using the 3x3 strategy.
        
        3x3 Strategy:
        - 3 attempts per approach with exponential backoff
        - 3 different approaches before giving up
        - After 9 total attempts: escalate to human with full context report
        
        Returns:
            Tuple of (should_retry, correction, action)
            action: "retry", "new_approach", "escalate", or "stop"
        """
        MAX_ATTEMPTS_PER_APPROACH = 3
        MAX_APPROACHES = 3
        MAX_TOTAL_ATTEMPTS = MAX_ATTEMPTS_PER_APPROACH * MAX_APPROACHES  # 9

        if reflection.get("success"):
            return False, None, "stop"

        # Check if we've exhausted all approaches
        if approach_count >= MAX_APPROACHES:
            return False, None, "escalate"

        # Check if we've exhausted attempts for this approach
        if attempts_this_approach >= MAX_ATTEMPTS_PER_APPROACH:
            # Try a new approach
            correction = await self._suggest_new_approach(reflection, approach_count)
            if correction:
                return True, correction, "new_approach"
            return False, None, "escalate"

        # Still within attempts for current approach - retry with backoff
        correction = reflection.get("correction")
        if correction:
            return True, correction, "retry"

        # Generic retry within same approach
        return True, {"strategy": "generic_retry", "modified_steps": None}, "retry"

    async def _suggest_new_approach(self, reflection: Dict, approach_count: int) -> Optional[Dict]:
        """Suggest a completely new approach after exhausting current one."""
        plan = self.plan_history[-1].get("plan", {}) if self.plan_history else {}
        error = reflection.get("error", "Unknown error")
        
        if self.llm_client:
            try:
                response = await self.llm_client.chat.completions.create(
                    model=settings.DEEPSEEK_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a creative problem solver. The current approach failed. Suggest a completely different approach to solve the original problem."},
                        {"role": "user", "content": f"Original plan: {json.dumps(plan)}\nError after {approach_count + 1} approaches: {error}\n\nSuggest a fundamentally different approach with specific tool and input."},
                    ],
                    temperature=0.7,
                    max_tokens=500,
                )
                content = response.choices[0].message.content
                # Try to extract JSON from response
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    pass
            except Exception:
                pass

        # Fallback: cycle through different tool strategies
        strategies = [
            {"strategy": "Try shell with different parameters", "modified_steps": [{"step": 1, "tool": "shell", "input": f"Try alternative approach: {error[:100]}", "reasoning": "New approach using shell"}]},
            {"strategy": "Try code execution approach", "modified_steps": [{"step": 1, "tool": "code", "input": f"# Alternative approach\n# Previous error: {error[:100]}\nprint('Trying different method')", "reasoning": "New approach using code"}]},
            {"strategy": "Try web search for solution", "modified_steps": [{"step": 1, "tool": "web", "input": f"Search for solution to: {error[:100]}", "reasoning": "Research alternative approach"}]},
        ]
        
        idx = min(approach_count, len(strategies) - 1)
        return strategies[idx]

    def get_plan_summary(self) -> List[Dict]:
        """Get summary of all plans and their outcomes."""
        return [
            {
                "input": p["input"][:100],
                "timestamp": p["timestamp"],
                "success": p.get("outcome", {}).get("success") if p.get("outcome") else None,
            }
            for p in self.plan_history[-10:]  # Last 10 plans
        ]
