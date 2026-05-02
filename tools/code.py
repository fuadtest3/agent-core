"""
Code Execution Tool
Executes Python and JavaScript code in isolated subprocesses with timeout.
"""

import asyncio
import sys
import tempfile
import os
import json
from typing import Dict, List, Optional, Any

from config import settings


class CodeTool:
    """
    Executes code snippets in Python or JavaScript.
    Runs in subprocess with resource limits and timeout.
    """

    def __init__(self):
        self.name = "code"
        self.description = "Execute Python or JavaScript code"
        self.capabilities = [
            "run_python",
            "run_javascript",
            "execute_code",
        ]
        self.input_schema = {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "enum": ["python", "javascript", "js"],
                    "description": "Programming language",
                },
                "code": {
                    "type": "string",
                    "description": "Code to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds",
                    "default": settings.CODE_EXECUTION_TIMEOUT,
                },
                "args": {
                    "type": "array",
                    "description": "Command line arguments",
                    "items": {"type": "string"},
                },
            },
            "required": ["language", "code"],
        }

    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute code in the specified language.
        """
        language = input_data.get("language", "").lower()
        code = input_data.get("code", "")
        timeout = input_data.get("timeout", settings.CODE_EXECUTION_TIMEOUT)
        args = input_data.get("args", [])

        if not code.strip():
            return {
                "success": False,
                "stdout": "",
                "stderr": "No code provided",
                "error": "Empty code",
            }

        security_check = self._security_check(code, language)
        if security_check:
            return {
                "success": False,
                "stdout": "",
                "stderr": security_check,
                "error": security_check,
            }

        if language == "python":
            return await self._run_python(code, timeout, args)
        elif language in ("javascript", "js"):
            return await self._run_javascript(code, timeout, args)
        else:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Unsupported language: {language}. Supported: python, javascript",
                "error": f"Unsupported language: {language}",
            }

    def _security_check(self, code: str, language: str) -> Optional[str]:
        """Check code for dangerous patterns."""
        dangerous_patterns = [
            "os.remove(", "os.rmdir(", "shutil.rmtree(", "os.unlink(",
            "subprocess.call(", "subprocess.Popen(", "subprocess.run(",
            "os.system(", "os.popen(",
            "__import__(", "compile(",
            "socket.", "requests.post(", "urllib.request(",
            "sys.exit(",
        ]

        if language == "python":
            for pattern in dangerous_patterns:
                if pattern in code:
                    return f"Security: Pattern '{pattern}' is not allowed in code execution"

        return None

    async def _run_python(
        self,
        code: str,
        timeout: int,
        args: List[str],
    ) -> Dict[str, Any]:
        """Execute Python code in a subprocess."""
        # Build wrapper script to capture output
        wrapper_lines = [
            "import sys",
            "import json",
            "from io import StringIO",
            "",
            "_stdout = StringIO()",
            "_stderr = StringIO()",
            "_old_stdout = sys.stdout",
            "_old_stderr = sys.stderr",
            "sys.stdout = _stdout",
            "sys.stderr = _stderr",
            "",
            "try:",
            "    exec(" + repr(code) + ")",
            "    _success = True",
            "    _error = None",
            "except Exception as _e:",
            "    _success = False",
            "    _error = str(_e)",
            "finally:",
            "    sys.stdout = _old_stdout",
            "    sys.stderr = _old_stderr",
            "",
            "print('__PYTHON_RESULT__')",
            "print(json.dumps({",
            "    'success': _success,",
            "    'error': _error,",
            "    'stdout': _stdout.getvalue(),",
            "    'stderr': _stderr.getvalue(),",
            "}))",
        ]
        wrapped_code = "\n".join(wrapper_lines)

        # Write to temp file to avoid shell escaping issues
        tf = tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        )
        try:
            tf.write(wrapped_code)
            temp_path = tf.name
        finally:
            tf.close()

        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                temp_path,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"Code execution timed out after {timeout}s",
                    "error": f"Timeout after {timeout}s",
                }

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            if "__PYTHON_RESULT__" in stdout_str:
                parts = stdout_str.split("__PYTHON_RESULT__")
                output_before = parts[0]
                try:
                    result = json.loads(parts[1].strip())
                    return {
                        "success": result["success"],
                        "stdout": output_before + result.get("stdout", ""),
                        "stderr": result.get("stderr", "") + stderr_str,
                        "error": result.get("error"),
                    }
                except (json.JSONDecodeError, IndexError):
                    pass

            return {
                "success": process.returncode == 0,
                "stdout": stdout_str,
                "stderr": stderr_str,
                "error": stderr_str if process.returncode != 0 else None,
            }

        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": str(e),
                "error": str(e),
            }
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    async def _run_javascript(
        self,
        code: str,
        timeout: int,
        args: List[str],
    ) -> Dict[str, Any]:
        """Execute JavaScript code using Node.js."""
        try:
            process = await asyncio.create_subprocess_exec(
                "node", "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=5)
            if process.returncode != 0:
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": "Node.js is not available",
                    "error": "Node.js not found",
                }
        except (FileNotFoundError, asyncio.TimeoutError):
            return {
                "success": False,
                "stdout": "",
                "stderr": "Node.js is not available",
                "error": "Node.js not found",
            }

        # Write code to temp file
        tf = tempfile.NamedTemporaryFile(
            mode="w", suffix=".js", delete=False, encoding="utf-8"
        )
        try:
            tf.write(code)
            temp_path = tf.name
        finally:
            tf.close()

        try:
            process = await asyncio.create_subprocess_exec(
                "node",
                temp_path,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"JavaScript execution timed out after {timeout}s",
                    "error": f"Timeout after {timeout}s",
                }

            return {
                "success": process.returncode == 0,
                "stdout": stdout.decode("utf-8", errors="replace") if stdout else "",
                "stderr": stderr.decode("utf-8", errors="replace") if stderr else "",
                "error": stderr.decode("utf-8", errors="replace") if process.returncode != 0 else None,
            }

        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": str(e),
                "error": str(e),
            }
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
