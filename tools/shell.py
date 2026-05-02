"""
Shell Execution Tool
Executes bash commands with security validation and timeout.
"""

import asyncio
import shlex
from typing import Dict, List, Optional, Any

from config import settings


class ShellTool:
    """
    Executes shell commands with security restrictions.
    Validates commands against allowed/blocked lists.
    """

    def __init__(self):
        self.name = "shell"
        self.description = "Execute bash shell commands"
        self.capabilities = [
            "run_command",
            "execute_bash",
            "system_operations",
        ]
        self.input_schema = {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds",
                    "default": settings.SHELL_TIMEOUT,
                },
                "workdir": {
                    "type": "string",
                    "description": "Working directory",
                    "default": ".",
                },
            },
            "required": ["command"],
        }

    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a shell command with validation.
        
        Args:
            input_data: Dict with 'command', optional 'timeout', 'workdir'
            
        Returns:
            Dict with stdout, stderr, return_code, success
        """
        command = input_data.get("command", "")
        timeout = input_data.get("timeout", settings.SHELL_TIMEOUT)
        workdir = input_data.get("workdir", ".")

        # Validate command
        validation = self._validate_command(command)
        if not validation["valid"]:
            return {
                "success": False,
                "stdout": "",
                "stderr": validation["error"],
                "return_code": -1,
                "error": validation["error"],
            }

        try:
            # Create subprocess
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
            )

            # Wait with timeout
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
                    "stderr": f"Command timed out after {timeout}s",
                    "return_code": -1,
                    "error": f"Timeout after {timeout}s",
                }

            stdout_str = stdout.decode("utf-8", errors="replace") if stdout else ""
            stderr_str = stderr.decode("utf-8", errors="replace") if stderr else ""

            return {
                "success": process.returncode == 0,
                "stdout": stdout_str,
                "stderr": stderr_str,
                "return_code": process.returncode,
                "error": stderr_str if process.returncode != 0 else None,
            }

        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": str(e),
                "return_code": -1,
                "error": str(e),
            }

    def _validate_command(self, command: str) -> Dict:
        """Validate a command against security rules."""
        if not command or not command.strip():
            return {"valid": False, "error": "Empty command"}

        command_lower = command.lower().strip()

        # Check blocked commands
        for blocked in settings.BLOCKED_COMMANDS:
            if blocked in command_lower:
                return {
                    "valid": False,
                    "error": f"Command blocked for security: '{blocked}'",
                }

        # Check if first word is in allowed commands
        try:
            split_cmd = shlex.split(command)
            first_word = split_cmd[0].lower() if split_cmd else ""
        except (ValueError, IndexError):
            # Handle malformed input (e.g., unterminated quotes)
            first_word = command_lower.split()[0] if command_lower.split() else ""

        if first_word and first_word not in settings.ALLOWED_COMMANDS:
            # Allow if it's a path or has a path prefix
            if not first_word.startswith("/") and not first_word.startswith("./"):
                return {
                    "valid": False,
                    "error": f"Command '{first_word}' not in allowed list. Allowed: {', '.join(settings.ALLOWED_COMMANDS[:10])}...",
                }

        return {"valid": True, "error": None}

    async def get_available_commands(self) -> List[str]:
        """Get list of allowed commands."""
        return settings.ALLOWED_COMMANDS
