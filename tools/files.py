"""
File System Tool
Read, write, search, and manage files with path validation.
"""

import os
import aiofiles
import fnmatch
from pathlib import Path
from typing import Dict, List, Optional, Any

from config import settings


class FileTool:
    """
    File system operations with security path validation.
    Supports read, write, search, list, and metadata operations.
    """

    def __init__(self):
        self.name = "files"
        self.description = "Read, write, search, and manage files"
        self.capabilities = [
            "read_file",
            "write_file",
            "search_files",
            "list_directory",
            "file_info",
            "delete_file",
        ]
        self.input_schema = {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["read", "write", "search", "list", "info", "delete"],
                    "description": "File operation to perform",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory path",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write (for write operation)",
                },
                "pattern": {
                    "type": "string",
                    "description": "Search pattern (for search operation)",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Search recursively",
                    "default": False,
                },
            },
            "required": ["operation", "path"],
        }

    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a file system operation.
        
        Args:
            input_data: Dict with operation type and parameters
            
        Returns:
            Dict with operation results
        """
        operation = input_data.get("operation", "")
        path = input_data.get("path", "")

        # Validate path
        if not self._validate_path(path):
            return {
                "success": False,
                "error": f"Path '{path}' is not allowed. Allowed paths: {settings.ALLOWED_PATHS}",
                "output": None,
            }

        operations = {
            "read": self._read_file,
            "write": self._write_file,
            "search": self._search_files,
            "list": self._list_directory,
            "info": self._file_info,
            "delete": self._delete_file,
        }

        if operation not in operations:
            return {
                "success": False,
                "error": f"Unknown operation '{operation}'. Available: {', '.join(operations.keys())}",
                "output": None,
            }

        try:
            result = await operations[operation](input_data)
            return {
                "success": True,
                "output": result,
                "error": None,
            }
        except Exception as e:
            return {
                "success": False,
                "output": None,
                "error": str(e),
            }

    def _validate_path(self, path: str) -> bool:
        """Validate that a path is within allowed directories."""
        if not path:
            return False

        # Resolve to absolute path
        abs_path = os.path.abspath(os.path.expanduser(path))

        # Check against allowed paths
        for allowed in settings.ALLOWED_PATHS:
            allowed_abs = os.path.abspath(os.path.expanduser(allowed))
            if abs_path.startswith(allowed_abs):
                return True

        # Also allow paths within the current working directory
        cwd = os.getcwd()
        if abs_path.startswith(cwd):
            return True

        return False

    async def _read_file(self, input_data: Dict) -> Dict:
        """Read a file's contents."""
        path = input_data["path"]
        start_line = input_data.get("start_line")
        end_line = input_data.get("end_line")

        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")

        # Check file size (limit to 10MB)
        size = os.path.getsize(path)
        if size > 10 * 1024 * 1024:
            raise ValueError(f"File too large ({size} bytes). Max: 10MB")

        async with aiofiles.open(path, "r", encoding="utf-8", errors="replace") as f:
            content = await f.read()

        lines = content.split("\n")
        total_lines = len(lines)

        if start_line is not None:
            start = max(0, start_line - 1)
            end = end_line if end_line else min(start + 100, total_lines)
            content = "\n".join(lines[start:end])

        return {
            "content": content,
            "path": path,
            "size": size,
            "total_lines": total_lines,
            "line_count": len(content.split("\n")),
        }

    async def _write_file(self, input_data: Dict) -> Dict:
        """Write content to a file."""
        path = input_data["path"]
        content = input_data.get("content", "")

        # Ensure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

        async with aiofiles.open(path, "w", encoding="utf-8") as f:
            await f.write(content)

        return {
            "path": path,
            "size": len(content),
            "lines": len(content.split("\n")),
            "message": f"Successfully wrote {len(content)} bytes to {path}",
        }

    async def _search_files(self, input_data: Dict) -> Dict:
        """Search for files matching a pattern."""
        path = input_data["path"]
        pattern = input_data.get("pattern", "*")
        recursive = input_data.get("recursive", False)

        if not os.path.isdir(path):
            raise NotADirectoryError(f"Directory not found: {path}")

        matches = []
        if recursive:
            for root, dirs, files in os.walk(path):
                for filename in files:
                    if fnmatch.fnmatch(filename, pattern):
                        full_path = os.path.join(root, filename)
                        matches.append(full_path)
        else:
            for entry in os.listdir(path):
                if fnmatch.fnmatch(entry, pattern):
                    full_path = os.path.join(path, entry)
                    matches.append(full_path)

        return {
            "path": path,
            "pattern": pattern,
            "matches": sorted(matches),
            "count": len(matches),
        }

    async def _list_directory(self, input_data: Dict) -> Dict:
        """List contents of a directory."""
        path = input_data["path"]
        recursive = input_data.get("recursive", False)

        if not os.path.isdir(path):
            raise NotADirectoryError(f"Directory not found: {path}")

        entries = []
        if recursive:
            for root, dirs, files in os.walk(path):
                for name in dirs + files:
                    full_path = os.path.join(root, name)
                    rel_path = os.path.relpath(full_path, path)
                    try:
                        stat = os.stat(full_path)
                        entries.append({
                            "name": rel_path,
                            "type": "directory" if os.path.isdir(full_path) else "file",
                            "size": stat.st_size,
                            "modified": stat.st_mtime,
                        })
                    except OSError:
                        entries.append({
                            "name": rel_path,
                            "type": "unknown",
                            "size": 0,
                            "modified": 0,
                        })
        else:
            for entry in sorted(os.listdir(path)):
                full_path = os.path.join(path, entry)
                try:
                    stat = os.stat(full_path)
                    entries.append({
                        "name": entry,
                        "type": "directory" if os.path.isdir(full_path) else "file",
                        "size": stat.st_size,
                        "modified": stat.st_mtime,
                    })
                except OSError:
                    entries.append({
                        "name": entry,
                        "type": "unknown",
                        "size": 0,
                        "modified": 0,
                    })

        return {
            "path": path,
            "entries": entries,
            "count": len(entries),
        }

    async def _file_info(self, input_data: Dict) -> Dict:
        """Get file or directory metadata."""
        path = input_data["path"]

        if not os.path.exists(path):
            raise FileNotFoundError(f"Path not found: {path}")

        stat = os.stat(path)
        return {
            "path": path,
            "exists": True,
            "type": "directory" if os.path.isdir(path) else "file",
            "size": stat.st_size,
            "created": stat.st_ctime,
            "modified": stat.st_mtime,
            "accessed": stat.st_atime,
            "permissions": oct(stat.st_mode)[-3:],
            "owner": stat.st_uid,
        }

    async def _delete_file(self, input_data: Dict) -> Dict:
        """Delete a file or empty directory."""
        path = input_data["path"]

        if not os.path.exists(path):
            raise FileNotFoundError(f"Path not found: {path}")

        if os.path.isfile(path):
            os.remove(path)
            return {"message": f"Deleted file: {path}", "path": path}
        elif os.path.isdir(path):
            os.rmdir(path)  # Only removes empty directories
            return {"message": f"Deleted empty directory: {path}", "path": path}
        else:
            raise ValueError(f"Cannot delete: {path}")
