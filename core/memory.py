"""
Production-Grade Memory System

Three-tier memory architecture:
1. Short-term: In-memory conversation buffer (last N messages)
2. Long-term: ChromaDB vector database for semantic search
3. Episodic: SQLite for task history, outcomes, and user preferences
"""

import json
import os
import sqlite3
import time
import uuid

from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from collections import deque

from config import settings


# ──────────────────────────────────────────────
#  Short-Term Memory (Conversation Buffer)
# ──────────────────────────────────────────────

class ShortTermMemory:
    """In-memory circular buffer for recent conversation context."""

    def __init__(self, max_messages: int = 20):
        self.max_messages = max_messages
        self.messages: deque = deque(maxlen=max_messages)
        self.session_id: str = str(uuid.uuid4())

    def add(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message to the conversation buffer."""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
        })

    def get_context(self, include_metadata: bool = False) -> List[Dict]:
        """Get all messages in the buffer."""
        if include_metadata:
            return list(self.messages)
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self.messages
        ]

    def get_formatted_context(self) -> str:
        """Get messages formatted for LLM prompt."""
        lines = []
        for m in self.messages:
            prefix = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{prefix}: {m['content']}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear the conversation buffer."""
        self.messages.clear()
        self.session_id = str(uuid.uuid4())

    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id,
            "message_count": len(self.messages),
            "messages": list(self.messages),
        }


# ──────────────────────────────────────────────
#  Long-Term Memory (ChromaDB Vector Store)
# ──────────────────────────────────────────────

class LongTermMemory:
    """Vector-based semantic memory using ChromaDB for long-term recall."""

    def __init__(self):
        self._client = None
        self._collection = None
        self._embedding_function = None
        self._initialized = False

    async def initialize(self):
        """Initialize ChromaDB client and collection."""
        if self._initialized:
            return

        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            # Ensure data directory exists with proper permissions
            os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)

            self._client = chromadb.PersistentClient(
                path=settings.CHROMA_PERSIST_DIR,
                settings=ChromaSettings(anonymized_telemetry=False),
            )

            # Use ChromaDB's default embedding function (all-MiniLM-L6-v2 built-in)
            self._embedding_function = None

            self._collection = self._client.get_or_create_collection(
                name=settings.CHROMA_COLLECTION_NAME,
                embedding_function=self._embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            self._initialized = True
        except ImportError:
            print("Warning: chromadb not installed. Long-term memory disabled.")
        except Exception as e:
            print(f"Warning: ChromaDB initialization failed: {e}")

    async def store(
        self,
        content: str,
        metadata: Optional[Dict] = None,
        memory_type: str = "conversation",
    ) -> str:
        """Store a memory with vector embedding."""
        if not self._initialized:
            return ""

        memory_id = str(uuid.uuid4())
        try:
            # Flatten metadata for ChromaDB (doesn't accept nested dicts)
            flat_metadata = {"type": memory_type, "timestamp": datetime.utcnow().isoformat()}
            if metadata:
                for k, v in metadata.items():
                    if isinstance(v, (str, int, float, bool)):
                        flat_metadata[k] = v
                    elif isinstance(v, dict):
                        # Flatten dict values by JSON-serializing them
                        flat_metadata[k] = json.dumps(v)
                    elif v is not None:
                        flat_metadata[k] = str(v)
            
            self._collection.add(
                documents=[content],
                metadatas=[flat_metadata],
                ids=[memory_id],
            )
            return memory_id
        except Exception as e:
            print(f"Warning: Failed to store memory: {e}")
            return ""

    async def search(
        self,
        query: str,
        n_results: int = 5,
        memory_type: Optional[str] = None,
    ) -> List[Dict]:
        """Search for semantically similar memories."""
        if not self._initialized:
            return []

        try:
            where = {"type": memory_type} if memory_type else None
            results = self._collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where,
            )

            memories = []
            if results["documents"] and results["documents"][0]:
                for i, doc in enumerate(results["documents"][0]):
                    memories.append({
                        "content": doc,
                        "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                        "distance": results["distances"][0][i] if results["distances"] else 0,
                        "id": results["ids"][0][i] if results["ids"] else "",
                    })
            return memories
        except Exception as e:
            print(f"Warning: Memory search failed: {e}")
            return []

    async def delete(self, memory_id: str) -> bool:
        """Delete a specific memory."""
        if not self._initialized:
            return False
        try:
            self._collection.delete(ids=[memory_id])
            return True
        except Exception:
            return False

    async def get_stats(self) -> Dict:
        """Get memory statistics."""
        if not self._initialized:
            return {"count": 0, "status": "disabled"}
        try:
            count = self._collection.count()
            return {"count": count, "status": "active"}
        except Exception:
            return {"count": 0, "status": "error"}


# ──────────────────────────────────────────────
#  Episodic Memory (SQLite)
# ──────────────────────────────────────────────

class EpisodicMemory:
    """SQLite-based memory for task history, outcomes, and user preferences."""

    def __init__(self):
        self.db_path = settings.SQLITE_DB_PATH
        self._conn = None
        self._initialized = False

    async def initialize(self):
        """Initialize SQLite database and create tables."""
        if self._initialized:
            return

        try:
            # Ensure directory exists
            db_dir = os.path.dirname(self.db_path)
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path)

            self._conn.row_factory = sqlite3.Row
            self._create_tables()
            self._initialized = True
        except Exception as e:
            print(f"Warning: SQLite initialization failed: {e}")

    def _create_tables(self):
        cursor = self._conn.cursor()

        # Task history
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                user_input TEXT NOT NULL,
                plan TEXT,
                tool_used TEXT,
                tool_input TEXT,
                tool_output TEXT,
                status TEXT DEFAULT 'pending',
                error TEXT,
                retry_count INTEGER DEFAULT 0,
                execution_time_ms INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                completed_at TIMESTAMP
            )
        """)

        # User preferences
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                id TEXT PRIMARY KEY,
                key TEXT UNIQUE NOT NULL,
                value TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                confidence REAL DEFAULT 1.0,
                source TEXT DEFAULT 'inferred',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Learned behaviors
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learned_behaviors (
                id TEXT PRIMARY KEY,
                pattern TEXT NOT NULL,
                action TEXT NOT NULL,
                success_count INTEGER DEFAULT 0,
                fail_count INTEGER DEFAULT 0,
                last_used TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(pattern, action)
            )
        """)

        # Feedback
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                task_id TEXT,
                rating INTEGER CHECK(rating >= 1 AND rating <= 5),
                comment TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (task_id) REFERENCES tasks(id)
            )
        """)

        self._conn.commit()

    # ── Task Operations ──

    async def store_task(
        self,
        user_input: str,
        plan: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str:
        """Store a new task."""
        task_id = str(uuid.uuid4())
        try:
            self._conn.execute(
                """INSERT INTO tasks (id, session_id, user_input, plan)
                   VALUES (?, ?, ?, ?)""",
                (task_id, session_id, user_input, plan),
            )
            self._conn.commit()
            return task_id
        except Exception as e:
            print(f"Warning: Failed to store task: {e}")
            return ""

    async def update_task(
        self,
        task_id: str,
        status: str,
        tool_used: Optional[str] = None,
        tool_input: Optional[str] = None,
        tool_output: Optional[str] = None,
        error: Optional[str] = None,
        retry_count: Optional[int] = None,
    ) -> bool:
        """Update task status and results."""
        try:
            fields = {"status": status}
            if tool_used is not None:
                fields["tool_used"] = tool_used
            if tool_input is not None:
                fields["tool_input"] = tool_input
            if tool_output is not None:
                fields["tool_output"] = tool_output
            if error is not None:
                fields["error"] = error
            if retry_count is not None:
                fields["retry_count"] = retry_count
            if status in ("completed", "failed"):
                fields["completed_at"] = datetime.utcnow().isoformat()

            set_clause = ", ".join(f"{k} = ?" for k in fields)
            values = list(fields.values()) + [task_id]
            self._conn.execute(
                f"UPDATE tasks SET {set_clause} WHERE id = ?", values
            )
            self._conn.commit()
            return True
        except Exception as e:
            print(f"Warning: Failed to update task: {e}")
            return False

    async def get_task_history(
        self,
        limit: int = 20,
        status: Optional[str] = None,
    ) -> List[Dict]:
        """Get recent task history."""
        try:
            query = "SELECT * FROM tasks"
            params = []
            if status:
                query += " WHERE status = ?"
                params.append(status)
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)

            cursor = self._conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            print(f"Warning: Failed to get task history: {e}")
            return []

    async def get_task_stats(self) -> Dict:
        """Get task statistics."""
        try:
            cursor = self._conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running,
                    AVG(retry_count) as avg_retries,
                    AVG(execution_time_ms) as avg_execution_time
                FROM tasks
            """)
            row = cursor.fetchone()
            return dict(row) if row else {}
        except Exception:
            return {}

    # ── User Preferences ──

    async def store_preference(
        self,
        key: str,
        value: Any,
        category: str = "general",
        confidence: float = 1.0,
        source: str = "inferred",
    ) -> bool:
        """Store or update a user preference."""
        try:
            pref_id = str(uuid.uuid4())
            self._conn.execute("""
                INSERT INTO user_preferences (id, key, value, category, confidence, source)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    confidence = excluded.confidence,
                    updated_at = CURRENT_TIMESTAMP
            """, (pref_id, key, json.dumps(value), category, confidence, source))
            self._conn.commit()
            return True
        except Exception as e:
            print(f"Warning: Failed to store preference: {e}")
            return False

    async def get_preference(self, key: str) -> Optional[Any]:
        """Get a user preference by key."""
        try:
            cursor = self._conn.execute(
                "SELECT value FROM user_preferences WHERE key = ?", (key,)
            )
            row = cursor.fetchone()
            if row:
                return json.loads(row["value"])
            return None
        except Exception:
            return None

    async def get_all_preferences(self) -> Dict[str, Any]:
        """Get all user preferences."""
        try:
            cursor = self._conn.execute("SELECT key, value FROM user_preferences")
            return {row["key"]: json.loads(row["value"]) for row in cursor.fetchall()}
        except Exception:
            return {}

    # ── Learned Behaviors ──

    async def learn_behavior(
        self,
        pattern: str,
        action: str,
        success: bool = True,
    ) -> bool:
        """Record a learned behavior pattern."""
        try:
            behavior_id = str(uuid.uuid4())
            if success:
                self._conn.execute("""
                    INSERT INTO learned_behaviors (id, pattern, action, success_count, last_used)
                    VALUES (?, ?, ?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(pattern, action) DO UPDATE SET
                        success_count = success_count + 1,
                        last_used = CURRENT_TIMESTAMP
                """, (behavior_id, pattern, action))
            else:
                self._conn.execute("""
                    INSERT INTO learned_behaviors (id, pattern, action, fail_count, last_used)
                    VALUES (?, ?, ?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(pattern, action) DO UPDATE SET
                        fail_count = fail_count + 1,
                        last_used = CURRENT_TIMESTAMP
                """, (behavior_id, pattern, action))
            self._conn.commit()
            return True
        except Exception:
            return False

    async def get_suggested_action(self, pattern: str) -> Optional[str]:
        """Get suggested action for a pattern based on past success."""
        try:
            cursor = self._conn.execute("""
                SELECT action, success_count, fail_count
                FROM learned_behaviors
                WHERE pattern = ?
                ORDER BY (success_count - fail_count) DESC
                LIMIT 1
            """, (pattern,))
            row = cursor.fetchone()
            if row and row["success_count"] > row["fail_count"]:
                return row["action"]
            return None
        except Exception:
            return None

    # ── Feedback ──

    async def store_feedback(
        self,
        task_id: str,
        rating: int,
        comment: Optional[str] = None,
    ) -> bool:
        """Store user feedback on a task."""
        try:
            feedback_id = str(uuid.uuid4())
            self._conn.execute(
                "INSERT INTO feedback (id, task_id, rating, comment) VALUES (?, ?, ?, ?)",
                (feedback_id, task_id, rating, comment),
            )
            self._conn.commit()
            return True
        except Exception:
            return False

    def close(self):
        """Close the database connection."""
        if self._conn:
            self._conn.close()


# ──────────────────────────────────────────────
#  Unified Memory Manager
# ──────────────────────────────────────────────

class MemoryManager:
    """Unified interface for all memory tiers."""

    def __init__(self):
        self.short_term = ShortTermMemory(max_messages=settings.MAX_CONTEXT_MESSAGES)
        self.long_term = LongTermMemory()
        self.episodic = EpisodicMemory()

    async def initialize(self):
        """Initialize all memory systems."""
        await self.long_term.initialize()
        await self.episodic.initialize()

    async def store_conversation(
        self,
        role: str,
        content: str,
        metadata: Optional[Dict] = None,
    ) -> None:
        """Store a conversation turn in all relevant memory tiers."""
        # Always store in short-term
        self.short_term.add(role, content, metadata)

        # Store important exchanges in long-term memory
        if len(content) > 20:  # Only store meaningful content
            await self.long_term.store(
                content=content,
                metadata={"role": role, **(metadata or {})},
                memory_type="conversation",
            )

    async def search_relevant_memories(self, query: str, n: int = 5) -> List[Dict]:
        """Search across all memory tiers for relevant context."""
        results = []

        # Search long-term memory
        memories = await self.long_term.search(query, n_results=n)
        results.extend(memories)

        # Search episodic memory for similar tasks
        task_history = await self.episodic.get_task_history(limit=5)
        for task in task_history:
            if query.lower() in task.get("user_input", "").lower():
                results.append({
                    "content": f"Previous task: {task['user_input']} → Status: {task['status']}",
                    "metadata": task,
                    "source": "episodic",
                })

        return results

    async def get_context_for_llm(self, user_input: str) -> Dict:
        """Build comprehensive context for LLM from all memory tiers."""
        context = {
            "recent_conversation": self.short_term.get_formatted_context(),
            "relevant_memories": [],
            "user_preferences": {},
            "task_stats": {},
        }

        # Get relevant memories
        memories = await self.search_relevant_memories(user_input)
        if memories:
            context["relevant_memories"] = [
                m["content"] for m in memories[:3]
            ]

        # Get user preferences
        context["user_preferences"] = await self.episodic.get_all_preferences()

        # Get task stats
        context["task_stats"] = await self.episodic.get_task_stats()

        return context

    async def get_stats(self) -> Dict:
        """Get comprehensive memory statistics."""
        return {
            "short_term": {
                "message_count": len(self.short_term.messages),
                "session_id": self.short_term.session_id,
            },
            "long_term": await self.long_term.get_stats(),
            "episodic": await self.episodic.get_task_stats(),
        }
