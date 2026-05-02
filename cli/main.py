"""
Beautiful CLI Interface for Agent Core
Uses Rich library for stunning terminal UI with real-time streaming.
Supports Arabic and English input, command history, and auto-complete.
"""

import asyncio
import json
import os
import sys
from typing import Dict, List, Optional, Any
from datetime import datetime

from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.live import Live
from rich.table import Table
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.text import Text
from rich import box
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.columns import Columns
from rich.tree import Tree
from rich.console import Group



from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.styles import Style as PTStyle

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings
from core.agent import Agent
from tools.shell import ShellTool
from tools.files import FileTool
from tools.web import WebTool
from tools.code import CodeTool
from tools.n8n import N8nTool


# ── Console Setup ──

console = Console()
ERROR_STYLE = "bold red"
SUCCESS_STYLE = "bold green"
INFO_STYLE = "bold blue"
WARNING_STYLE = "bold yellow"
SYSTEM_STYLE = "bold magenta"


# ── CLI Application ──

class AgentCLI:
    """Rich terminal interface for the AI Agent."""

    def __init__(self):
        self.agent: Optional[Agent] = None
        self.running = True
        self.history_file = os.path.expanduser("~/.agent-core-history")
        self.session: Optional[PromptSession] = None

    async def initialize(self):
        """Initialize the agent and CLI."""
        self._print_banner()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Initializing Agent Core...", total=None)

            # Initialize agent
            self.agent = Agent()

            # Initialize LLM client if configured
            llm_client = None
            if settings.DEEPSEEK_API_KEY:
                try:
                    from openai import AsyncOpenAI
                    llm_client = AsyncOpenAI(
                        api_key=settings.DEEPSEEK_API_KEY,
                        base_url=settings.DEEPSEEK_BASE_URL,
                    )
                except Exception as e:
                    console.print(f"[yellow]Warning: LLM init failed: {e}[/]")

            await self.agent.initialize(llm_client=llm_client)

            # Register tools
            tools = {
                "shell": ShellTool(),
                "files": FileTool(),
                "web": WebTool(),
                "code": CodeTool(),
                "n8n": N8nTool(),
            }
            self.agent.register_tools(tools)

            progress.update(task, completed=True)

        # Setup prompt toolkit
        history_path = self.history_file
        os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)

        self.session = PromptSession(
            history=FileHistory(history_path),
            auto_suggest=AutoSuggestFromHistory(),
            completer=self._get_completer(),
            style=PTStyle([
                ("prompt", "ansicyan bold"),
            ]),
        )

        console.print(f"\n[green]✓[/] Agent Core initialized successfully!")
        console.print(f"[dim]Tools: shell, files, web, code, n8n[/]")
        console.print(f"[dim]Memory: Short-term (20 msg), Long-term (ChromaDB), Episodic (SQLite)[/]")
        console.print(f"[dim]Type [bold]/help[/] for commands, [bold]/exit[/] to quit[/]\n")

    def _print_banner(self):
        """Print the application banner."""
        banner = """
╔══════════════════════════════════════════════════════════╗
║                    🤖  AGENT CORE                       ║
║          Production-Grade AI Agent System                ║
║     Plan → Execute → Reflect → Store                    ║
╚══════════════════════════════════════════════════════════╝
        """
        console.print(f"[bold cyan]{banner}[/]")
        console.print(f"[dim]Version {settings.VERSION} | DeepSeek LLM | ChromaDB | FastAPI[/]\n")

    def _get_completer(self) -> WordCompleter:
        """Get auto-complete words."""
        commands = [
            "/help", "/exit", "/clear", "/status", "/history",
            "/tools", "/memory", "/preferences", "/stats",
            "ls", "cat", "echo", "pwd", "date", "python",
            "search", "read", "write", "create",
        ]
        return WordCompleter(commands, ignore_case=True)

    async def run(self):
        """Main CLI loop."""
        await self.initialize()

        while self.running:
            try:
                # Get user input
                user_input = await self.session.prompt_async(
                    "🤖 > ",
                    style=PTStyle([("prompt", "ansicyan bold")]),
                )

                if not user_input.strip():
                    continue

                # Handle commands
                if user_input.startswith("/"):
                    await self._handle_command(user_input)
                    continue

                # Process through agent
                await self._process_with_streaming(user_input)

            except KeyboardInterrupt:
                console.print("\n[yellow]Use /exit to quit[/]")
                continue
            except EOFError:
                self.running = False
                break
            except Exception as e:
                console.print(f"\n[red]Error: {e}[/]")

        self._print_goodbye()

    async def _handle_command(self, command: str):
        """Handle slash commands."""
        cmd = command.lower().strip()

        if cmd == "/exit" or cmd == "/quit":
            self.running = False

        elif cmd == "/help":
            self._print_help()

        elif cmd == "/clear":
            await self.agent.clear_context()
            console.print("[green]✓[/] Conversation context cleared")

        elif cmd == "/status":
            await self._print_status()

        elif cmd == "/history":
            await self._print_history()

        elif cmd == "/tools":
            self._print_tools()

        elif cmd == "/memory":
            await self._print_memory_stats()

        elif cmd == "/preferences":
            await self._print_preferences()

        elif cmd == "/stats":
            await self._print_stats()

        elif cmd.startswith("/search "):
            query = cmd[8:]
            await self._search_memory(query)

        else:
            console.print(f"[red]Unknown command: {cmd}[/]")
            console.print("Type [bold]/help[/] for available commands")

    def _print_help(self):
        """Print help information."""
        help_table = Table(title="Available Commands", box=box.ROUNDED)
        help_table.add_column("Command", style="cyan")
        help_table.add_column("Description", style="white")

        help_table.add_row("/help", "Show this help message")
        help_table.add_row("/exit", "Exit the application")
        help_table.add_row("/clear", "Clear conversation context")
        help_table.add_row("/status", "Show agent status and statistics")
        help_table.add_row("/history", "Show recent task history")
        help_table.add_row("/tools", "List available tools")
        help_table.add_row("/memory", "Show memory statistics")
        help_table.add_row("/preferences", "Show user preferences")
        help_table.add_row("/stats", "Show execution statistics")
        help_table.add_row("/search <query>", "Search long-term memory")

        console.print(help_table)
        console.print("\n[dim]You can also type any question or command in English or Arabic.[/]")

    async def _print_status(self):
        """Print agent status."""
        status = await self.agent.get_status()

        grid = Table.grid(padding=1)
        grid.add_column(style="cyan")
        grid.add_column(style="white")

        grid.add_row("Status:", "[green]Running[/]" if status["running"] else "[yellow]Idle[/]")
        grid.add_row("Initialized:", "[green]Yes[/]" if status["initialized"] else "[red]No[/]")
        grid.add_row("Tools:", ", ".join(status["available_tools"]))
        grid.add_row("Short-term Memory:", f"{status['memory']['short_term']['message_count']} messages")
        grid.add_row("Long-term Memory:", f"{status['memory']['long_term'].get('count', 0)} entries ({status['memory']['long_term'].get('status', 'N/A')})")
        grid.add_row("Episodic Memory:", f"{status['memory']['episodic'].get('total', 0)} tasks")

        console.print(Panel(grid, title="Agent Status", border_style="blue"))

    async def _print_history(self):
        """Print task history."""
        history = await self.agent.memory.episodic.get_task_history(limit=10)

        if not history:
            console.print("[yellow]No task history yet[/]")
            return

        table = Table(title="Recent Task History", box=box.ROUNDED)
        table.add_column("Time", style="dim")
        table.add_column("Input", style="white")
        table.add_column("Status", style="bold")
        table.add_column("Tool", style="cyan")
        table.add_column("Retries", style="yellow")

        for task in history:
            status_style = "green" if task["status"] == "completed" else "red"
            time_str = task.get("created_at", "")[11:19] if task.get("created_at") else ""
            table.add_row(
                time_str,
                task.get("user_input", "")[:50],
                f"[{status_style}]{task['status']}[/]",
                task.get("tool_used", "-")[:20],
                str(task.get("retry_count", 0)),
            )

        console.print(table)

    def _print_tools(self):
        """Print available tools."""
        tools_info = self.agent.router.get_all_tool_info()

        table = Table(title="Available Tools", box=box.ROUNDED)
        table.add_column("Tool", style="cyan bold")
        table.add_column("Description", style="white")
        table.add_column("Capabilities", style="green")

        for tool in tools_info:
            caps = ", ".join(tool.get("capabilities", [])[:3])
            table.add_row(
                tool["name"],
                tool["description"][:60],
                caps,
            )

        console.print(table)

    async def _print_memory_stats(self):
        """Print memory statistics."""
        stats = await self.agent.memory.get_stats()

        grid = Table.grid(padding=1)
        grid.add_column(style="cyan")
        grid.add_column(style="white")

        grid.add_row("Short-term:", f"{stats['short_term']['message_count']} messages (session: {stats['short_term']['session_id'][:8]}...)")
        grid.add_row("Long-term:", f"{stats['long_term'].get('count', 0)} vectors ({stats['long_term'].get('status', 'N/A')})")
        grid.add_row("Episodic:", f"{stats['episodic'].get('total', 0)} tasks | {stats['episodic'].get('completed', 0)} completed | {stats['episodic'].get('failed', 0)} failed")

        console.print(Panel(grid, title="Memory Statistics", border_style="magenta"))

    async def _print_preferences(self):
        """Print user preferences."""
        prefs = await self.agent.memory.episodic.get_all_preferences()

        if not prefs:
            console.print("[yellow]No user preferences stored yet[/]")
            return

        table = Table(title="User Preferences", box=box.ROUNDED)
        table.add_column("Key", style="cyan")
        table.add_column("Value", style="white")

        for key, value in prefs.items():
            table.add_row(key, str(value)[:60])

        console.print(table)

    async def _print_stats(self):
        """Print execution statistics."""
        stats = self.agent.router.get_execution_stats()

        grid = Table.grid(padding=1)
        grid.add_column(style="cyan")
        grid.add_column(style="white")

        grid.add_row("Total Executions:", str(stats.get("total", 0)))
        grid.add_row("Success Rate:", f"{stats.get('success_rate', 0)}%")
        grid.add_row("Avg Time:", f"{stats.get('avg_time_ms', 0)}ms")

        if stats.get("by_tool"):
            grid.add_row("")
            grid.add_row("[bold]By Tool:[/]", "")
            for tool, tstats in stats["by_tool"].items():
                grid.add_row(
                    f"  {tool}:",
                    f"{tstats['calls']} calls, {tstats['success_rate']}% success, {tstats['avg_time_ms']}ms avg",
                )

        console.print(Panel(grid, title="Execution Statistics", border_style="green"))

    async def _search_memory(self, query: str):
        """Search long-term memory."""
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task(f"[cyan]Searching memory for: {query}", total=None)
            results = await self.agent.memory.long_term.search(query=query, n_results=5)

        if not results:
            console.print("[yellow]No relevant memories found[/]")
            return

        table = Table(title=f"Memory Search: {query}", box=box.ROUNDED)
        table.add_column("Relevance", style="cyan")
        table.add_column("Content", style="white")
        table.add_column("Type", style="green")

        for r in results:
            distance = r.get("distance", 0)
            relevance = f"{max(0, min(100, int((1 - distance) * 100)))}%"
            content = r.get("content", "")[:100]
            mem_type = r.get("metadata", {}).get("type", "unknown")
            table.add_row(relevance, content, mem_type)

        console.print(table)

    async def _process_with_streaming(self, user_input: str):
        """Process input with real-time streaming display."""
        # Create a live display
        status_text = Text()
        result_text = Text()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=False,
        ) as progress:
            task = progress.add_task("[cyan]Processing...", total=None)

            # Collect streaming events
            events = []

            async def stream_callback(msg: Dict):
                events.append(msg)

            self.agent.on_stream(stream_callback)

            # Process the message
            result = await self.agent.process(
                user_input=user_input,
            )

            # Display streaming events
            for event in events:
                event_type = event.get("event", "")
                data = event.get("data", {})

                if event_type == "thinking":
                    progress.update(task, description=f"[cyan]{data}[/]")

                elif event_type == "plan":
                    progress.update(task, description="[green]Plan created[/]")
                    thought = data.get("thought", "")
                    if thought:
                        console.print(f"[dim]→ {thought}[/]")

                elif event_type == "step":
                    step_num = data.get("step", 0)
                    tool = data.get("tool", "")
                    inp = data.get("input", "")[:80]
                    progress.update(
                        task,
                        description=f"[yellow]Step {step_num}: Using {tool}...[/]",
                    )

                elif event_type == "reflection":
                    if data.get("success"):
                        progress.update(task, description="[green]✓ Step completed[/]")
                    else:
                        progress.update(task, description=f"[red]✗ Failed: {data.get('analysis', '')[:60]}[/]")

                elif event_type == "correcting":
                    strategy = data.get("strategy", "")
                    progress.update(task, description=f"[yellow]Retrying: {strategy[:60]}[/]")

                elif event_type == "error":
                    progress.update(task, description=f"[red]Error: {data.get('error', '')[:60]}[/]")

                elif event_type == "complete":
                    if data.get("success"):
                        progress.update(
                            task,
                            description=f"[green]✓ Completed in {data.get('execution_time_ms', 0)}ms ({data.get('retries', 0)} retries)[/]",
                        )
                    else:
                        progress.update(
                            task,
                            description="[red]✗ Failed after all retries[/]",
                        )

            progress.update(task, completed=True)

        # Display result with full detail
        response = result.get("response", "")
        plan = result.get("plan", {})
        steps = plan.get("steps", [])
        success = result.get("success", False)
        retries = result.get("retry_count", 0)
        exec_ms = result.get("execution_time_ms", 0)

        # Build content list (mix of strings and Rich renderables)
        content = []

        if success:
            # ── Plan steps table ──
            if steps:
                step_table = Table(box=box.SIMPLE, show_header=False)
                step_table.add_column("Step", style="cyan", width=6)
                step_table.add_column("Tool", style="yellow", width=10)
                step_table.add_column("Input", style="dim", width=50)
                for step in steps:
                    step_table.add_row(
                        str(step.get("step", "")),
                        step.get("tool", ""),
                        str(step.get("input", ""))[:50],
                    )
                content.append(step_table)

            # ── Actual output/response ──
            # Try multiple sources for meaningful output
            display_output = None

            # 1. Check response field (most common)
            if response and response != "Task completed successfully.":
                display_output = response

            # 2. Check trace for step results (fallback)
            if not display_output:
                trace = result.get("trace", [])
                for entry in trace:
                    if isinstance(entry, dict):
                        out = entry.get("output", {})
                        if isinstance(out, dict):
                            for key in ["stdout", "content", "results", "message"]:
                                val = out.get(key)
                                if val and isinstance(val, str) and val.strip():
                                    display_output = val.strip()[:2000]
                                    break
                        elif isinstance(out, str) and out.strip():
                            display_output = out.strip()[:2000]
                    if display_output:
                        break

            # 3. Check error field for details
            if not display_output:
                error = result.get("error")
                if error and error != "None":
                    display_output = f"[yellow]Note: {error}[/]"

            if display_output:
                content.append("")
                has_code_block = "```" in display_output
                content.append("[bold]📋 Output:[/]")
                if has_code_block:
                    content.append(Markdown(display_output))
                else:
                    content.append(display_output)
            else:
                content.append("")
                content.append("[green]✓ Task completed successfully[/]")

            # ── Metadata ──
            content.append("")
            content.append(f"[dim]⏱ {exec_ms}ms | 🔄 {retries} retries[/]")

            console.print(Panel(
                Group(*content),
                title="[bold green]✓ Result[/]",
                border_style="green",
                box=box.ROUNDED,
            ))
        else:
            error = result.get("error", "Unknown error")
            content.append(f"[red]{error}[/]")

            if steps:
                content.append("\n[bold]Attempted steps:[/]")
                for step in steps:
                    content.append(f"  [dim]• {step.get('tool', '?')}: {str(step.get('input', ''))[:60]}[/]")

            content.append(f"\n[dim]⏱ {exec_ms}ms | 🔄 {retries} retries[/]")

            console.print(Panel(
                Group(*content),
                title="[bold red]✗ Failed[/]",
                border_style="red",
                box=box.ROUNDED,
            ))



    def _print_goodbye(self):
        """Print goodbye message."""
        console.print("\n[bold cyan]╔══════════════════════════════════════╗[/]")
        console.print("[bold cyan]║     Thank you for using Agent Core!   ║[/]")
        console.print("[bold cyan]╚══════════════════════════════════════╝[/]")
        console.print("[dim]Goodbye! 👋[/]\n")


# ── Main Entry Point ──

async def main():
    """Main entry point for the CLI."""
    cli = AgentCLI()
    try:
        await cli.run()
    except Exception as e:
        console.print(f"\n[red]Fatal error: {e}[/]")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
