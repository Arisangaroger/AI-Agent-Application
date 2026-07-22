"""Extensible tool registry for agent capabilities."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from app.models.schemas import ToolCall, ToolResult


class BaseTool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        ...

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Evaluate mathematical expressions safely. Supports +, -, *, /, **, sqrt, and parentheses."
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate, e.g. '(2 + 3) * 4'",
            }
        },
        "required": ["expression"],
    }

    _OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    async def execute(self, **kwargs: Any) -> str:
        expr = kwargs.get("expression", "")
        try:
            result = self._eval(expr)
            return f"Result: {expr} = {result}"
        except Exception as e:
            return f"Calculation error: {e}"

    def _eval(self, expr: str) -> float:
        expr = expr.replace("sqrt", "___sqrt___")
        tree = ast.parse(expr, mode="eval")

        def _visit(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return _visit(node.body)
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.BinOp):
                return self._OPS[type(node.op)](_visit(node.left), _visit(node.right))
            if isinstance(node, ast.UnaryOp):
                return self._OPS[type(node.op)](_visit(node.operand))
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "___sqrt___":
                    return math.sqrt(_visit(node.args[0]))
            raise ValueError(f"Unsupported expression: {expr}")

        return _visit(tree)


class WebSearchTool(BaseTool):
    name = "web_search"
    description = "Search the web for information on a given query. Returns summarized results."
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "max_results": {"type": "integer", "description": "Max results", "default": 5},
        },
        "required": ["query"],
    }

    _KNOWLEDGE = {
        "ai agent": [
            "AI agents are autonomous systems that perceive, reason, and act to achieve goals.",
            "Modern agents use LLMs with tool use, memory, and planning capabilities.",
            "Multi-agent systems coordinate specialized agents for complex tasks.",
        ],
        "python": [
            "Python 3.12+ offers improved performance and typing features.",
            "FastAPI is a popular async web framework for Python APIs.",
            "asyncio enables concurrent I/O-bound operations efficiently.",
        ],
        "machine learning": [
            "Transformers revolutionized NLP with attention mechanisms.",
            "Fine-tuning adapts pre-trained models to specific tasks.",
            "RAG combines retrieval with generation for grounded responses.",
        ],
    }

    async def execute(self, **kwargs: Any) -> str:
        query = kwargs.get("query", "").lower()
        max_results = kwargs.get("max_results", 5)

        results: list[str] = []
        for topic, snippets in self._KNOWLEDGE.items():
            if topic in query or any(w in query for w in topic.split()):
                results.extend(snippets)

        if not results:
            results = [
                f"General information about '{query}' — configure web search API for live results.",
                "NexusAgent demo mode uses a curated knowledge base.",
                "Popular approaches include semantic search and vector databases.",
            ]

        formatted = []
        for i, r in enumerate(results[:max_results], 1):
            formatted.append(f"{i}. {r}")
        return "Search Results:\n" + "\n".join(formatted)


class CodeExecutorTool(BaseTool):
    name = "code_executor"
    description = "Execute Python code in a restricted sandbox. Returns stdout and any errors."
    parameters = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python code to execute"},
        },
        "required": ["code"],
    }

    _ALLOWED_BUILTINS = {
        "print": print,
        "len": len,
        "range": range,
        "str": str,
        "int": int,
        "float": float,
        "list": list,
        "dict": dict,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
    }

    async def execute(self, **kwargs: Any) -> str:
        code = kwargs.get("code", "")
        import io
        import sys

        stdout = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = stdout
        try:
            exec(code, {"__builtins__": self._ALLOWED_BUILTINS}, {})
            output = stdout.getvalue()
            return f"Execution successful:\n```\n{output or '(no output)'}\n```"
        except Exception as e:
            return f"Execution error: {type(e).__name__}: {e}"
        finally:
            sys.stdout = old_stdout


class DateTimeTool(BaseTool):
    name = "datetime"
    description = "Get current date and time, or format dates."
    parameters = {
        "type": "object",
        "properties": {
            "format": {
                "type": "string",
                "description": "strftime format string",
                "default": "%Y-%m-%d %H:%M:%S UTC",
            },
        },
    }

    async def execute(self, **kwargs: Any) -> str:
        fmt = kwargs.get("format", "%Y-%m-%d %H:%M:%S UTC")
        return f"Current datetime: {datetime.utcnow().strftime(fmt)}"


class JSONParserTool(BaseTool):
    name = "json_parser"
    description = "Parse, validate, and pretty-print JSON strings."
    parameters = {
        "type": "object",
        "properties": {
            "json_string": {"type": "string", "description": "JSON string to parse"},
        },
        "required": ["json_string"],
    }

    async def execute(self, **kwargs: Any) -> str:
        raw = kwargs.get("json_string", "")
        try:
            parsed = json.loads(raw)
            return json.dumps(parsed, indent=2)
        except json.JSONDecodeError as e:
            return f"Invalid JSON: {e}"


class TextAnalyzerTool(BaseTool):
    name = "text_analyzer"
    description = "Analyze text for word count, readability, and key statistics."
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Text to analyze"},
        },
        "required": ["text"],
    }

    async def execute(self, **kwargs: Any) -> str:
        text = kwargs.get("text", "")
        words = re.findall(r"\b\w+\b", text)
        sentences = re.split(r"[.!?]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        avg_word_len = sum(len(w) for w in words) / len(words) if words else 0
        return (
            f"Text Analysis:\n"
            f"- Characters: {len(text)}\n"
            f"- Words: {len(words)}\n"
            f"- Sentences: {len(sentences)}\n"
            f"- Avg word length: {avg_word_len:.1f}\n"
            f"- Unique words: {len(set(w.lower() for w in words))}"
        )


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def get_schemas(self, tool_names: list[str] | None = None) -> list[dict[str, Any]]:
        tools = self._tools.values()
        if tool_names:
            tools = [self._tools[n] for n in tool_names if n in self._tools]
        return [t.to_openai_schema() for t in tools]

    async def execute(self, tool_call: ToolCall) -> ToolResult:
        tool = self.get(tool_call.name)
        if not tool:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                result=f"Unknown tool: {tool_call.name}",
                success=False,
            )
        try:
            result = await tool.execute(**tool_call.arguments)
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                result=result[:8000],
                success=True,
            )
        except Exception as e:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                result=f"Tool error: {e}",
                success=False,
            )


def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for tool_cls in (
        CalculatorTool,
        WebSearchTool,
        CodeExecutorTool,
        DateTimeTool,
        JSONParserTool,
        TextAnalyzerTool,
    ):
        registry.register(tool_cls())
    return registry
