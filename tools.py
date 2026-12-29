import ast
import operator
from typing import Any

# Safe math operators so we never use Python's unsafe eval()
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}

def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return str(int(result) if result.is_integer() else result)
    except Exception as exc:
        return f"Error: {exc}"


# In-memory to-do list
_TODOS: list[dict[str, Any]] = []

def manage_todo(action: str, task: str = "") -> str:
    """Add, list, or complete items on a simple to-do list."""
    action = action.lower().strip()

    if action == "add":
        if not task:
            return "Error: 'task' is required when adding an item."
        _TODOS.append({"task": task, "done": False})
        return f"Added: {task}"

    if action == "list":
        if not _TODOS:
            return "The to-do list is currently empty."
        lines = [
            f"{i + 1}. [{'x' if item['done'] else ' '}] {item['task']}"
            for i, item in enumerate(_TODOS)
        ]
        return "\n".join(lines)

    if action == "complete":
        for item in _TODOS:
            if task.lower() in item["task"].lower():
                item["done"] = True
                return f"Marked complete: {item['task']}"
        return f"Task not found: {task}"

    return f"Unknown action: {action}. Use 'add', 'list', or 'complete'."


# Maps tool names (strings from the LLM) to actual Python functions
TOOL_REGISTRY = {
    "calculate": calculate,
    "manage_todo": manage_todo,
}

# JSON schemas telling the LLM what each tool does and what arguments it expects
TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "calculate",
        "description": "Evaluate a mathematical expression (e.g., '18 * 24 + 7.5').",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression to evaluate.",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "type": "function",
        "name": "manage_todo",
        "description": "Manage the user's to-do list (add, list, or complete tasks).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "list", "complete"],
                    "description": "The action to perform on the to-do list.",
                },
                "task": {
                    "type": "string",
                    "description": "Task description (required for 'add' and 'complete').",
                },
            },
            "required": ["action"],
        },
    },
]