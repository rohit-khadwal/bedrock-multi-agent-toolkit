import inspect
import functools
from typing import Callable, Any


_REGISTRY: dict[str, dict] = {}


def tool(name: str = None, description: str = ""):
    """
    Decorator to register a Python function as a Bedrock tool.

    Usage:
        @tool(description="Get the current stock price for a ticker symbol")
        def get_stock_price(ticker: str) -> dict:
            ...
    """
    def decorator(fn: Callable) -> Callable:
        tool_name = name or fn.__name__
        sig = inspect.signature(fn)
        properties = {}
        required = []

        for param_name, param in sig.parameters.items():
            annotation = param.annotation
            prop = {"type": "string"}
            if annotation == int:
                prop = {"type": "integer"}
            elif annotation == float:
                prop = {"type": "number"}
            elif annotation == bool:
                prop = {"type": "boolean"}
            properties[param_name] = prop
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        _REGISTRY[tool_name] = {
            "function": fn,
            "spec": {
                "name": tool_name,
                "description": description or fn.__doc__ or "",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    }
                },
            },
        }
        fn._tool_name = tool_name
        return fn

    return decorator


def get_tool_specs() -> list[dict]:
    return [v["spec"] for v in _REGISTRY.values()]


def dispatch_tool(name: str, input_data: dict) -> Any:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown tool: {name}")
    return _REGISTRY[name]["function"](**input_data)
