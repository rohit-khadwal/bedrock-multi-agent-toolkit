import json
from .client import BedrockClient
from .session import TenantSession
from .tools import get_tool_specs, dispatch_tool


class Agent:
    """
    Agentic loop over AWS Bedrock Converse API.

    Supports:
    - Multi-turn conversation with per-tenant session isolation
    - Tool use (function calling) via the @tool decorator
    - Automatic tool dispatch and result injection
    - Configurable max iterations to prevent runaway loops
    """

    def __init__(
        self,
        client: BedrockClient,
        model: str = "claude-3-5-sonnet",
        max_iterations: int = 10,
        temperature: float = 0.0,
    ):
        self._client = client
        self._model_id = client.resolve_model_id(model)
        self._max_iterations = max_iterations
        self._temperature = temperature

    def run(self, session: TenantSession, user_input: str) -> str:
        """
        Run one user turn through the agentic loop.
        Returns the final text response after all tool calls are resolved.
        """
        session.add_user_message(user_input)
        tool_specs = get_tool_specs()

        for _ in range(self._max_iterations):
            kwargs = {
                "modelId": self._model_id,
                "system": [{"text": session.system_prompt}],
                "messages": session.messages,
                "inferenceConfig": {"temperature": self._temperature},
            }
            if tool_specs:
                kwargs["toolConfig"] = {"tools": [{"toolSpec": s} for s in tool_specs]}

            response = self._client.runtime.converse(**kwargs)
            stop_reason = response["stopReason"]
            output_message = response["output"]["message"]

            if stop_reason == "end_turn":
                text = self._extract_text(output_message)
                session.add_assistant_message(text)
                return text

            if stop_reason == "tool_use":
                tool_results = []
                for block in output_message["content"]:
                    if block.get("type") != "toolUse":
                        continue
                    try:
                        result = dispatch_tool(block["name"], block["input"])
                        tool_results.append({
                            "toolUseId": block["toolUseId"],
                            "content": [{"text": json.dumps(result)}],
                        })
                    except Exception as exc:
                        tool_results.append({
                            "toolUseId": block["toolUseId"],
                            "content": [{"text": f"Error: {exc}"}],
                            "status": "error",
                        })

                session._messages.append(output_message)
                session._messages.append({
                    "role": "user",
                    "content": [{"toolResult": r} for r in tool_results],
                })
                continue

            break

        return "[Agent reached max iterations without a final response]"

    @staticmethod
    def _extract_text(message: dict) -> str:
        return " ".join(
            block["text"]
            for block in message.get("content", [])
            if isinstance(block, dict) and "text" in block
        )
