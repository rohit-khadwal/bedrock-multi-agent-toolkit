from typing import Iterator
from .client import BedrockClient
from .session import TenantSession


def stream_response(
    client: BedrockClient,
    session: TenantSession,
    user_input: str,
    model: str = "claude-3-5-sonnet",
    print_to_stdout: bool = False,
) -> Iterator[str]:
    """
    Stream tokens from Bedrock Converse Stream API.
    Yields each text chunk as it arrives.
    """
    session.add_user_message(user_input)
    model_id = client.resolve_model_id(model)

    response = client.runtime.converse_stream(
        modelId=model_id,
        system=[{"text": session.system_prompt}],
        messages=session.messages,
        inferenceConfig={"temperature": 0.0},
    )

    full_response = []
    for event in response["stream"]:
        if "contentBlockDelta" in event:
            chunk = event["contentBlockDelta"]["delta"].get("text", "")
            if chunk:
                full_response.append(chunk)
                if print_to_stdout:
                    print(chunk, end="", flush=True)
                yield chunk

    if print_to_stdout:
        print()

    session.add_assistant_message("".join(full_response))
