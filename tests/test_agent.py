import pytest
from unittest.mock import MagicMock
from bedrock_toolkit import Agent, TenantSession
from bedrock_toolkit.client import BedrockClient
from bedrock_toolkit.tools import tool, dispatch_tool


@pytest.fixture
def mock_client():
    client = MagicMock(spec=BedrockClient)
    client.resolve_model_id.return_value = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    return client


@pytest.fixture
def session():
    return TenantSession(tenant_id="test-tenant-123")


def test_tenant_session_isolation():
    s1 = TenantSession(tenant_id="tenant-a")
    s2 = TenantSession(tenant_id="tenant-b")
    s1.add_user_message("hello from A")
    assert len(s1.messages) == 1
    assert len(s2.messages) == 0


def test_session_key_is_deterministic():
    s = TenantSession(tenant_id="stable-id")
    assert s.session_key == s.session_key


def test_history_trimming():
    s = TenantSession(tenant_id="trim-test", max_history=4)
    for i in range(10):
        s.add_user_message(f"msg {i}")
    assert len(s.messages) == 4


def test_tool_dispatch():
    @tool(description="Add two numbers")
    def add(a: int, b: int) -> dict:
        return {"result": a + b}

    result = dispatch_tool("add", {"a": 3, "b": 4})
    assert result == {"result": 7}


def test_agent_end_turn(mock_client, session):
    mock_client.runtime.converse.return_value = {
        "stopReason": "end_turn",
        "output": {
            "message": {
                "content": [{"text": "Hello, how can I help?"}]
            }
        },
    }
    agent = Agent(mock_client)
    response = agent.run(session, "hi")
    assert response == "Hello, how can I help?"
