# bedrock-multi-agent-toolkit

Multi-tenant AWS Bedrock agent toolkit with tool use, streaming, and per-tenant session isolation — patterns battle-tested in regulated financial environments.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Your Application                    │
│                                                         │
│  TenantSession(A) ──┐                                   │
│  TenantSession(B) ──┤──► Agent ──► BedrockClient        │
│  TenantSession(C) ──┘       │         │                 │
│                             │         ▼                 │
│                        @tool funcs  boto3               │
│                        (dispatch)   bedrock-runtime     │
└─────────────────────────────────────────────────────────┘

Each TenantSession is isolated by a SHA-256 session key.
No message history is ever shared between tenants.
```

## Features

- **Multi-tenant isolation** — each `TenantSession` maintains its own message history; tenants are isolated by a deterministic SHA-256 session key
- **Tool use** — register any Python function as a Bedrock tool with a single `@tool` decorator; the agent automatically dispatches calls and injects results
- **Agentic loop** — handles `tool_use` → dispatch → re-invoke cycle with configurable max iterations
- **Streaming** — `stream_response()` yields tokens as they arrive via Converse Stream API
- **Cross-account support** — `BedrockClient` accepts a `role_arn` for assuming IAM roles in other AWS accounts

## Supported Models

| Alias | Model ID |
|-------|----------|
| `claude-3-5-sonnet` | `anthropic.claude-3-5-sonnet-20241022-v2:0` |
| `claude-3-haiku` | `anthropic.claude-3-haiku-20240307-v1:0` |
| `titan-text` | `amazon.titan-text-premier-v1:0` |

Pass any full Bedrock model ID directly if not listed above.

## Installation

```bash
pip install -r requirements.txt
```

Requires AWS credentials with `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` permissions.

## Quickstart

```python
from bedrock_toolkit import BedrockClient, Agent, TenantSession, tool

# Register a tool
@tool(description="Get current account balance")
def get_balance(account_id: str) -> dict:
    return {"account_id": account_id, "balance": 50_000.00}

# Create client and agent
client = BedrockClient(region="us-east-1")
agent  = Agent(client, model="claude-3-5-sonnet")

# Per-tenant session — history never leaks across tenants
session = TenantSession(
    tenant_id="customer-12345",
    system_prompt="You are a banking assistant. Use tools to answer account questions.",
)

response = agent.run(session, "What is the balance for account ACC-001?")
print(response)
```

## Multi-Tenant Demo

```python
tenant_a = TenantSession(tenant_id="acct-001", system_prompt="Account inquiries only.")
tenant_b = TenantSession(tenant_id="acct-002", system_prompt="Loan inquiries only.")

# Completely isolated — no shared state
r1 = agent.run(tenant_a, "What services are available?")
r2 = agent.run(tenant_b, "What loan products do you offer?")
```

## Streaming

```python
from bedrock_toolkit.streaming import stream_response

for chunk in stream_response(client, session, "Explain liquidity risk", print_to_stdout=True):
    pass  # chunks streamed to stdout in real-time
```

## Testing

```bash
pytest tests/ -v
```

## Production Notes

This toolkit was inspired by the AWS Bedrock integration built at Wells Fargo to enable secure, compliant generative AI within regulated financial workflows. Key production concerns addressed:

- **Multi-tenant data isolation** — session keys prevent cross-tenant context bleed
- **Cross-account role assumption** — workloads in one AWS account invoke Bedrock in another via STS
- **Configurable iteration limits** — prevents runaway agentic loops in production
