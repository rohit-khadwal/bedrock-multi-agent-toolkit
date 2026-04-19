"""
Simple single-tenant chat example using BedrockClient + Agent.
Requires AWS credentials with bedrock:InvokeModel permission.
"""
from bedrock_toolkit import BedrockClient, Agent, TenantSession

client = BedrockClient(region="us-east-1")
agent = Agent(client, model="claude-3-5-sonnet")
session = TenantSession(tenant_id="user-001", system_prompt="You are a concise assistant.")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ("exit", "quit"):
        break
    response = agent.run(session, user_input)
    print(f"Assistant: {response}\n")
