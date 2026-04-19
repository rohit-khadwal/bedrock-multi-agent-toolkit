"""
Demonstrates tenant isolation: two tenants share an Agent instance
but their conversation histories never bleed across session boundaries.
"""
from bedrock_toolkit import BedrockClient, Agent, TenantSession, tool

client = BedrockClient(region="us-east-1")
agent = Agent(client)


@tool(description="Look up account balance for a given account ID")
def get_account_balance(account_id: str) -> dict:
    # Stub — replace with real data source
    return {"account_id": account_id, "balance": 10_000.00, "currency": "USD"}


tenant_a = TenantSession(
    tenant_id="bank-account-001",
    system_prompt="You assist with account inquiries. Use the get_account_balance tool when asked.",
)
tenant_b = TenantSession(
    tenant_id="bank-account-002",
    system_prompt="You assist with loan inquiries.",
)

r1 = agent.run(tenant_a, "What is the balance for account ACC-001?")
r2 = agent.run(tenant_b, "What loan products are available?")

print(f"Tenant A [{tenant_a.session_key}]:\n{r1}\n")
print(f"Tenant B [{tenant_b.session_key}]:\n{r2}\n")
print("Session stats:", tenant_a.to_dict(), tenant_b.to_dict())
