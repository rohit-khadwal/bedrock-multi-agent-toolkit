import hashlib
from dataclasses import dataclass, field


@dataclass
class TenantSession:
    """
    Encapsulates per-tenant state: message history, system prompt,
    and a data isolation boundary so tenants never share context.

    Inspired by the multi-tenant isolation pattern used when integrating
    AWS Bedrock into regulated financial workflows at Wells Fargo.
    """

    tenant_id: str
    system_prompt: str = "You are a helpful assistant."
    max_history: int = 20
    _messages: list = field(default_factory=list, repr=False)

    @property
    def session_key(self) -> str:
        return hashlib.sha256(self.tenant_id.encode()).hexdigest()[:16]

    def add_user_message(self, content: str):
        self._messages.append({"role": "user", "content": [{"text": content}]})
        self._trim()

    def add_assistant_message(self, content: str):
        self._messages.append({"role": "assistant", "content": [{"text": content}]})
        self._trim()

    def _trim(self):
        if len(self._messages) > self.max_history:
            self._messages = self._messages[-self.max_history:]

    @property
    def messages(self) -> list:
        return list(self._messages)

    def clear(self):
        self._messages.clear()

    def to_dict(self) -> dict:
        return {
            "tenant_id": self.tenant_id,
            "session_key": self.session_key,
            "message_count": len(self._messages),
        }
