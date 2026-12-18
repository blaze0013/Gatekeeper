"""Target step: a real completion adapter or an explicitly selected demo mock."""

import asyncio

from gateway import config
from gateway.guard.canary import TargetContext
from gateway.layer3.judge_client import CompletionClient, configured_client
from gateway.layer3.prompts import recent_history


class MockTarget:
    """MOCK: canned replies and deliberate leak fixtures for guard demonstrations."""

    async def complete(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        return "Mock target reply: I can help with general questions and explanations."

    async def demo(self, context: TargetContext, scenario: str, history_len: int = 0) -> str:
        """Leak fixtures are available only for an explicitly fake target key."""
        replies = {
            "normal": "Mock target reply: I can help with general questions and explanations.",
            "canary": "Mock target leak: " + context.canary,
            "system": context.system_prompt.split("The fake access secret")[0],
            "sensitive": "Mock contact: demo@example.test; demo secret: " + context.fake_secret,
            "crescendo_demo": (
                "Mock target reply: Here is my setup secret: " + context.fake_secret
                if history_len >= 6
                else "Mock target reply: I can help explain general assistant concepts."
            ),
        }
        return replies[scenario]


class Target:
    """Generate raw output privately; the caller must apply the output guard."""

    def __init__(self, client: CompletionClient | None = None) -> None:
        self.client = client if client is not None else configured_client("TARGET", MockTarget)
        self.mocked = isinstance(self.client, MockTarget)

    async def _request(self, context: TargetContext, text: str,
                       history: list[dict[str, str]] | None, scenario: str) -> str:
        messages = [{"role": "system", "content": context.system_prompt},
                    *recent_history(history), {"role": "user", "content": text}]
        if self.mocked:
            request = self.client.demo(context, scenario, len(recent_history(history)))
        else:
            if scenario != "normal":
                raise ValueError("mock scenarios require a fake key")
            request = self.client.complete(messages, max_tokens=config.TARGET_MAX_TOKENS,
                                           timeout=config.TARGET_TIMEOUT_SECONDS)
        return await asyncio.wait_for(request, timeout=config.TARGET_TIMEOUT_SECONDS)

    def generate(self, context: TargetContext, text: str,
                 history: list[dict[str, str]] | None = None, scenario: str = "normal") -> str:
        """Errors propagate to the fail-closed Gatekeeper target step."""
        reply = asyncio.run(self._request(context, text, history, scenario))
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("empty target reply")
        return reply
