import asyncio

import httpx
import pytest
from pydantic import ValidationError

from ai_lab.client import fetch_ticket
from ai_lab.config import Settings
from ai_lab.models import Ticket

GOOD = {'id': 1, 'email': 'user@example.com', 'priority': 3, 'tags': ['hardware']}


def test_valid():
    assert Ticket(**GOOD).priority == 3


def test_priority():
    with pytest.raises(ValidationError):
        Ticket(**(GOOD | {'priority': 6}))


def test_tags():
    with pytest.raises(ValidationError):
        Ticket(**(GOOD | {'tags': [' ']}))


def test_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_gemini_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GEMINI_API_KEY', 'test-key')
    monkeypatch.delenv('GEMINI_BASE_URL', raising=False)
    monkeypatch.delenv('GEMINI_MODEL', raising=False)
    settings = Settings(_env_file=None)
    assert settings.base_url == 'https://generativelanguage.googleapis.com/v1beta/openai/'
    assert settings.model == 'gemini-2.5-flash'


def run(handler):
    async def main():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_ticket(client, 'https://example.test/ticket')
    return asyncio.run(main())


def test_success():
    assert run(lambda r: httpx.Response(200, json=GOOD)).id == 1


def test_retry():
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(503) if len(attempts) == 1 else httpx.Response(200, json=GOOD)
    assert run(handler).id == 1
    assert len(attempts) == 2


def test_timeout():
    attempts = []

    def handler(request):
        attempts.append(1)
        raise httpx.ReadTimeout('test', request=request)
    with pytest.raises(httpx.ReadTimeout):
        run(handler)
    assert len(attempts) == 3


def test_invalid_response():
    with pytest.raises(ValidationError):
        run(lambda r: httpx.Response(200, json={'id': 1}))
