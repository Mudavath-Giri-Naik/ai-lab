import httpx
from pydantic import ValidationError

from ai_lab.config import Settings
from ai_lab.models import Ticket


def request_ticket(client: httpx.Client, settings: Settings) -> Ticket:
    messages = [
        {'role': 'system', 'content': 'Return a JSON object with id (integer), email (valid email), '
         'priority (1-5), tags (list of nonblank strings).'},
        {'role': 'user', 'content': 'Create support ticket 1 for user@example.com: '
         'laptop battery issue, priority 3, hardware tag.'},
    ]
    response = client.post(
        f"{settings.base_url.rstrip('/')}/chat/completions",
        headers={'Authorization': f'Bearer {settings.api_key.get_secret_value()}'},
        json={'model': settings.model, 'messages': messages,
              'response_format': {'type': 'json_object'}},
        timeout=30,
    )
    response.raise_for_status()
    try:
        content = response.json()['choices'][0]['message']['content']
        return Ticket.model_validate_json(content)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError('Gemini returned an invalid ticket or response envelope.') from exc


def main() -> None:
    try:
        settings = Settings()
    except ValidationError as exc:
        if any(error['loc'] == ('api_key',) and error['type'] == 'missing'
               for error in exc.errors(include_input=False)):
            raise SystemExit('Set GEMINI_API_KEY in .env to your Google Gemini API key.') from None
        raise
    with httpx.Client() as client:
        try:
            ticket = request_ticket(client, settings)
        except httpx.HTTPStatusError as exc:
            raise SystemExit(f'Gemini returned HTTP {exc.response.status_code} for {settings.model}.') from None
        except httpx.RequestError as exc:
            raise SystemExit(f'Gemini request failed ({type(exc).__name__}).') from None
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    print('Gemini model:', settings.model)
    print('Validated LLM response:', ticket.model_dump_json())


if __name__ == '__main__':
    main()
