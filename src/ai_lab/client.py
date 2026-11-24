import asyncio

import httpx

from ai_lab.models import Ticket


async def fetch_ticket(client: httpx.AsyncClient, url: str) -> Ticket:
    for attempt in range(3):
        try:
            response = await client.get(url, timeout=5.0)
            response.raise_for_status()
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            await asyncio.sleep(0.1 * 2**attempt)
        else:
            return Ticket.model_validate(response.json())
    raise RuntimeError('Unreachable')
