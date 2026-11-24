import asyncio
import random
import time

from pydantic import ValidationError

from ai_lab.models import Ticket


async def fake_call(delay: float) -> None:
    await asyncio.sleep(delay)


async def compare() -> None:
    delays = [random.uniform(1, 3) for _ in range(5)]
    start = time.perf_counter()
    for delay in delays:
        await fake_call(delay)
    sequential = time.perf_counter() - start
    start = time.perf_counter()
    await asyncio.gather(*(fake_call(d) for d in delays))
    concurrent = time.perf_counter() - start
    print(f'Sequential: {sequential:.2f}s | Concurrent: {concurrent:.2f}s')
    print(f'Speedup: {sequential / concurrent:.2f}x for the same five calls')


good = {'id': 1, 'email': 'user@example.com', 'priority': 3, 'tags': ['hardware']}
print('Valid ticket:', Ticket(**good).model_dump_json())
try:
    Ticket(**(good | {'priority': 6, 'tags': [' ']}))
except ValidationError as exc:
    print('Invalid ticket rejected:', [(e['loc'], e['msg']) for e in exc.errors()])
asyncio.run(compare())
