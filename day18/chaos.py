import asyncio

from app import Ask, Engine, Transient


async def main():
    q=Ask(question='How many annual leave days are provided?')
    calls=[]
    async def recover(m,q,c):
        calls.append(m)
        if len(calls)==1: raise Transient(429,.01)
        return {'answer':'18 days','citation':'annual_leave:1'}
    print('429 injection -> retry ->', (await Engine(recover,base=.01).solve(q)).mode,flush=True)
    async def fallback(m,q,c):
        if m=='primary': raise Transient(500)
        return {'answer':'18 days','citation':'annual_leave:1'}
    print('Primary 500 injection ->', (await Engine(fallback,base=.01).solve(q)).mode,flush=True)
    async def outage(*args): raise Transient(500)
    e=Engine(outage,base=.01)
    for i in range(3):
        r=await e.solve(q); print(f'Outage {i+1}: {r.mode}; citation={r.citation}',flush=True)
    print('Circuit open:',e.circuits['primary'].open_until>0,flush=True)
    async def slow(*args): await asyncio.sleep(1)
    print('Timeout injection ->',(await Engine(slow,timeout=.01,attempts=1).solve(q)).mode,flush=True)
asyncio.run(main())
