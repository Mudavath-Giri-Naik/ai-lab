import argparse
import subprocess
import sys
import tempfile

from core import ChromaMemory, Desk, Memory, route, token_method, tokens, worker


def local():
    d=Desk('local-test-token',True,'VPN unavailable')
    print('Day 15 | local business logic checks')
    print('search_docs:',d.search_kb('minimum password length'))
    print('search_kb:',d.search_kb('remote access VPN'))
    print('get_ticket:',d.get_ticket('T001'))
    print('Wrong subject:',d.create_ticket('different subject'))
    print('Approved creation:',d.create_ticket('VPN unavailable'))
    print('Repeated creation:',d.create_ticket('VPN unavailable'))
    try: d.auth('wrong-token')
    except PermissionError: print('Incorrect token: rejected')
    print('Read-only scope:',Desk('local-test-token').create_ticket('VPN unavailable'))
    print('Resource:',d.resource())
    m=Memory(); m.add('Employee reports VPN access issue.',{'ticket':'T001','issue':'VPN access'})
    for i in range(30): m.add(f'Turn {i+1}: employee asks for a progress update and repeats troubleshooting details.')
    print('\nContext counts:',token_method())
    for k,v in m.context().items(): print(k,tokens(v))
    print('Serialized total:',m.size(),'Budget:',m.budget,'Recent turns:',len(m.turns),'Facts:',m.facts)
    for q in ('minimum password length','Calculate 12 * 8','remote access VPN'): print('Local routing:',route(q),worker(q,d))

def chroma_write(path):
    m=ChromaMemory(path); m.add('employee1','ticket','Ticket T001 concerns VPN access'); m.add('employee2','ticket','Ticket T999 concerns payroll'); m.close()

def chroma():
    # Write in a separate process so recall proves data persisted on disk, not in a cached client.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as p:
        subprocess.run([sys.executable,__file__,'chroma-write',p],check=True,timeout=120)
        print('Writer process finished; reopening persisted store in a fresh process')
        b=ChromaMemory(p)
        try:
            result=b.recall('employee1','VPN ticket'); print('Reopened memory:',result)
            other=b.recall('employee2','payroll ticket'); print('Owner-scoped recall for employee2:',other)
            assert 'T001' in result[0] and 'T999' not in result[0]
            assert 'T999' in other[0] and 'T001' not in other[0]
        finally: b.close()
        print('Persistent Chroma memory recall: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['local','chroma','chroma-write']); p.add_argument('path',nargs='?'); a=p.parse_args()
    chroma_write(a.path) if a.mode=='chroma-write' else {'local':local,'chroma':chroma}[a.mode]()
