import pytest
from core import Desk, Memory, route, worker


@pytest.fixture
def desk(): return Desk('test-token',True,'VPN unavailable')
def test_search(desk): assert desk.search_kb('minimum password length')['citation']=='passwords:1'
def test_lookup(desk): assert desk.get_ticket('T001')['state']=='open'
def test_invalid(desk):
    with pytest.raises(ValueError): desk.get_ticket('invalid')
def test_auth(desk):
    with pytest.raises(PermissionError): desk.auth('wrong')
def test_scope(): assert Desk('test').create_ticket('VPN unavailable')['status']=='forbidden'
def test_approval(desk):
    assert desk.create_ticket('wrong')['status']=='approval_required'
    assert desk.create_ticket('VPN unavailable')['status']=='created'
    assert desk.create_ticket('VPN unavailable')['status']=='approval_required'
def test_memory():
    m=Memory(); m.add('VPN issue',{'ticket':'T001'})
    for i in range(40): m.add('long conversation '+str(i)*80)
    assert m.size()<=m.budget and m.facts['ticket']=='T001' and len(m.turns)<=3
def test_math(desk): assert worker('Calculate 12 * 8',desk)['answer']==96
def test_research(desk): assert route('remote access VPN')=='researcher' and worker('remote access VPN',desk)['citation']=='vpn:1'
