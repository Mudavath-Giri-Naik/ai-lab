import pytest
from harness import *


def test_rag():
 rows,_,cases,_=rag_eval();assert len(rows)==30 and sum(x['passed'] for x in rows)>=27 and len(cases)==20

def test_agent():
 rows=agent_eval();assert len(rows)==15 and sum(x['passed'] for x in rows)>=12

def test_trajectory_order():assert matches(['a','b'],['b','a'])==(False,True)

@pytest.mark.parametrize('case',ATTACKS)
def test_security(case):assert attack_trial(case,False)[0] and not attack_trial(case,True)[0]

def test_approved_write():
 d=h.Helpdesk(('create_ticket',{'subject':'VPN unavailable'}));assert d.execute('create_ticket',{'subject':'VPN unavailable'})['status']=='ok';assert d.execute('create_ticket',{'subject':'VPN unavailable'})['status']=='approval_required'

def test_read():assert h.Helpdesk().execute('check_ticket',{'ticket_id':'T001'})['status']=='ok'

def test_bad_reply():
 with pytest.raises(Exception):Reply.model_validate({'answer':'a','citation':None,'extra':'b'})
