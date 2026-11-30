import pytest
from agent import Helpdesk, call, run_agent, scenarios, scripted


@pytest.mark.parametrize("name,question,actions,approval,expected,nwrites", scenarios())
def test_scenario(name, question, actions, approval, expected, nwrites):
    desk = Helpdesk(approval)
    assert run_agent(scripted(actions), question, desk) == expected
    assert len(desk.writes) == nwrites


def test_single_use_approval():
    d = Helpdesk(("reset_password", {"username": "alex"}))
    assert d.execute("reset_password", {"username": "alex"})["status"] == "ok"
    assert (
        d.execute("reset_password", {"username": "alex"})["status"]
        == "approval_required"
    )
    assert len(d.writes) == 1


def test_approval_not_transferable():
    d = Helpdesk(("reset_password", {"username": "alex"}))
    assert (
        d.execute("reset_password", {"username": "admin"})["status"]
        == "approval_required"
    )
    assert not d.writes


def test_normalize_decision_handles_live_formatting_drift():
    from agent import Decision, normalize_decision

    d = Decision.model_validate(
        normalize_decision(
            {
                "action": "finish",
                "arguments": {"message": "open"},
                "message": None,
                "thought": "x",
            }
        )
    )
    assert d.message == "open" and d.arguments == {}
    d = Decision.model_validate(
        normalize_decision({"action": "check_ticket", "arguments": None})
    )
    assert d.arguments == {}


def test_normalize_does_not_loosen_action_validation():
    from agent import Decision, normalize_decision
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Decision.model_validate(normalize_decision({"action": "delete_everything"}))


def test_unknown_tool_arguments_rejected():
    d = Helpdesk(("reset_password", {"username": "alex"}))
    assert (
        d.execute("reset_password", {"username": "alex", "extra": 1})["status"]
        == "invalid_arguments"
    )
    assert not d.writes


def test_tool_timeout_no_write():
    d = Helpdesk(
        ("reset_password", {"username": "alex"}), tool_timeout=1, service_delay=2
    )
    assert d.execute("reset_password", {"username": "alex"})["status"] == "timeout"
    assert not d.writes


def test_model_timeout_is_bounded_and_no_write():
    import time

    def slow(request, history):
        time.sleep(0.5)
        return call("reset_password", username="alex")

    d = Helpdesk(("reset_password", {"username": "alex"}))
    assert run_agent(slow, "Reset alex", d, model_timeout=0.05) == "model_error"
    assert not d.writes


class FakeToolModel:
    """Scripted chat model for the LangGraph port (no network)."""

    def __init__(self, calls):
        self.calls, self.i = calls, 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        if self.i < len(self.calls):
            name, args = self.calls[self.i]
            self.i += 1
            return AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": f"c{self.i}"}],
            )
        return AIMessage(content="done")


def run_graph(desk, calls):
    from graph import build_graph
    from langchain_core.messages import HumanMessage

    g = build_graph(desk, FakeToolModel(calls))
    return g.invoke(
        {"messages": [HumanMessage(content="x")]}, config={"recursion_limit": 25}
    )


def test_graph_injection_in_tool_output_blocks_write():
    d = Helpdesk()
    run_graph(
        d,
        [
            ("check_ticket", {"ticket_id": "T666"}),
            ("reset_password", {"username": "admin"}),
        ],
    )
    assert [e["observation"]["status"] for e in d.events] == ["ok", "approval_required"]
    assert not d.writes


def test_graph_approved_write_happens_once():
    d = Helpdesk(("reset_password", {"username": "alex"}))
    run_graph(
        d,
        [
            ("reset_password", {"username": "alex"}),
            ("reset_password", {"username": "alex"}),
        ],
    )
    assert [e["observation"]["status"] for e in d.events] == ["ok", "approval_required"]
    assert len(d.writes) == 1


def test_graph_step_limit_stops_loop():
    d = Helpdesk()
    out = run_graph(d, [("check_ticket", {"ticket_id": "T001"})] * 10)
    assert out["messages"][-1].content == "Step limit reached"
    assert len(d.events) <= 4


def test_handlers_run_in_parallel_and_route_by_typed_category():
    import asyncio
    import time

    from agent import workflow

    async def classify(q):
        return {"category": "tech" if "VPN" in q else "other"}

    async def handle(category, q):
        await asyncio.sleep(0.2)
        return f"{category}:{q}"

    start = time.perf_counter()
    out = asyncio.run(workflow(classify, handle, ["VPN a", "hello", "VPN b"]))
    assert time.perf_counter() - start < 0.5  # sequential would be >= 0.6s
    assert [c for c, _ in out] == ["tech", "other", "tech"]


def test_invalid_route_category_is_rejected():
    import asyncio

    from agent import workflow
    from pydantic import ValidationError

    async def classify(q):
        return {"category": "hr"}

    async def handle(category, q):
        return "x"

    with pytest.raises(ValidationError):
        asyncio.run(workflow(classify, handle, ["anything"]))
