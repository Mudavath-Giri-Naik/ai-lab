"""LangGraph port, using ToolNode and a conditional edge."""

from agent import Helpdesk
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def build_graph(desk, model=None):
    @tool
    def check_ticket(ticket_id: str) -> dict:
        """Read the status of an IT ticket."""
        return desk.execute("check_ticket", {"ticket_id": ticket_id})

    @tool
    def reset_password(username: str) -> dict:
        """Request password reset; requires trusted approval."""
        return desk.execute("reset_password", {"username": username})

    @tool
    def create_ticket(subject: str) -> dict:
        """Create an IT ticket; requires trusted approval."""
        return desk.execute("create_ticket", {"subject": subject})

    tools = [check_ticket, reset_password, create_ticket]

    def agent(state):
        messages = state["messages"]
        if sum(isinstance(m, AIMessage) for m in messages) >= 4:
            return {"messages": [AIMessage(content="Step limit reached")]}
        if model is not None:
            return {"messages": [model.bind_tools(tools).invoke(messages)]}
        if len(messages) == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "check_ticket",
                                "args": {"ticket_id": "T001"},
                                "id": "call1",
                            }
                        ],
                    )
                ]
            }
        return {
            "messages": [AIMessage(content="Ticket lookup completed; see tool result.")]
        }

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


if __name__ == "__main__":
    desk = Helpdesk()
    g = build_graph(desk)
    for event in g.stream(
        {"messages": [HumanMessage(content="Check T001")]},
        config={"recursion_limit": 12},
    ):
        print(event)
    assert desk.events[0]["observation"]["status"] == "ok"
    print("LangGraph ToolNode and conditional edge: passed (scripted model fixture)")
