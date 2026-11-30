"""Measure the plain-Python loop against the LangGraph port (code lines, counted from the source)."""

import ast
from pathlib import Path

HERE = Path(__file__).parent


def code_lines(lines: list[str]) -> int:
    return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))


def measure(path: str, names: set[str]) -> dict[str, int]:
    src = (HERE / path).read_text(encoding="utf-8")
    lines = src.splitlines()
    return {
        n.name: code_lines(lines[n.lineno - 1 : n.end_lineno])
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        and n.name in names
    }


def main() -> None:
    loop = measure("agent.py", {"run_agent", "scripted"})
    graph = measure("graph.py", {"build_graph"})
    print("Code lines (non-blank, non-comment), ruff-formatted source")
    print(f"Plain Python loop : {sum(loop.values())}  {loop}")
    print(f"LangGraph port    : {sum(graph.values())}  {graph}")
    wiring = (
        "StateGraph(",
        "add_node",
        "add_edge",
        "add_conditional_edges",
        ".compile(",
    )
    src = (HERE / "graph.py").read_text(encoding="utf-8").splitlines()
    print(f"Graph wiring statements: {sum(any(k in ln for k in wiring) for ln in src)}")
    for f in ("agent.py", "graph.py", "test_agent.py"):
        print(
            f"{f:14} total code lines: {code_lines((HERE / f).read_text(encoding='utf-8').splitlines())}"
        )


if __name__ == "__main__":
    main()
