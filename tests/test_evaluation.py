import json
import os
from unittest.mock import AsyncMock

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.evaluation.__main__ import FIXES, Grade, grade_case, retrieval_report, summarize
from app.evaluation.cases import CASES


class BudgetTestModel(BaseChatModel):
    """Script only the provider boundary; LangChain and the MCP client execute the tool."""

    @property
    def _llm_type(self):
        return "scripted-budget-fixture"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if messages[-1].type == "tool":
            msg = AIMessage(content=messages[-1].text)
        else:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_budget_guardrail",
                        "id": "call1",
                        "args": {"monthly_limit": 250, "spent_so_far": 275, "days_remaining": 5},
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.skipif(not os.getenv("TEST_MINILM"), reason="requires cached MCP embedding model")
async def test_stateful_agent_with_real_mcp_and_grader_evidence(tmp_path, monkeypatch):
    from langchain_mcp_adapters.tools import load_mcp_tools
    from mcp.shared.memory import create_connected_server_and_client_session

    from app.agent import build_agent
    from app.config import Settings
    from app.mcp_server.server import finance_server
    from app.memory.backend import open_memory
    from app.memory.tools import make_memory_tools

    settings = Settings(sqlite_dir=tmp_path, embed_dims=16)
    monkeypatch.setattr("app.agent.build_model", lambda settings: BudgetTestModel())
    judge = AsyncMock()
    judge.ainvoke.return_value = Grade(**dict.fromkeys(FIXES, 5), evidence_note="Fixture grade.")
    async with (
        finance_server() as server,
        create_connected_server_and_client_session(server) as session,
        open_memory(settings, DeterministicFakeEmbedding(size=16)) as (saver, store),
    ):
        tools = await load_mcp_tools(session)
        agent = build_agent(settings, tools + make_memory_tools(), saver, store)
        case = next(c for c in CASES if c.id == "overspent")
        cfg = {"configurable": {"user_id": "fixture", "thread_id": "fixture:one"}}
        result = await grade_case(agent, judge, case, cfg, 10)
    assert "$25.00" in result["answer"]
    assert result["evidence"][0]["tool"] == "calculate_budget_guardrail"
    payload = json.loads(judge.ainvoke.call_args.args[0][1][1])
    assert "$25.00" in str(payload["evidence"])
    assert summarize([result, {"id": "outage", "error": "TimeoutError"}])["correctness"] == 2.5


@pytest.mark.skipif(not os.getenv("TEST_MINILM"), reason="requires cached MiniLM")
def test_retrieval_eval():
    from app.knowledge.retrieval import Encoder, LocalIndex, model_directory

    report = retrieval_report(LocalIndex(Encoder(model_directory())))
    assert report["queries"] == 11
    assert report["abstention_rate"] >= 2 / 3
    assert report["hit_at_1"] >= 0.8 and report["mrr_at_3"] >= 0.9


@pytest.mark.skipif(not os.getenv("TEST_MINILM"), reason="requires cached MCP embedding model")
async def test_model_failover_keeps_tool_evidence(monkeypatch):
    from langchain_mcp_adapters.tools import load_mcp_tools
    from mcp.shared.memory import create_connected_server_and_client_session

    from app.agent import build_agent, tool_calls_this_turn
    from app.config import Settings
    from app.mcp_server.server import finance_server

    class Unavailable(BudgetTestModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise TimeoutError("primary unavailable")

    monkeypatch.setattr(
        "app.agent.build_model", lambda settings, name=None: BudgetTestModel() if name else Unavailable()
    )
    async with finance_server() as server, create_connected_server_and_client_session(server) as session:
        agent = build_agent(Settings(fallback_model="fixture-backup"), await load_mcp_tools(session), None, None)
        out = await agent.ainvoke({"messages": [("user", "Limit $250, spent $275, 5 days left.")]})
    assert tool_calls_this_turn(out) == ["calculate_budget_guardrail"]
    assert "$25.00" in out["messages"][-1].text


def test_calibration_aligns_case_ids_and_preserves_direction():
    from app.evaluation.calibrate import compare

    human = {**dict.fromkeys(FIXES, 4), "evidence_note": "Human fixture."}
    judged = {**human, "grounding": 2}
    report = {"runs": {"baseline": {"cases": [{"id": "compound", "grade": judged}]}}}
    summary = compare(report, {"compound": human})
    assert summary["judge_minus_human"]["compound"]["grounding"] == -2
    assert summary["mean_absolute_difference"]["grounding"] == 2
    with pytest.raises(ValueError, match="No graded baseline"):
        compare(report, {"unmatched": human})
