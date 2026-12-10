import asyncio
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage, ToolMessage

from app.workflow import Plan, Review, build_workflow


async def test_fanout_and_one_revised_attempt_preserve_evidence():
    started = set()
    both_running = asyncio.Event()

    async def specialist(role):
        started.add(role)
        if len(started) == 2:
            both_running.set()
        await asyncio.wait_for(both_running.wait(), 1)
        return {
            "messages": [ToolMessage(content="confirmed", tool_call_id="id", name=role), AIMessage(content="analysis")]
        }

    planner, reviewer = AsyncMock(), AsyncMock()
    planner.ainvoke.return_value = Plan(roles=["budget", "rewards", "budget"])
    reviewer.ainvoke.return_value = Review(retry_role="rewards", feedback="Check the supplied rates.")
    budget, rewards = AsyncMock(), AsyncMock()

    async def run_budget(*args):
        return await specialist("budget")

    async def run_rewards(*args):
        out = await specialist("rewards")
        if rewards.ainvoke.await_count == 1:
            raise TimeoutError()
        return out

    budget.ainvoke.side_effect = run_budget
    rewards.ainvoke.side_effect = run_rewards
    graph = build_workflow(planner, {"budget": budget, "rewards": rewards}, reviewer)
    state = await graph.ainvoke({"goal": "Check budget and rewards"})
    assert [f["role"] for f in state["findings"]] == ["budget", "rewards", "rewards"]
    assert [f["failed"] for f in state["findings"]] == [False, True, False]
    assert state["findings"][2]["evidence"][0]["output"] == "confirmed"
    assert "Check the supplied rates" in str(rewards.ainvoke.call_args)
    reviewer.ainvoke.assert_awaited_once()


async def test_reviewer_outage_keeps_first_pass():
    planner, reviewer = AsyncMock(), AsyncMock()
    planner.ainvoke.return_value = Plan(roles=[])
    reviewer.ainvoke.side_effect = TimeoutError()
    state = await build_workflow(planner, {}, reviewer).ainvoke({"goal": "Hello"})
    assert state["findings"] == [] and "unavailable" in state["review"].feedback
