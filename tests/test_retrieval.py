import os

import numpy as np
import pytest

from app.knowledge.retrieval import Encoder, LocalIndex, Passage, model_directory


def test_cosine_threshold_order_and_limit():
    index = LocalIndex.__new__(LocalIndex)
    index.encoder = type("Encoder", (), {"encode": lambda self, texts: np.array([[1, 0]])})()
    index.passages = [Passage(key, key) for key in ("weak", "best", "second")]
    index.vectors = np.array([[0, 1], [1, 0], [0.8, 0.6]])
    assert [p.citation for p in index.search("q")] == ["best", "second"]
    assert index.search("q", 1) == index.passages[1:2]
    assert index.search(" ") == []


@pytest.mark.skipif(not os.getenv("TEST_MINILM"), reason="requires cached MiniLM model")
def test_real_encoder_and_chunk_overlap():
    encoder = Encoder(model_directory())
    chunks = encoder.passages("budget", " ".join(f"expense {i}" for i in range(130)))
    assert len(chunks) > 1
    assert chunks[0].text.split()[-4:-1] != []
    assert " ".join(chunks[0].text.split()[-4:-1]) in chunks[1].text
    vectors = encoder.encode(["groceries", "saving for unexpected expenses"])
    assert vectors.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    index = LocalIndex(encoder)
    assert index.search("How should I prepare for an unexpected loss of income?")[0].citation == "emergency_fund.1"


@pytest.mark.skipif(not os.getenv("TEST_MINILM"), reason="requires cached MiniLM model")
async def test_mcp_discovers_and_runs_tools():
    from mcp.shared.memory import create_connected_server_and_client_session

    from app.mcp_server.server import finance_server

    async with finance_server() as server, create_connected_server_and_client_session(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert "ctx" not in tools["retrieve_finance_guidance"].inputSchema["properties"]
        result = await client.call_tool("retrieve_finance_guidance", {"query": "How do I compare cash back rewards?"})
        assert not result.isError and "card_rewards.1" in str(result.content)
        budget = await client.call_tool("calculate_budget_guardrail", {
            "monthly_limit": 400, "spent_so_far": 260, "days_remaining": 14,
        })
        assert not budget.isError and "$10.00/day" in str(budget.content)
