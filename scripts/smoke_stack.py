"""Run inside the disposable Compose stack created by verify_stack.sh."""

import asyncio
import uuid

from langchain_core.embeddings import Embeddings
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import get_settings
from app.memory.backend import open_memory
from app.memory.tools import delete_user_memories, save_memory_core, search_memories_core


class FixtureEmbedding(Embeddings):
    def embed_query(self, text):
        return [1.0] + [0.0] * (get_settings().embed_dims - 1)

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


async def smoke():
    settings = get_settings()
    client = MultiServerMCPClient({"ledger": {"transport": "streamable_http", "url": settings.mcp_url}})
    tools = {t.name: t for t in await client.get_tools()}
    hit = await tools["retrieve_finance_guidance"].ainvoke({"query": "cash back rewards"})
    assert "card_rewards.1" in str(hit)
    async with open_memory(settings, FixtureEmbedding()) as (_, store):
        user = f"smoke-{uuid.uuid4().hex}"
        await save_memory_core(store, user, "Saving for tuition", "goals", "tuition")
        assert "tuition" in await search_memories_core(store, user, "Saving for tuition")
        assert "No relevant" in await search_memories_core(store, user + "-other", "Saving for tuition")
        await delete_user_memories(store, user)


asyncio.run(smoke())
