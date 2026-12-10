from langchain_core.embeddings import DeterministicFakeEmbedding
from langgraph.graph import END, START, MessagesState, StateGraph

from app.config import Settings
from app.memory.backend import open_memory
from app.memory.tools import save_memory_core, search_memories_core


async def test_restart_recovers_thread_and_user_scoped_vector_facts(tmp_path):
    settings = Settings(sqlite_dir=tmp_path, embed_dims=16)
    embed = DeterministicFakeEmbedding(size=16)
    builder = StateGraph(MessagesState)
    builder.add_node("ack", lambda state: {"messages": [("assistant", "Saved.")]})
    builder.add_edge(START, "ack")
    builder.add_edge("ack", END)
    config = {"configurable": {"thread_id": "alice:one"}}
    async with open_memory(settings, embed) as (saver, store):
        await builder.compile(checkpointer=saver).ainvoke({"messages": [("user", "My laptop goal")]}, config)
        await save_memory_core(store, "alice", "Saving for a laptop", "goals", "laptop")
        assert "Not saved" in await save_memory_core(store, "alice", "my goal", "goals", "1234567890")
    async with open_memory(settings, embed) as (saver, store):
        agent = builder.compile(checkpointer=saver)
        first = await agent.aget_state(config)
        other = await agent.aget_state({"configurable": {"thread_id": "alice:two"}})
        assert first.values["messages"][0].content == "My laptop goal"
        assert not other.values
        assert "laptop" in await search_memories_core(store, "alice", "Saving for a laptop")
        assert "No relevant" in await search_memories_core(store, "bob", "Saving for a laptop")
