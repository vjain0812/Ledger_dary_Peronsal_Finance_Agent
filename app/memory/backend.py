"""Shared lifecycle for per-thread checkpoints and cross-thread semantic facts."""

from contextlib import asynccontextmanager

from app.config import Settings


@asynccontextmanager
async def open_memory(settings: Settings, embeddings):
    index = {"dims": settings.embed_dims, "embed": embeddings, "fields": ["content"]}
    if settings.sqlite_dir is not None:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        from langgraph.store.sqlite.aio import AsyncSqliteStore

        root = settings.sqlite_dir
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        saver = AsyncSqliteSaver.from_conn_string(str(root / "checkpoints.sqlite"))
        index["text_fields"] = index.pop("fields")
        memory = AsyncSqliteStore.from_conn_string(str(root / "facts.sqlite"), index=index)
    else:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from langgraph.store.postgres.aio import AsyncPostgresStore

        if not settings.database_url:
            raise ValueError("Set DATABASE_URL for PostgreSQL or SQLITE_DIR for local persistence.")
        saver = AsyncPostgresSaver.from_conn_string(settings.database_url)
        memory = AsyncPostgresStore.from_conn_string(settings.database_url, index=index)
    async with saver as checkpointer, memory as store:
        await checkpointer.setup()
        await store.setup()
        yield checkpointer, store
