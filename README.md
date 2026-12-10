# Ledger-dary

Ledger-dary is a personal project I built to help people understand their budgets, compare card rewards, and keep track of savings goals. A FastAPI service runs a LangGraph agent backed by Gemini. Finance calculations and retrieval run in a separate Model Context Protocol (MCP) service.

For example, a user with a $400 dining limit, $260 spent and 14 days left can ask for a daily target and compare two cards on $120 of monthly dining. The budget tool returns $140 remaining and $10 per day. The rewards tool returns $4.80 at 4% and $2.40 at 2%. The agent can call both specialists, check their outputs, and explain which assumptions came from the user.

## Try semantic retrieval without an API key

Use Python 3.12. The first run downloads a pinned MiniLM tokenizer and ONNX model. Later runs can use the cache with `HF_HUB_OFFLINE=1`.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e ".[mcp]"
python -m app.knowledge.retrieval "Do rewards make sense if I carry a credit card balance?"
python -m app.evaluation retrieval --output retrieval-report.json
```

The search returns excerpts with stable IDs such as `card_rewards.1`. Across 11 labeled questions about five topics, the expected passage ranked first **10/11 times** (Hit@1 and MRR@3 both 0.909). All three unrelated questions returned no passages. One relevant paraphrase about interest wiping out cash back also returned no passages because its cosine score fell below the 0.25 cutoff. These figures describe this small corpus and query set. [Recorded rankings and misses](examples/retrieval-report.json)

## How a request moves through the system

```mermaid
flowchart LR
    U[User] --> API[FastAPI and JWT authentication]
    API -->|optional statement| I[Gemini structured extraction]
    I --> A[Stateful chat agent]
    API --> A
    A --> M[(Thread checkpoints and user memory)]
    A -->|compound request| P[Planner]
    P --> S[Budget, rewards and research specialists]
    S --> R[Evidence review and one optional retry]
    R --> A
    A -->|direct tool call| T[MCP finance tools]
    S --> T
    T --> K[MiniLM retrieval]
    K --> V[(Local vectors or MongoDB)]
```

| Capability | Implementation | Where to inspect |
| --- | --- | --- |
| Statement intake and prompting | Extract text or redacted statement images into typed income, budget, purchase and savings fields. Missing and contradictory facts have an explicit representation. | [Extraction](app/perception.py), [agent prompts](app/prompts.py) |
| MCP tool calling and RAG | Discover tools over streamable HTTP. Execute arithmetic deterministically. Retrieve passages for source-grounded generation or search the web for educational material. | [MCP service](app/mcp_server/server.py), [retrieval](app/knowledge/retrieval.py) |
| Conversation and semantic memory | Restore conversation checkpoints by user and thread. Store, update, retrieve and erase durable facts in a separate user namespace with a similarity cutoff. | [Persistence](app/memory/backend.py), [memory tools](app/memory/tools.py), [restart test](tests/test_persistence.py) |
| Multi-agent planning | Route a compound goal to up to three tool-restricted specialists. Run independent tasks concurrently, review actual outputs, and allow one revised attempt. The root agent synthesizes the answer. | [Planner and executors](app/workflow.py), [failure recovery tests](tests/test_workflow.py) |
| Evaluation and prompt iteration | Score synthetic conversations against tool evidence, measure latency and token usage, then compare a baseline with one targeted prompt change on fresh state. | [Evaluation runner](app/evaluation/__main__.py), [scenario set](app/evaluation/cases.py) |

### Retrieval and memory

The knowledge encoder splits the versioned guidance into 96-token WordPiece windows with a 16-token overlap. MiniLM runs on CPU through ONNX Runtime. Attention-mask mean pooling and L2 normalization produce 384-dimensional vectors. Retrieval returns up to three qualifying passages to the agent, which is prompted to cite their IDs. [Guidance corpus](app/knowledge/guidance.md) · [Encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Choose the knowledge backend with `KNOWLEDGE_BACKEND`. Every backend serves the same MCP tool.

| Value | Storage and search |
| --- | --- |
| `local` (default) | An in-process matrix uses exact cosine similarity. Suitable for the bundled corpus and offline demos. |
| `mongodb` | MongoDB Community persists passages and embeddings. An aggregation computes exact cosine scores over the active corpus release. |
| `atlas` | MongoDB Atlas Vector Search uses a cosine index and a release filter for approximate nearest-neighbor search. |

For either MongoDB backend, put a connection URI accessible **from the MCP container** in `MONGODB_URI`. Include the database in the URI or use the default `ledger_knowledge`. The service creates the release index and seeds missing passages on startup. A fingerprint of the passages, model revision and pooling version keeps results from different releases separate. For Atlas, provision the vector index with the command below and wait for it to become queryable before starting the stack. [MongoDB implementation](app/knowledge/mongo.py) · [MongoDB Vector Search](https://www.mongodb.com/docs/vector-search/query/aggregation-stages/vector-search-stage/)

```sh
docker compose run --rm mcp-server python -m app.knowledge.mongo
```

Personal memories use a separate embedding model and store. Compose uses PostgreSQL with pgvector and persistent LangGraph checkpoints. For a single-process local API run, set `SQLITE_DIR=.ledger-state` to use SQLite checkpoints and sqlite-vec. JWT identity determines the memory namespace. `DELETE /me/memory` erases durable facts. Conversation checkpoints have a separate retention lifecycle.

## Run the chat API

Copy the example environment file, then set `GOOGLE_API_KEY` and replace both example secrets. A hexadecimal password is convenient for the PostgreSQL connection URI. Chat requires access to the configured Gemini generation and memory embedding models. `PERCEPTION_MODEL` can select a separate extraction model. `FALLBACK_MODEL` enables a backup model for agent and specialist reasoning.

```sh
cp .env.example .env
# Edit .env before starting the services.
docker compose up --build -d
curl --fail http://localhost:8080/ready
```

Mint a short-lived token for a synthetic demo user and send the example request.

```sh
TOKEN=$(docker compose exec -T api python -c 'import os,time,jwt; print(jwt.encode({"sub":"demo","exp":int(time.time())+3600},os.environ["JWT_SECRET"],algorithm="HS256"))')
curl --fail-with-body http://localhost:8080/chat \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"thread_id":"demo-1","message":"My dining limit is $400, I spent $260 and have 14 days left. On $120 monthly dining, X earns 4% and Y earns 2%. Find my daily target and compare rewards."}'
```

| Endpoint | Behavior |
| --- | --- |
| `POST /chat` | Returns the reply and tool names observed in the turn. Accepts an optional `statement_image_base64` with the message. |
| `POST /chat/stream` | Streams assistant text as server-sent events. |
| `POST /intake` | Accepts `text`, `image_base64`, or both, and returns the extracted finance snapshot for inspection. |
| `DELETE /me/memory` | Deletes the authenticated user's durable facts and returns the count. |
| `GET /health`, `GET /ready` | Report liveness and initialization status. |

Use synthetic or already-redacted PNG/JPEG images. The extractor sends their visible contents to the configured model. Chat checkpoints retain the structured extraction. The standalone intake endpoint returns it directly.

## Test and evaluate

```sh
pip install -e ".[api,mcp,dev]"
ruff check .
pytest -q
TEST_MINILM=1 pytest -q
# With a dedicated MongoDB test instance
TEST_MINILM=1 TEST_MONGODB_URI=mongodb://localhost:27017 pytest -q
```

The integration tests exercise real ONNX inference, MCP discovery and calls, persistent vector search, restart recovery and user isolation. Scripted chat models make tool execution and failover repeatable. The default GitHub Actions workflow runs lint, the default test suite and both Docker builds. With Docker Compose 2.24.4 or newer, `scripts/verify_stack.sh` creates a disposable deployment, tests HTTP tool discovery and retrieval and checks pgvector memory isolation, then removes its test volumes.

The live agent evaluation uses 13 synthetic scenarios, including ambiguous income, contradictory budgets, a cross-thread save/recall pair, a different user's empty memory, compound tool use and retrieval citations. Set `GOOGLE_API_KEY` and optionally export `JUDGE_MODEL` to select a separate judge. Each run uses a fresh temporary SQLite directory. The research case calls the configured web search tool.

```sh
python -m app.evaluation agent --compare --output agent-report.json
```

The judge scores correctness, grounding, request handling, memory privacy and clarity from 0–5. The report includes observed tool outputs, answers, per-case grades, evidence notes, actor token counts and latency. Inspect the evidence alongside the grades when reviewing a run. A completed comparison reports the change for every criterion, including regressions. Failed cases appear explicitly and contribute zero to the aggregate.

To calibrate the judge, independently rate a subset of baseline answers. Save a JSON object keyed by case ID. Each entry takes the same five integer scores and an `evidence_note` string as the report's `grade` object. The calibration command shows the signed judge-minus-human difference for each case and the mean absolute difference for each criterion.

```sh
python -m app.evaluation.calibrate agent-report.json human-ratings.json
```

## Operating the showcase

The API emits request IDs, latency to response headers and model-reported token counts. LangSmith tracing can be enabled for synthetic sessions through the example environment settings. The API and MCP process run as unprivileged container users. Hosted deployment calls for an identity provider, shared rate limiting across replicas, checkpoint retention, secrets management and a vetted search service. The bundled regex filter covers common sensitive identifiers and the web search tool is best-effort. [Environment settings](.env.example)
