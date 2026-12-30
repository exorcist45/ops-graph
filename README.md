---
title: OpsGraph
emoji: ⚡
colorFrom: indigo
colorTo: cyan
sdk: docker
app_port: 7860
---

# OpsGraph — Incident & RCA Copilot

[![CI](https://github.com/exorcist45/jarvis-knowledge-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/exorcist45/jarvis-knowledge-agent/actions/workflows/ci.yml)

OpsGraph is an AI copilot for site reliability engineers. It keeps a graph of your services, datastores, past incidents, root causes and runbooks, and answers questions like *"what breaks if Redis goes down?"* by running real graph algorithms over it rather than guessing. You watch the reasoning happen: every node the agent touches lights up on a live dependency graph as it works.

It runs on a single small container with no database, and the embeddings run locally, so the only paid dependency is the Gemini API, and visitors can bring their own key.

## Key features

- **Live force-directed dependency graph.** A full-screen canvas (`force-graph`) with neon halos per category, directional particles along edges, and labels that scale with zoom. Click a node to inspect it and walk to its neighbors.
- **Graph-theory tools, not just retrieval.**
  - `trace_blast_radius` uses `nx.ancestors` / `nx.descendants` over the service and datastore subgraph to list everything that fails with a component, with hop counts, plus past incidents that hit any of them.
  - `find_dependency_path` uses `nx.shortest_path` to explain how a failure spreads or how an incident leads to its runbook. It tries the edge direction first, then the reverse (how a failure travels up to dependents), then ignores direction, and reports which way each hop was followed.
- **Tiered activation telemetry.** Each tool result carries `focus_node_ids` (direct hits: the failed component and what breaks with it, or the nodes on a path) and `activated_node_ids` (context it read). The UI pulses the first set brightly and gives the second a softer halo.
- **Streaming tool-calling loop over SSE.** The Gemini agent runs up to 4 tool turns per message and streams `thought`, `tool_start`, `tool_end`, `text`, `error` and `done` events, so tool badges and graph highlights appear in real time.
- **Zero-cost local embeddings.** Semantic search uses `BAAI/bge-small-en-v1.5` through FastEmbed (ONNX Runtime on CPU). No embedding API calls, no GPU.
- **Direct post-mortem ingestion.** Paste a post-mortem, incident log or runbook, or drop a `.md` / `.txt` file. Gemini extracts up to 5 entities and their relationships with structured output, and they are merged into the graph.
- **Voice I/O in the browser.** Push-to-talk input via the Web Speech API and spoken answers via `speechSynthesis`, with no server cost.

## Architecture

```mermaid
flowchart LR
    UI["Browser HUD<br/>force-graph · Tailwind · Web Speech"]
    API["FastAPI<br/>rate limits · validation · SSE"]
    Agent["OpsGraphAgent<br/>Gemini tool-calling loop"]
    Sessions["SessionManager<br/>TTL + LRU"]
    Graph["KnowledgeGraphEngine<br/>NetworkX DiGraph + FastEmbed vectors"]
    Gemini[(Gemini API)]

    UI -- "POST /api/chat (SSE)" --> API
    UI -- "POST /api/ingest" --> API
    UI -- "GET /api/graph · POST /api/reset" --> API
    API --> Agent
    API --> Sessions --> Graph
    Agent -- tools --> Graph
    Agent --> Gemini
```

| Path | Role |
|---|---|
| [`app/graph_engine.py`](app/graph_engine.py) | Graph storage, cosine search, blast radius, paths, sessions |
| [`app/agent.py`](app/agent.py) | Gemini agent, tool schemas, event stream, ingestion |
| [`app/main.py`](app/main.py) | HTTP API, rate limiting, SSE, uploads |
| [`app/seed_data.py`](app/seed_data.py) | Sample checkout-platform vault (16 nodes, 22 edges) |
| [`static/index.html`](static/index.html) | Single-file frontend, no build step |

### Engineering decisions

**In-process graph and vectors instead of a vector database.** Each graph is a NetworkX `DiGraph` with a normalized 384-dimension embedding per node, kept in memory. Search is one matrix product, which is effectively instant at this scale, and graph algorithms run on the same structure that holds the vectors. There is no external store to provision, pay for or keep in sync.

**Session isolation with bounded memory.** Every visitor gets a deep copy of the seed graph, so experiments never leak between users. Sessions expire after an hour idle, and at most 1,000 are kept: once full, the least recently used session is evicted. A public demo can't be made to grow without limit by requesting random session IDs.

**Typed dependency semantics.** Between services and datastores, an edge `A → B` always means *A depends on B*, so a failure travels against the arrows. Blast radius only follows service and datastore nodes; otherwise incidents and root causes, which also point at components, would be miscounted as callers.

**Rate limiting with bring-your-own-key.** `/api/chat` and `/api/ingest` allow 15 requests per hour per IP on the server's Gemini key. A visitor who sends their own key in the `X-Custom-Api-Key` header skips the limit, because it's their quota. Behind proxies, the client IP is read from the right of `X-Forwarded-For`, counting `TRUSTED_PROXY_HOPS` entries. Uvicorn's `--forwarded-allow-ips "*"` would take the leftmost entry instead, which the client controls, so anyone could bypass the limit.

**Ingestion bypasses the chat loop.** If a long post-mortem went through chat, the model would have to repeat the whole document as a tool argument: slow, expensive, and liable to paraphrase it. `POST /api/ingest` sends the text straight to a single structured-output extraction call instead.

**Entity deduplication.** Before extracting, the server finds the up to 100 existing nodes most related to the document by embedding similarity and gives their labels to Gemini, with instructions to reuse an existing label for the same thing ("Kafka" → "Kafka Payment Events"). Labels are then matched case- and whitespace-insensitively, and existing nodes are linked rather than overwritten.

**Safe by default.** Requests use strict Pydantic models with size limits, uploads are capped at 1 MB, every piece of model or user text is rendered as text rather than HTML, and errors shown to visitors never include upstream details.

## Local setup

Requires Python 3.11 or later and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/exorcist45/jarvis-knowledge-agent.git
cd jarvis-knowledge-agent

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env               # Windows: copy .env.example .env
# Then set GEMINI_API_KEY in .env

uvicorn app.main:app --reload
```

Open http://localhost:8000. The first start downloads the 65 MB embedding model.

Settings in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | none | Server key used when a visitor doesn't bring their own |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model for chat and ingestion |
| `RATE_LIMIT` | `15/hour` | Per-IP limit on the server key, applied to chat and ingest separately |
| `TRUSTED_PROXY_HOPS` | `0` | Reverse proxies in front of the app (the Docker image sets `1`) |
| `CORS_ORIGINS` | none | Extra origins allowed to call the API |
| `FASTEMBED_CACHE_PATH` | system temp | Where the embedding model is stored |

### Tests

```bash
pytest
```

97 tests cover the graph engine, the agent loop and every endpoint. Gemini is replaced by a scripted fake, so the suite runs offline in a few seconds once the embedding model is cached, and the embeddings and graph algorithms under test are the real ones. CI runs the suite and builds the Docker image on every push and pull request to `main`.

## Free public deployment on Hugging Face Spaces

The repository deploys to a free Docker Space as is: the YAML block at the top of this README is the Space's configuration.

1. **Create the Space.** Go to [huggingface.co/new-space](https://huggingface.co/new-space), choose a name, pick **Docker** as the SDK with the **Blank** template, and keep the free **CPU basic** hardware.
2. **Add your key as a secret.** In the Space, open **Settings → Variables and secrets → New secret**, name it `GEMINI_API_KEY` and paste your key. Secrets are passed to the container as environment variables and are never shown to visitors. You can add `GEMINI_MODEL` or `RATE_LIMIT` as variables the same way.
3. **Create an access token.** At [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), create a token with **write** access. Git uses it as your password.
4. **Push the repository.**

   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push --force space main
   ```

   `--force` replaces the placeholder commit the Space starts with. Log in with your Hugging Face username and the token.
5. **Wait for the build.** The Space builds the Docker image, including the embedding model, in a few minutes, then serves the app at `https://<your-username>-<space-name>.hf.space`.

Free Spaces sleep after a period without visitors and restart on the next visit. Sessions live in memory, so a restart resets every visitor's graph to the sample vault.

## License

No license has been chosen yet. Until one is added, all rights are reserved.
