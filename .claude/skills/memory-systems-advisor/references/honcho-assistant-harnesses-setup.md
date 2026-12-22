# Honcho Setup & Integration Guide for Conversational Assistant Harnesses

## Table of Contents
1. [Theory of Mind (ToM) vs. Flat Text RAG](#1-theory-of-mind-tom-vs-flat-text-rag)
2. [Core Entity Data Model & Conclusion Graph](#2-core-entity-data-model--conclusion-graph)
3. [Peer Observation Matrix (`observe_me` vs. `observe_others`)](#3-peer-observation-matrix-observe_me-vs-observe_others)
4. [Deployment Option A: Hosted Cloud API (`api.honcho.dev`)](#4-deployment-option-a-hosted-cloud-api-apihonchodev)
5. [Deployment Option B: Self-Hosted Docker Compose Stack](#5-deployment-option-b-self-hosted-docker-compose-stack)
6. [The Assistant Lifecycle: `Recall -> Respond -> Record`](#6-the-assistant-lifecycle-recall---respond---record)
7. [Dialectic Reasoning Levels & MCP Server Integration](#7-dialectic-reasoning-levels--mcp-server-integration)

---

## 1. Theory of Mind (ToM) vs. Flat Text RAG

**Honcho** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)) is a reasoning-first cognitive memory infrastructure built specifically for **Assistant harnesses**—persistent companions, tutoring agents, executive copilots, and multi-session conversational assistants.

- **Why Flat Chunk RAG Fails Conversational Assistants**: Standard vector RAG retrieves verbatim past messages based on cosine similarity. If a user stated *"I am a beginner in Python"* six months ago and now writes advanced async code, flat RAG still retrieves the stale statement and causes the assistant to patronize the user.
- **Honcho's Cognitive Loop**:
  1. **Storage Layer (FastAPI + PostgreSQL/pgvector)**: Ingests raw dialogue turns (`Messages`) grouped into `Sessions` and `Peers`.
  2. **Deriver Worker (Async Reasoning Queue)**: Analyzes every turn in the background to extract logical `Conclusions` (explicit, deductive, inductive, and contradictions) with full message provenance.
  3. **Dream Consolidation**: Periodically runs background synthesis passes ("Dreams") to reconcile conflicting user statements over time, prune outdated beliefs, and update the user's living **Representation** and **Peer Card**.

---

## 2. Core Entity Data Model & Conclusion Graph

```text
Workspace (Application / Environment Root, e.g., "personal-assistant-prod")
 ├── Peers (Every human user and AI agent participant)
 │    ├── Peer Card (Compact biographical/preference summary)
 │    ├── Representation (Synthesized multi-paragraph psychological & capability profile)
 │    └── Conclusions (Graph of explicit, deductive, inductive & contradiction nodes)
 └── Sessions (Conversation threads or multi-participant rooms)
      └── Messages (Chronological interaction turns with metadata)
```

| Entity | Role in Assistant Harness | Lifecycle & Persistence |
| :--- | :--- | :--- |
| **`Workspace`** | Top-level tenant or environment boundary | Created once per application/environment |
| **`Peer`** | Represents an actor (e.g., `peer("user-alice")`, `peer("assistant")`) | Persistent across all sessions in the workspace |
| **`Session`** | A single conversation thread, channel, or task session | Created per thread; links participating `Peers` |
| **`Message`** | A single turn authored by a `Peer` inside a `Session` | Append-only; triggers async Deriver extraction |
| **`Conclusion`** | Atomic fact or inference (`explicit`, `deductive`, `inductive`, `contradiction`) | Tracks `source_message_ids` and `times_derived` |
| **`Representation`** | Synthesized mental model of a `Peer` | Continuously updated by Deriver and Dreams |

---

## 3. Peer Observation Matrix (`observe_me` vs. `observe_others`)

Configuring `PeerConfig` and `SessionPeerConfig` correctly is critical to avoid wasting LLM derivation tokens on deterministic bots:

| Participant Type | `observe_me` | `observe_others` | Rationale |
| :--- | :--- | :--- | :--- |
| **Human User / Product Owner** (`user` / `po`) | `True` | `True` (or `False`) | Honcho actively models the human's goals, backlog priorities, risk appetite, and evolving beliefs. |
| **Human Code Reviewer / Tech Lead** (`reviewer-<id>`) | `True` | `True` | Models reviewer architectural taste and `🔴 Rework` rejection triggers during `2. Human Code Review`. |
| **Scrumban Project Tracker** (`scrumban-tracker`) | `True` | `False` | Dedicated project peer ingesting out-of-band Hook/Cron summaries of `changes/` (WIP/blockers) and `archive/` (completed outcomes & lessons). |
| **Primary Assistant / Coding Agent** (`assistant`) | `False` | `True` | Do not waste LLM tokens modeling a stateless system prompt (`observe_me=False`), but allow the assistant to form a mental model of the user (`observe_others=True`). |
| **Self-Evolving Persona Agent** | `True` | `True` | Enable `observe_me=True` on an AI peer **only** if the agent has an evolving persona or biographical memory of its own actions. |
| **Read-Only Tool / Subagent** | `False` | `False` | Ephemeral worker outputs should not trigger psychological derivation loops. |

### Project Key Convention (MemSearch collection = Honcho session ID)

When MemSearch and Honcho run together, key them identically so project memory never mixes:

| Plane | Scope | Identifier |
| :--- | :--- | :--- |
| **Honcho workspace** | Per user | `HONCHO_WORKSPACE_ID` (e.g. `personal-agent-workspace`) |
| **Honcho session** | Per project | The MemSearch collection name `ms_<sanitized_basename>_<sha256(abs git-root path)[:8]>` |
| **MemSearch collection** | Per project | The same string (set by the plugin via `--default-collection`; never pin `milvus.collection`) |

- Get it with `configure_memory.py --diagnose` (`Project collection`). `kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py` defaults to the shared session `scrumban-iteration-log`; pass `--session-id <collection>` so each project writes to its own session.
- The hash covers the absolute path: a clone in another directory, a worktree, or another machine gets a different collection and therefore a separate Honcho session. Treat the Markdown files as the portable truth; both the vector index and the key are per-machine.

---

## 4. Deployment Option A: Hosted Cloud API (`api.honcho.dev`)

For rapid setup without managing PostgreSQL, Redis, or background deriver containers:

1. Obtain an API key (`hch-...`) from `https://app.honcho.dev`.
2. Export environment variables:
   ```bash
   export HONCHO_API_KEY="hch-your-api-key"
   export HONCHO_WORKSPACE_ID="personal-assistant"
   export HONCHO_BASE_URL="https://api.honcho.dev"
   ```
3. Install the SDK:
   ```bash
   # Python (3.10+)
   uv add honcho-ai
   # Or via pip
   pip install honcho-ai

   # TypeScript / Node / Bun
   npm install @honcho-ai/sdk
   ```

---

## 5. Deployment Option B: Self-Hosted Docker Compose Stack

For full data sovereignty or local assistant harnesses, deploy the 5-service Honcho stack defined in [`assets/docker-compose-memory-stacks.yml`](../assets/docker-compose-memory-stacks.yml):

| Service | Container Image | Port | Purpose |
| :--- | :--- | :--- | :--- |
| **`database`** | `pgvector/pgvector:pg15` | `127.0.0.1:5432` | Relational entity storage + vector embeddings for conclusions |
| **`redis`** | `redis:8.2` | `127.0.0.1:6379` | Async task queue between API and Deriver + context cache |
| **`api`** | `plasticlabs/honcho:latest` | `127.0.0.1:8000` | FastAPI REST service (`sh docker/entrypoint.sh`) |
| **`deriver`** | `plasticlabs/honcho:latest` | Internal | Background reasoning worker (`python -m src.deriver`) |
| **`mcp`** | `plasticlabs/honcho-mcp:latest` | `127.0.0.1:3000` | Optional local MCP server bridging Honcho to MCP clients |

### Launching Self-Hosted Honcho
```bash
# Set the LLM key used by the Deriver worker to extract conclusions and run Dreams
export OPENAI_API_KEY="sk-..."

# Start all services
docker compose -f docker-compose.honcho.yml up -d

# Verify API readiness
curl -f http://localhost:8000/openapi.json
```

---

## 6. The Assistant Lifecycle: `Recall -> Respond -> Record`

Every turn in an Assistant harness follows a non-blocking 3-step loop:

```python
import os
from honcho import Honcho
from honcho.api_types import PeerConfig, SessionPeerConfig
from openai import OpenAI

def run_assistant_turn(user_id: str, session_id: str, user_prompt: str) -> str:
    # 1. Connect to Honcho (Cloud or Self-Hosted via base_url="http://localhost:8000")
    honcho = Honcho(
        workspace_id=os.environ.get("HONCHO_WORKSPACE_ID", "personal-assistant"),
        api_key=os.environ.get("HONCHO_API_KEY", "local-dev-key"),
    )
    llm = OpenAI()

    # 2. Bind Peers and Session with explicit observation flags
    user = honcho.peer(user_id, configuration=PeerConfig(observe_me=True))
    assistant = honcho.peer("assistant", configuration=PeerConfig(observe_me=False))
    session = honcho.session(session_id)
    session.add_peers([
        (user, SessionPeerConfig(observe_me=True, observe_others=True)),
        (assistant, SessionPeerConfig(observe_me=False, observe_others=True)),
    ])

    # 3. RECALL (<50ms): Fetch token-budgeted context + synthesized user representation
    ctx = session.context(
        tokens=2048,
        peer_target=user.id,
        summary=True,
    )
    messages = ctx.to_openai(assistant=assistant)

    # 4. RESPOND: Execute primary assistant completion
    messages.append({"role": "user", "content": user_prompt})
    completion = llm.chat.completions.create(model="gpt-4o", messages=messages)
    reply = completion.choices[0].message.content or ""

    # 5. RECORD (Async): Persist turns; Deriver updates conclusions & representation in background
    session.add_messages([
        user.message(user_prompt),
        assistant.message(reply),
    ])
    return reply
```

---

## 7. Dialectic Reasoning Levels & MCP Server Integration

### Choosing Between `session.context()` and `peer.chat()`
- **Always use `session.context(peer_target=user.id)` on the hot path**: Returns cached session history, summaries, and the peer's current representation in **<50ms** without an extra LLM call.
- **Escalate to `user.chat(query, reasoning_level=...)` only for deep Theory-of-Mind questions**:
  - `reasoning_level="minimal"` / `"low"`: Fast factual check over derived conclusions (~1–2s).
  - `reasoning_level="medium"` / `"high"` / `"max"`: Multi-step dialectic synthesis across historical contradictions and behavioral patterns (~2–5s).

### MCP Server Configuration (`mcpServers`)
Connect any MCP-compatible assistant harness to Honcho:
```json
{
  "mcpServers": {
    "honcho": {
      "command": "npx",
      "args": ["-y", "@honcho-ai/mcp-server"],
      "env": {
        "HONCHO_API_KEY": "hch-your-api-key-here",
        "HONCHO_WORKSPACE_ID": "personal-assistant",
        "HONCHO_API_URL": "https://api.honcho.dev"
      }
    }
  }
}
```
Exposed MCP tools: `get_session_context`, `get_representation`, `chat` (dialectic query), `create_session`, `add_messages_to_session`, and `list_conclusions`.
