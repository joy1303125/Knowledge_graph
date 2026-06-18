# Switchgear & Circuit-Breaker Knowledge Graph

A domain-specialized fork of **[LightRAG](https://github.com/HKUDS/LightRAG)** that builds an
incremental, **vendor-neutral** knowledge graph from switchgear and low-voltage circuit-breaker
documentation (catalogs, instruction sheets, parts lists, wiring diagrams, retrofit instructions,
datasheets) and exposes graph-aware retrieval to a downstream LangGraph deep-research pipeline.

LightRAG chunks documents, extracts typed **entities** and **relationships** with an LLM, merges
them into an evolving **knowledge graph**, and answers queries using graph-aware retrieval. This
fork customizes the extraction prompts, entity taxonomy, and adds a thin LangGraph engine wrapper
for the power-distribution domain.

> A complete internal code walkthrough of the LightRAG engine lives in [`code_demo.md`](code_demo.md).

---

## Table of Contents

- [1. What this fork adds](#1-what-this-fork-adds)
- [2. Prerequisites](#2-prerequisites)
- [3. Installation](#3-installation)
- [4. Configuration (`.env`)](#4-configuration-env)
- [5. Usage](#5-usage)
- [6. How it works](#6-how-it-works)
- [7. Query modes & `QueryParam`](#7-query-modes--queryparam)
- [8. Editing the graph (entities, relations, merge, delete)](#8-editing-the-graph)
- [9. Data export](#9-data-export)
- [10. Cache](#10-cache)
- [11. Storage backends](#11-storage-backends)
- [12. Graph visualization](#12-graph-visualization)
- [13. Verifying the prompt module](#13-verifying-the-prompt-module)
- [14. Troubleshooting](#14-troubleshooting)

---

## 1. What this fork adds

| Area | Customization | File |
|------|---------------|------|
| **Domain prompts** | Entity-extraction, gleaning, summarization, RAG-response and keyword-extraction prompts rewritten for a *vendor-neutral* power-distribution domain, with a controlled relationship-keyword vocabulary and `partOf` document-hierarchy edges | [`lightrag/prompt.py`](lightrag/prompt.py) |
| **Domain entity types** | Default `entity_types` replaced with switchgear concepts (`CircuitBreaker`, `Switchgear`, `TripUnit`, `RatingPlug`, `ProtectionFunction`, `Measurement`, `Component`, `Accessory`, `Terminal`, `CommunicationModule`, `SoftwareFunction`, `Specification`, `Parameter`, `Standard`, …) | [`lightrag/constants.py`](lightrag/constants.py:30) |
| **LangGraph engine wrapper** | A minimal, stable contract — `build_or_update_graph(...)` for incremental ingestion and `retrieve_context(...)` for answer-free context retrieval | [`switchgear_rag.py`](switchgear_rag.py) |
| **Workspace layout** | Dedicated `SWGRinput/` (source markdown) and `SWGRgraph/` (persisted graph) under the `switchgear` workspace | [`.env`](.env) |

### Prompt design highlights ([`lightrag/prompt.py`](lightrag/prompt.py))

- **Vendor-neutral** — extraction never assumes a brand/model; few-shot examples are explicitly
  framed as *format* demonstrations, not content to copy.
- **Quantitative** — descriptions must carry units, ratings, and standards
  (e.g. `Ue 600V AC`, `Iu 2000A`, `Icw 85kA`, `UL 1066`, `ANSI C37.13`, `IEC 61850`).
- **Controlled relationship vocabulary** — `Composition`, `Configuration`, `Installation`,
  `Specification`, `Compliance`, `Protection`, `Measurement`, `Communication`, `Compatibility`,
  `Manufacturing`, `Connection`, `Dependency`, `Interlock`, `Process`, `partOf`.
- **Document hierarchy** — sections/sub-documents link to their parent via a `partOf` relationship
  to preserve the catalog/instruction-book structure.
- **Compact few-shot set** — 4 diverse extraction examples + 4 keyword examples: enough to lock the
  output format while keeping per-call token cost low (these examples are injected into *every*
  extraction/keyword call).

---

## 2. Prerequisites

- **Python** 3.10+ (a conda env, e.g. `llm`, is recommended).
- **A Gemini API key** — this deployment is **cloud-only**: both the LLM and the embedding model are
  **Google Gemini** via the OpenAI-compatible API. No local models are used.
- **LLM** — `gemini-2.5-flash` (used for both indexing extraction and query answer synthesis).
- **Embeddings** — `gemini-embedding-2` (**3072-dim**). The persisted `switchgear` graph in
  `SWGRgraph/` was built with this model and **must** be queried with the same model/dimension.

> ⚠️ The embedding model and dimension are **fixed for the life of a graph**. The shipped
> `SWGRgraph/switchgear` graph requires `EMBEDDING_MODEL=gemini-embedding-2` and `EMBEDDING_DIM=3072`.

---

## 3. Installation

```bash
# From the project root, using the recommended conda env
conda activate llm                       # or your env of choice

# 1) API server dependencies (uvicorn, fastapi, graspologic, etc.)
pip install -r lightrag/api/requirements.txt

# 2) Default file-based vector backend (NanoVectorDB)
pip install nano-vectordb
```

> The package is the **local source tree** — run commands from the project root so `import lightrag`
> resolves to this fork (not a PyPI copy). `pip install -e ".[api]"` also works if you prefer an
> editable install; the two explicit installs above are what a fresh environment needs to launch the
> API server successfully (verified during the switchgear run).

---

## 4. Configuration (`.env`)

All runtime configuration is sourced from [`.env`](.env) — a single source of truth shared by both
the engine wrapper and the API server. Key values currently in use:

The values below are the **verified working configuration** used to build and serve the shipped
`SWGRgraph/switchgear` graph. `WORKING_DIR` + `WORKSPACE` together resolve to
`./SWGRgraph/switchgear` — relative paths keep the checkout portable.

```dotenv
# Server / storage location (loads the existing graph at SWGRgraph/switchgear)
HOST=0.0.0.0
PORT=9621
WORKING_DIR=./SWGRgraph
WORKSPACE=switchgear
INPUT_DIR=./SWGRinput

# LLM (OpenAI-compatible → Gemini)
LLM_BINDING=openai
LLM_MODEL=gemini-2.5-flash
LLM_BINDING_HOST=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_BINDING_API_KEY=...                  # your Gemini API key

# Embeddings (Gemini, OpenAI-compatible) — 3072-dim, fixed for this graph
EMBEDDING_BINDING=openai
EMBEDDING_MODEL=gemini-embedding-2
EMBEDDING_DIM=3072
EMBEDDING_BINDING_HOST=https://generativelanguage.googleapis.com/v1beta/openai/
EMBEDDING_BINDING_API_KEY=...            # your Gemini API key

# KG-build concurrency tuning (Gemini paid Tier 1 ~1000 RPM)
MAX_ASYNC=24
MAX_PARALLEL_INSERT=6
EMBEDDING_FUNC_MAX_ASYNC=16
EMBEDDING_BATCH_NUM=32
MAX_GLEANING=1

# Inference (query) tuning — leaner context => faster synthesis, accuracy preserved in mix mode
ENABLE_LLM_CACHE=true
TOP_K=40
CHUNK_TOP_K=12
MAX_ENTITY_TOKENS=4000
MAX_RELATION_TOKENS=4000
MAX_TOTAL_TOKENS=18000

# Extraction / retrieval tuning
SUMMARY_LANGUAGE=English
RERANK_BINDING=null                      # reranking disabled by default
```

> The on-disk graph reports the matching configuration at runtime — confirm via
> `curl -s http://localhost:9621/health` (expect `workspace: switchgear`, `llm_model: gemini-2.5-flash`,
> `embedding_model: gemini-embedding-2`, `working_directory: .../SWGRgraph`).

> ⚠️ **The embedding model is immutable for the life of a graph.** Changing `EMBEDDING_*` after the
> first document is ingested corrupts vector similarity. The shipped graph is locked to
> `gemini-embedding-2` / `3072`.

### 4.1 Performance — best cloud-only config for indexing & retrieval

This deployment is **100% cloud (Google Gemini)** — no local models. The same Gemini LLM does both
indexing **extraction** and query **answer synthesis**, and the same Gemini embedding model is used
for indexing and query. The **golden rule**: the embedding model + dimension at query time **must
match** indexing (embeddings are immutable for the life of a graph).

| Phase | LLM | Embedding |
|-------|-----|-----------|
| **Indexing** (build KG from markdown) | `gemini-2.5-flash` (cloud) | `gemini-embedding-2`, 3072-dim (cloud) |
| **Query / Retrieval** | `gemini-2.5-flash` (cloud) | `gemini-embedding-2`, 3072-dim (cloud) — must match indexing |

**Where the time goes:** both the LLM and embeddings are remote API calls, so latency is dominated
by API round-trips + provider rate limits, not local compute.

**Implemented state (measured):** indexing runs concurrently at **~13.6 docs/min** (parallelism
verified); retrieval in `mix` mode (max accuracy) returns grounded, referenced answers in
**~9.5–14.5 s** (down from a ~20 s baseline). All values below are the active defaults in
[`.env`](.env).

#### Indexing config (KG build) — implemented & measured

This is the **active, implemented** indexing configuration (also the default in [`.env`](.env)):

```dotenv
MAX_ASYNC=24                      # concurrent LLM extraction calls
MAX_PARALLEL_INSERT=6             # documents processed in parallel (~MAX_ASYNC/3..4)
EMBEDDING_FUNC_MAX_ASYNC=16       # concurrent embedding calls
EMBEDDING_BATCH_NUM=32            # chunks per embedding request
MAX_GLEANING=1                    # accuracy default (1 = thorough); set 0 for a faster, lighter pass
ENABLE_LLM_CACHE_FOR_EXTRACT=true # re-ingestion becomes idempotent & cheap
```

**Measured (live, fresh extraction with extract-cache disabled, cloud Gemini):**

| Metric | Result |
|--------|--------|
| Throughput | **13.6 docs/min** (6 docs ingested in 26.4 s) |
| Concurrency | **Verified** — documents complete out of order; entity/relation phases run at `async: 48` |
| Bottleneck | Remote Gemini API round-trips (one extraction call per chunk), **not** local compute |

Internally LightRAG gates document parallelism with `asyncio.Semaphore(max_parallel_insert)` and
runs concurrent per-document LLM calls bounded by `MAX_ASYNC`, so these knobs take real effect.

- **Going faster (quota-permitting):** raise `MAX_ASYNC` (e.g. 32–48) and `MAX_PARALLEL_INSERT`
  (~`MAX_ASYNC`/4) up to your provider's RPM ceiling. The values above suit a paid Tier-1
  (~1000 RPM) Gemini key; lower them for free-tier keys to avoid `429` rate-limit errors.
- **Faster, lighter pass:** set `MAX_GLEANING=0` (one fewer LLM call per chunk → fewer entities).
- **Free re-ingestion:** `ENABLE_LLM_CACHE_FOR_EXTRACT=true` makes re-runs reuse cached extractions.

#### Query / Retrieval config — leaner context, faster, same accuracy

Trimming how much context is assembled shrinks the synthesis prompt **without changing retrieval
quality in `mix` mode** (query-time `QueryParam` defaults sourced from `.env`):

```dotenv
ENABLE_LLM_CACHE=true       # repeat queries are near-instant
TOP_K=40                    # KG entities/relations considered
CHUNK_TOP_K=12              # text chunks kept (down from 20)
MAX_ENTITY_TOKENS=4000
MAX_RELATION_TOKENS=4000
MAX_TOTAL_TOKENS=18000      # total context budget (down from 30000)
```

**Measured (fresh, uncached `mix`-mode queries, cloud Gemini):**

| Config | `mix` latency | Answer quality |
|--------|--------------:|----------------|
| Baseline (`MAX_TOTAL_TOKENS=30000`, `CHUNK_TOP_K=20`) | **19.96 s** | grounded, correct, `[KG]`/`[DC]` refs |
| **Tuned (lean budgets above)** | **9.5–14.5 s** (~30–50% faster) | grounded, correct, `[KG]`/`[DC]` refs ✅ |

> Keep `mode="mix"` for maximum accuracy (KG retrieval + naive vector recall). Lighter modes
> (`local`/`hybrid`) are faster but trade recall.

#### Why cloud-only (local models were evaluated and not used)

Local GPU models were benchmarked and **rejected** for this grounded-RAG task, which is why the
config stays on cloud Gemini:
- A local LLM (`gpt-oss:20b`) was fast (~17 s) but **hallucinated** — it answered from parametric
  knowledge with **no `[KG]`/`[DC]` references**; a larger local model (`qwen3-vl:32b`) **timed out**
  (>330 s). Cloud `gemini-2.5-flash` stayed grounded and correct.
- A local embedding model (`bge-m3`, 1024-dim) is incompatible with the shipped 3072-dim graph and
  would force a full re-index. The graph stays on `gemini-embedding-2`.

---

## 5. Usage

### 5.1 As a LangGraph engine ([`switchgear_rag.py`](switchgear_rag.py))

The module exposes two async functions plus a self-contained smoke test.

```python
import asyncio
from switchgear_rag import init_rag, build_or_update_graph, retrieve_context

async def main():
    rag = await init_rag()
    try:
        # 1) Incremental, idempotent ingestion of MinerU-extracted markdown.
        #    Pass file_paths=[...] to ingest specific files, or omit to scan INPUT_DIR.
        await build_or_update_graph(rag=rag)

        # 2) Answer-FREE context retrieval (LightRAG returns KG context + chunks;
        #    answer synthesis happens downstream in LangGraph).
        ctx = await retrieve_context(
            "What is the interrupting capacity of the DB-50 circuit breaker?",
            rag=rag,
            mode="mix",            # local | global | hybrid | mix | naive
        )
        print(ctx["chunks"], ctx["references"])
    finally:
        await rag.finalize_storages()

asyncio.run(main())
```

**Run the built-in demo** (ingest everything under `SWGRinput/`, then run one sample retrieval):

```bash
# Run from the project root so the local lightrag package resolves
python switchgear_rag.py
```

| Function | Purpose |
|----------|---------|
| [`init_rag()`](switchgear_rag.py:114) | Build & initialize a `LightRAG` instance bound to the `switchgear` workspace |
| [`build_or_update_graph(...)`](switchgear_rag.py:141) | Incremental, deduplicated ingestion of `.md`/`.markdown` files — the graph only grows with genuinely new content |
| [`retrieve_context(...)`](switchgear_rag.py:227) | Return `{chunks, references, raw_context, query, mode}` **without** generating an answer (`only_need_context=True`) |

### 5.2 As a REST / WebUI server

Start the LightRAG API server (FastAPI + Uvicorn) using this source tree:

```bash
# Run from the project root in the llm env
python -m lightrag.api.lightrag_server
```

> The packaged `lightrag-server` console script is **not** used here because its shebang runs
> outside the workspace where this fork's source package lives. Invoking the module with the env's
> Python from the project root is the correct launch for a source checkout.

To keep the server running detached (so it survives the launching shell), start it in the
background and tail its log:

```bash
nohup python -m lightrag.api.lightrag_server > server_switchgear.out 2>&1 &
# the large graph takes ~30–40 s to load; poll until healthy:
until curl -sf http://localhost:9621/health >/dev/null; do sleep 4; done
echo "server ready"
```

On startup the server loads the persisted graph (for the shipped `switchgear` workspace:
~93k nodes / ~165k edges, 98 docs, 21,395 chunks).

Once up:

| URL | What |
|-----|------|
| `http://localhost:9621/` | Web UI (graph visualization + interactive query) |
| `http://localhost:9621/docs` | Swagger/OpenAPI docs |
| `http://localhost:9621/health` | Health + active configuration JSON |

```bash
curl -s http://localhost:9621/health | python3 -m json.tool
```

**Query via REST** (`/query` returns a synthesized answer with `[KG]` / `[DC]` references):

```bash
curl -s -X POST http://localhost:9621/query \
  -H "Content-Type: application/json" \
  -d '{"query": "what is the length of the db25 circuit breaker", "mode": "mix"}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['response'])"
```

Verified response excerpt for the DB-25 query (dimensions come from the Westinghouse outline
drawings, given as height × width × depth rather than a single "length"):

> For the DB-25 main unit, **Height** 20 in, **Width** 13 in; side-profile **depth** 11 7/8 in.
> Approximate overall "A" dimension varies by enclosure (e.g. switchboard fixed 20 in,
> ventilated/dust-tight 27 1/2 in, wall-mounted single-unit 42 in, explosion-proof 37 in,
> submersible 37 1/2 in). References cite `Westinghouse/DB/W1001306` and `1966_DBL-A.D.33-761`.

---

## 6. How it works

```
SWGRinput/**/*.md                      ← MinerU-extracted markdown
        │  build_or_update_graph()
        ▼
LightRAG ingestion  ─ chunk → extract (PROMPTS["entity_extraction"]) → merge → persist
        │
        ▼
SWGRgraph/switchgear/                   ← persisted graph + vectors + KV stores
  ├─ graph_chunk_entity_relation.graphml   (NetworkX knowledge graph)
  ├─ vdb_entities.json / vdb_relationships.json / vdb_chunks.json  (NanoVectorDB)
  └─ kv_store_*.json                       (docs, chunks, entities, relations, cache, status)
        │  retrieve_context()  (only_need_context=True)
        ▼
{ chunks, references } ───────────────▶ LangGraph deep-research (answer synthesis)
```

Ingestion drives the domain extraction prompt through the LLM to produce typed entities
(e.g. `CircuitBreaker`, `Specification`, `Standard`, `Component`, `Manufacturer`) and
controlled-vocabulary relationships, which LightRAG merges/deduplicates into the evolving graph.
Retrieval traverses those relationships (breaker → trip unit → protection function,
accessory → compatible breaker, device → standard) to assemble context — **without** generating a
final answer, leaving synthesis to LangGraph.

> **Initialization requirement:** when using the `LightRAG` class directly (instead of the
> [`switchgear_rag.py`](switchgear_rag.py) wrapper), you must `await rag.initialize_storages()` and
> `await initialize_pipeline_status()` after construction, and `await rag.finalize_storages()` on
> shutdown. The wrapper's [`init_rag()`](switchgear_rag.py:114) already does this for you.

---

## 7. Query modes & `QueryParam`

Retrieval behavior is controlled per-query via `QueryParam`.

| Mode | Description | Use case |
|------|-------------|----------|
| `local` | Entity-centric: specific entities + their immediate relationships | Fact-specific questions |
| `global` | Theme-centric: high-level patterns across the graph | Broad / thematic questions |
| `hybrid` | `local` + `global`, round-robin merged | Recommended general default |
| `mix` | `hybrid` KG retrieval **plus** naive vector chunk search | Maximum recall |
| `naive` | Plain vector search over raw chunks (no KG) | Simple-RAG baseline |
| `bypass` | Sends the query straight to the LLM (no retrieval) | No context needed |

```python
from lightrag import QueryParam

param = QueryParam(
    mode="mix",                 # local | global | hybrid | naive | mix | bypass
    only_need_context=True,     # return retrieved context only (this fork's hand-off to LangGraph)
    only_need_prompt=False,     # return the assembled prompt instead of an answer
    response_type="Multiple Paragraphs",  # e.g. "Single Paragraph", "Bullet Points"
    stream=False,
    top_k=40,                   # entities (local) / relations (global) to retrieve  [env: TOP_K]
    chunk_top_k=20,             # text chunks to retrieve/keep                        [env: CHUNK_TOP_K]
    max_entity_tokens=6000,     # entity-context token budget                        [env: MAX_ENTITY_TOKENS]
    max_relation_tokens=8000,   # relation-context token budget                      [env: MAX_RELATION_TOKENS]
    max_total_tokens=30000,     # total context token budget                         [env: MAX_TOTAL_TOKENS]
    user_prompt=None,           # override the default response prompt template
    enable_rerank=True,         # ignored unless RERANK_BINDING is configured
)
```

**User prompt vs. query:** `user_prompt` does **not** participate in retrieval — it only shapes how
the LLM formats the final answer (e.g. *"render any equation as LaTeX"*). The retrieval target is
always the `query` string.

---

## 8. Editing the graph

The graph supports full CRUD on entities and relations (sync and `a`-prefixed async variants).

```python
# Create
rag.create_entity("Ekip Touch LSIG Trip Unit", {"entity_type": "TripUnit",
                  "description": "LSIG electronic trip unit."})
rag.create_relation("Emax 2 E2.2 Air Circuit Breaker", "Ekip Touch LSIG Trip Unit",
                    {"keywords": "Composition", "description": "Breaker hosts the trip unit."})

# Edit (also handles rename + relationship migration)
rag.edit_entity("Ekip Touch LSIG Trip Unit", {"entity_name": "Ekip Touch LSIG"})
rag.edit_relation("Emax 2 E2.2 Air Circuit Breaker", "Ekip Touch LSIG",
                  {"description": "Updated description."})

# Merge two entities into one (with field strategies / explicit overrides)
rag.merge_entities(
    source_entities=["DB-50", "DB50 Breaker"],
    target_entity="DB-50 Air Circuit Breaker",
    merge_strategy={"description": "concatenate", "entity_type": "keep_first"},
)

# Delete
await rag.adelete_by_entity("Obsolete Entity")
await rag.adelete_by_relation("Source Entity", "Target Entity")
await rag.adelete_by_doc_id("doc-...")   # cascade: removes/rebuilds affected entities & relations
```

Deleting a document performs a cascade: orphaned entities/relations are removed, while
entities/relations still referenced by *other* documents are **rebuilt** from the remaining chunks'
cached extraction results.

---

## 9. Data export

Export the assembled knowledge graph for inspection or downstream use.

```python
# Formats: csv (default), excel, md, txt
rag.export_data("kg.csv")
rag.export_data("kg.xlsx", file_format="excel")
rag.export_data("kg.md",  file_format="md")
rag.export_data("kg.txt", file_format="txt", include_vector_data=True)
```

Exports include entities (name, type, description, source), relations (source → target, keywords,
description, weight), and relationship metadata.

---

## 10. Cache

LLM responses (extraction and query) are cached in `kv_store_llm_response_cache.json` and reused on
identical inputs, which makes re-ingestion idempotent and re-queries cheap.

```python
await rag.aclear_cache()                       # clear all cache
await rag.aclear_cache(modes=["local"])        # clear a specific query mode
await rag.aclear_cache(modes=["default"])      # clear extraction cache
```

Caching is toggled by `enable_llm_cache` / `enable_llm_cache_for_extract` (both default `True`).

---

## 11. Storage backends

This fork runs on the default **file-based** backends (no external services required):

| Storage type | Default implementation | On-disk file (per workspace) |
|--------------|------------------------|------------------------------|
| Key-value | `JsonKVStorage` | `kv_store_*.json` |
| Vector | `NanoVectorDBStorage` | `vdb_*.json` |
| Graph | `NetworkXStorage` | `graph_chunk_entity_relation.graphml` |
| Doc status | `JsonDocStatusStorage` | `kv_store_doc_status.json` |

For production scale, LightRAG also ships pluggable backends — **PostgreSQL, Neo4j, Memgraph,
Milvus, Qdrant, FAISS, MongoDB, Redis, Chroma** — selected via the `kv_storage` / `vector_storage`
/ `graph_storage` / `doc_status_storage` constructor args (or their `.env` equivalents). See
[`lightrag/kg/`](lightrag/kg/) and [`code_demo.md`](code_demo.md) for the registry and examples.

---

## 12. Graph visualization

- **WebUI** — open `http://localhost:9621/` while the server is running to browse and query the
  graph interactively.
- **Static HTML** — export an interactive PyVis view (see [`examples/graph_visual_with_html.py`](examples/graph_visual_with_html.py)).
- **Raw GraphML** — `SWGRgraph/switchgear/graph_chunk_entity_relation.graphml` opens directly in
  tools like Gephi or Cytoscape.

---

## 13. Verifying the prompt module

The prompt templates have no heavy dependencies and can be validated in isolation (useful after
editing [`lightrag/prompt.py`](lightrag/prompt.py)):

```bash
python3 -c "
import importlib.util
spec = importlib.util.spec_from_file_location('prompt','lightrag/prompt.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
p = m.PROMPTS
print('keys:', len(p),
      '| extraction examples:', len(p['entity_extraction_examples']),
      '| keyword examples:', len(p['keywords_extraction_examples']))
# Render the extraction prompt with the same fields the engine supplies at runtime
p['entity_extraction'].format(
    language='English', entity_types='CircuitBreaker', input_text='x',
    examples=''.join(p['entity_extraction_examples']),
    tuple_delimiter=p['DEFAULT_TUPLE_DELIMITER'],
    record_delimiter=p['DEFAULT_RECORD_DELIMITER'],
    completion_delimiter=p['DEFAULT_COMPLETION_DELIMITER'])
print('prompt render OK')
"
```

---

## 14. Troubleshooting

| Symptom | Cause / Fix |
|--------|-------------|
| `lightrag-server: command not found` (exit 127) | The packaged console script isn't on PATH for a source checkout. Run `python -m lightrag.api.lightrag_server` from the project root instead. |
| `ModuleNotFoundError: No module named 'lightrag'` when running `lightrag-server` | Run `python -m lightrag.api.lightrag_server` from the project root instead, so the local source package resolves. |
| `ModuleNotFoundError: No module named 'uvicorn'` (or `httpx`, `fastapi`, `graspologic`) | API server deps not installed — `pip install -r lightrag/api/requirements.txt`. |
| `ModuleNotFoundError: No module named 'nano_vectordb'` (shown as `Failed to initialize LightRAG`) | The default vector backend isn't installed — `pip install nano-vectordb`. |
| `[Errno 98] error while attempting to bind on address ('0.0.0.0', 9621): address already in use` | Another process holds the port. Find it with `ss -ltnp \| grep ':9621'`, then stop it (`kill <pid>`) or launch on a different `PORT`. The graph loads before the bind fails — only the bind is the problem. |
| `WARNING: Rerank is enabled but no rerank model is configured` | Expected: `RERANK_BINDING=null`. Configure a rerank backend or pass `enable_rerank=False`; retrieval still works. |
| Empty graph after ingestion | `SWGRinput/` (or its `switchgear/` subdir) has no `.md`/`.markdown` files — only those extensions are ingested. |
| `/health` shows unexpected `ollama` / `mistral-nemo` bindings | A stale server with a different `.env` is answering on the port. Confirm the live process is the switchgear one (`workspace: switchgear`, `embedding_model: gemini-embedding-2`); stop the stale one if needed. |
| Embedding / LLM `401`/`403`/`429` errors | Cloud Gemini auth or rate-limit issue. Check `LLM_BINDING_API_KEY` / `EMBEDDING_BINDING_API_KEY`; for `429`, lower `MAX_ASYNC` / `EMBEDDING_FUNC_MAX_ASYNC` (indexing) or retry (query). |
| Storages not initialized / pipeline errors when using `LightRAG` directly | Call `await rag.initialize_storages()` + `await initialize_pipeline_status()` after construction (the [`switchgear_rag.py`](switchgear_rag.py) wrapper does this automatically). |
| Vector-dimension mismatch after changing the embedding model | The embedding model is fixed per graph — the shipped graph needs `gemini-embedding-2` / `EMBEDDING_DIM=3072`. Revert `EMBEDDING_*`, or start a fresh `WORKING_DIR`. |

---

*Built on [LightRAG](https://github.com/HKUDS/LightRAG) (core v1.4.8). Full engine internals:
[`code_demo.md`](code_demo.md).*
