# LightRAG — Complete Code Documentation

> **LightRAG** is a Retrieval-Augmented Generation (RAG) system that builds a **knowledge graph** from documents, then queries it using graph-aware retrieval to produce high-quality LLM responses.

---

## Table of Contents

1. [File Structure](#1-file-structure)
2. [How to Use the Code](#2-how-to-use-the-code)
3. [High-Level Conceptual Flow](#3-high-level-conceptual-flow)
4. [Detailed Flow — Functions & Parameters](#4-detailed-flow--functions--parameters)
5. [Storage Architecture](#5-storage-architecture)
6. [Concurrency & Locking Model](#6-concurrency--locking-model)
7. [Prompt Engineering](#7-prompt-engineering)
8. [Constants & Configuration Reference](#8-constants--configuration-reference)
9. [LLM Provider Integration](#9-llm-provider-integration)
10. [API Server](#10-api-server)
11. [Data Lifecycle — Deletion & Rebuild](#11-data-lifecycle--deletion--rebuild)
12. [Export & Utilities](#12-export--utilities)

---

## 1. File Structure

### Core Library (`lightrag/`)

| File | Purpose |
|------|---------|
| [`lightrag/__init__.py`](lightrag/__init__.py) | Package entry point; re-exports `LightRAG`, `QueryParam` |
| [`lightrag/lightrag.py`](lightrag/lightrag.py) | **Main orchestrator class** — `LightRAG` dataclass that wires together all storage, LLM, embedding, chunking, insertion, query, deletion, and export operations |
| [`lightrag/operate.py`](lightrag/operate.py) | **Core algorithms** — chunking, entity extraction, relationship extraction, knowledge graph merging, query context building, naive/KG query execution |
| [`lightrag/base.py`](lightrag/base.py) | **Abstract base classes** — `QueryParam`, `BaseVectorStorage`, `BaseKVStorage`, `BaseGraphStorage`, `DocStatusStorage`, `StorageNameSpace`, enums (`DocStatus`, `StoragesStatus`), and data schemas (`TextChunkSchema`, `DeletionResult`) |
| [`lightrag/prompt.py`](lightrag/prompt.py) | **Prompt templates** — all LLM prompt strings in the `PROMPTS` dict (entity extraction, summarization, RAG response, keyword extraction, etc.) |
| [`lightrag/namespace.py`](lightrag/namespace.py) | **Storage namespace constants** — `NameSpace` class with identifiers for every storage bucket (`KV_STORE_FULL_DOCS`, `VECTOR_STORE_ENTITIES`, `GRAPH_STORE_ENTITY_RELATION`, etc.) |
| [`lightrag/constants.py`](lightrag/constants.py) | **Default configuration values** — extraction defaults (`MAX_GLEANING=1`), query defaults (`TOP_K=40`), entity types, field separators, async limits, embedding batch sizes |
| [`lightrag/types.py`](lightrag/types.py) | **Pydantic models** — `GPTKeywordExtractionFormat`, `KnowledgeGraphNode`, `KnowledgeGraphEdge`, `KnowledgeGraph` |
| [`lightrag/llm.py`](lightrag/llm.py) | **Model wrappers** — `Model` (wraps a generation function + kwargs) and `MultiModel` (round-robin load distribution across multiple `Model` instances) |
| [`lightrag/rerank.py`](lightrag/rerank.py) | **Reranking APIs** — `generic_rerank_api()` with retry, plus wrappers for Cohere, Jina, and Aliyun reranking services |
| [`lightrag/utils.py`](lightrag/utils.py) | **Utility functions** (~2633 lines) — logging setup, hash computation, tokenizer abstraction, cache management, `priority_limit_async_func_call` (async task pool), token tracking, text normalization, export logic, weighted polling, vector similarity picking |
| [`lightrag/exceptions.py`](lightrag/exceptions.py) | Custom exception classes |

### Knowledge Graph Storage Implementations (`lightrag/kg/`)

| File | Purpose |
|------|---------|
| [`lightrag/kg/__init__.py`](lightrag/kg/__init__.py) | **Storage registry** — `STORAGE_IMPLEMENTATIONS` maps storage types to implementation names; `STORAGES` maps class names to module paths; `verify_storage_implementation()` validates compatibility |
| [`lightrag/kg/shared_storage.py`](lightrag/kg/shared_storage.py) | **Cross-process synchronization** — `UnifiedLock`, `KeyedUnifiedLock`, pipeline status management, update flags, shared data initialization for single/multi-process modes |
| [`lightrag/kg/networkx_impl.py`](lightrag/kg/networkx_impl.py) | **NetworkX graph storage** — `NetworkXStorage` backed by GraphML files on disk; BFS traversal for subgraph retrieval |
| [`lightrag/kg/nano_vector_db_impl.py`](lightrag/kg/nano_vector_db_impl.py) | **NanoVectorDB vector storage** — `NanoVectorDBStorage` backed by local files with Float16+zlib+Base64 compression |
| [`lightrag/kg/json_kv_impl.py`](lightrag/kg/json_kv_impl.py) | **JSON key-value storage** — `JsonKVStorage` backed by JSON files; auto-timestamps, legacy cache migration |
| [`lightrag/kg/json_doc_status_impl.py`](lightrag/kg/json_doc_status_impl.py) | **JSON document status storage** — `JsonDocStatusStorage` with pagination, status filtering, pinyin sorting for Chinese text |
| [`lightrag/kg/faiss_impl.py`](lightrag/kg/faiss_impl.py) | FAISS vector storage implementation |
| [`lightrag/kg/qdrant_impl.py`](lightrag/kg/qdrant_impl.py) | Qdrant vector storage implementation |
| [`lightrag/kg/memgraph_impl.py`](lightrag/kg/memgraph_impl.py) | Memgraph graph storage implementation |

> **Additional production backends** (not in local files but referenced in registry): Neo4J, Milvus, PostgreSQL, MongoDB, Redis, Chroma, Oracle, TiDB, AGE

### LLM Provider Implementations (`lightrag/llm/`)

| File | Purpose |
|------|---------|
| [`lightrag/llm/__init__.py`](lightrag/llm/__init__.py) | Empty package init |
| [`lightrag/llm/openai.py`](lightrag/llm/openai.py) | **OpenAI provider** — `openai_complete_if_cache()` with retry (3 attempts, exponential backoff), streaming, token tracking; `openai_embed()` for embeddings |
| [`lightrag/llm/ollama.py`](lightrag/llm/ollama.py) | **Ollama provider** — `_ollama_model_if_cache()` with retry + streaming; `ollama_embed()` for embeddings |
| [`lightrag/llm/azure_openai.py`](lightrag/llm/azure_openai.py) | Azure OpenAI provider |
| [`lightrag/llm/bedrock.py`](lightrag/llm/bedrock.py) | AWS Bedrock provider |
| [`lightrag/llm/anthropic.py`](lightrag/llm/anthropic.py) | Anthropic Claude provider |
| [`lightrag/llm/hf.py`](lightrag/llm/hf.py) | Hugging Face provider |
| [`lightrag/llm/jina.py`](lightrag/llm/jina.py) | Jina AI provider |
| [`lightrag/llm/lollms.py`](lightrag/llm/lollms.py) | LoLLMs provider |
| [`lightrag/llm/siliconcloud.py`](lightrag/llm/siliconcloud.py) | SiliconCloud provider |
| [`lightrag/llm/zhipu.py`](lightrag/llm/zhipu.py) | Zhipu AI provider |
| [`lightrag/llm/nvidia_openai.py`](lightrag/llm/nvidia_openai.py) | NVIDIA OpenAI-compatible provider |
| [`lightrag/llm/lmdeploy.py`](lightrag/llm/lmdeploy.py) | LMDeploy provider |
| [`lightrag/llm/binding_options.py`](lightrag/llm/binding_options.py) | Binding configuration options |
| [`lightrag/llm/llama_index_impl.py`](lightrag/llm/llama_index_impl.py) | LlamaIndex integration |

### API Server (`lightrag/api/`)

| File | Purpose |
|------|---------|
| [`lightrag/api/lightrag_server.py`](lightrag/api/lightrag_server.py) | **FastAPI server** — `create_app()` factory that creates the full REST API with document, query, and graph routes; auth, CORS, WebUI static files, Ollama API emulation; `main()` runs uvicorn |
| [`lightrag/api/auth.py`](lightrag/api/auth.py) | Authentication middleware |
| [`lightrag/api/routers/document_routes.py`](lightrag/api/routers/document_routes.py) | Document management REST endpoints |
| [`lightrag/api/routers/__init__.py`](lightrag/api/routers/__init__.py) | Router package init |
| [`lightrag/api/run_with_gunicorn.py`](lightrag/api/run_with_gunicorn.py) | Gunicorn production runner |

### Examples (`examples/`)

| File | Purpose |
|------|---------|
| [`examples/lightrag_openai_demo.py`](examples/lightrag_openai_demo.py) | Complete OpenAI demo — initialize, insert text, query all modes |
| [`examples/lightrag_ollama_demo.py`](examples/lightrag_ollama_demo.py) | Complete Ollama demo — shows `EmbeddingFunc` wrapper, streaming |
| [`examples/lightrag_openai_compatible_demo.py`](examples/lightrag_openai_compatible_demo.py) | OpenAI-compatible API demo |
| [`examples/lightrag_openai_neo4j_milvus_redis_demo.py`](examples/lightrag_openai_neo4j_milvus_redis_demo.py) | Production stack demo (Neo4J + Milvus + Redis) |
| [`examples/lightrag_multi_model_all_modes_demo.py`](examples/lightrag_multi_model_all_modes_demo.py) | MultiModel round-robin demo |

### Other

| File/Directory | Purpose |
|------|---------|
| [`README.md`](README.md) | Project documentation, installation, usage, configuration reference |
| [`docs/`](docs/) | Additional documentation (Algorithm flowcharts, Docker deployment, concurrency docs) |
| [`lightrag_webui/`](lightrag_webui/) | React/TypeScript web UI for graph visualization and interactive querying |
| [`k8s-deploy/`](k8s-deploy/) | Kubernetes Helm charts and deployment scripts |
| [`Dockerfile`](Dockerfile) / [`docker-compose.yml`](docker-compose.yml) | Container deployment configuration |
| [`reproduce/`](reproduce/) | Benchmark reproduction scripts |
| [`tests/`](tests/) | Test suite |

---

## 2. How to Use the Code

### 2.1 Installation

```bash
# From PyPI
pip install lightrag-hku

# From source with API support
pip install -e ".[api]"

# With specific storage backend
pip install lightrag-hku[neo4j]   # Neo4J
pip install lightrag-hku[milvus]  # Milvus
```

### 2.2 Minimal Usage (OpenAI)

```python
import asyncio
import os
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete, openai_embed
from lightrag.kg.shared_storage import initialize_pipeline_status

async def main():
    rag = LightRAG(
        working_dir="./my_kg",
        llm_model_func=openai_complete,
        llm_model_name="gpt-4o-mini",
        embedding_func=openai_embed,
    )

    # REQUIRED: initialize storages and pipeline status
    await rag.initialize_storages()
    await initialize_pipeline_status()

    # Insert documents
    await rag.ainsert("Einstein developed the theory of relativity...")

    # Query with different modes
    result = await rag.aquery(
        "What did Einstein discover?",
        param=QueryParam(mode="hybrid")
    )
    print(result)

    # Cleanup
    await rag.finalize_storages()

asyncio.run(main())
```

### 2.3 Minimal Usage (Ollama)

```python
import asyncio
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
from lightrag.kg.shared_storage import initialize_pipeline_status

async def main():
    rag = LightRAG(
        working_dir="./my_kg",
        llm_model_func=ollama_model_complete,
        llm_model_name="gemma2",
        llm_model_kwargs={"host": "http://localhost:11434"},
        embedding_func=EmbeddingFunc(
            embedding_dim=768,
            max_token_size=8192,
            func=lambda texts: ollama_embed(
                texts, embed_model="nomic-embed-text",
                host="http://localhost:11434"
            ),
        ),
    )

    await rag.initialize_storages()
    await initialize_pipeline_status()

    await rag.ainsert("Your document text here...")
    result = await rag.aquery("Your question?", param=QueryParam(mode="hybrid"))
    print(result)

    await rag.finalize_storages()

asyncio.run(main())
```

### 2.4 Query Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| `"local"` | Searches for specific entities and their immediate relationships | Fact-specific questions |
| `"global"` | Searches for high-level themes and global patterns | Broad/thematic questions |
| `"hybrid"` | Combines local + global with round-robin merging | Best of both worlds (recommended) |
| `"naive"` | Simple vector search on raw text chunks (no KG) | Baseline comparison / simple RAG |
| `"mix"` | Combines KG query + naive chunk search | Maximum recall |
| `"bypass"` | Sends query directly to LLM with no retrieval | When no context is needed |

```python
from lightrag.base import QueryParam

param = QueryParam(
    mode="hybrid",         # Query mode
    top_k=40,              # Number of entities/relations to retrieve
    chunk_top_k=20,        # Number of text chunks to retrieve
    cosine_threshold=0.2,  # Minimum cosine similarity for VDB results
    only_need_context=False,  # If True, return context string instead of LLM answer
    only_need_prompt=False,   # If True, return final prompt instead of LLM answer
    stream=False,          # Enable streaming response
)
```

### 2.5 Key `LightRAG` Constructor Parameters

```python
LightRAG(
    working_dir="./data",              # Storage directory
    llm_model_func=...,               # Async function: (prompt, **kwargs) → str
    llm_model_name="gpt-4o-mini",     # Model identifier
    llm_model_max_async=4,            # Max concurrent LLM calls
    llm_model_max_token_size=32768,   # Max tokens for LLM
    embedding_func=...,               # EmbeddingFunc or async callable
    embedding_batch_num=10,           # Embedding batch size
    chunk_token_size=1200,            # Tokens per chunk
    chunk_overlap_token_size=100,     # Overlap between chunks
    entity_extract_max_gleaning=1,    # Extra extraction passes
    max_parallel_insert=2,            # Concurrent document processing
    force_llm_summary_on_merge=100,   # LLM summary threshold for entity merges
    enable_llm_cache=True,            # Cache LLM responses
    kv_storage="JsonKVStorage",       # KV backend class name
    vector_storage="NanoVectorDBStorage",  # Vector backend class name
    graph_storage="NetworkXStorage",  # Graph backend class name
    doc_status_storage="JsonDocStatusStorage",  # Doc status backend
    addon_params={},                  # Extra parameters passed to operations
)
```

### 2.6 Running the API Server

```bash
# Start the server
lightrag-server

# Or via Python
python -m lightrag.api.lightrag_server

# With custom config
lightrag-server --host 0.0.0.0 --port 9621 --llm-binding openai --llm-model gpt-4o-mini
```

---

## 3. High-Level Conceptual Flow

### 3.1 Document Insertion Pipeline

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌────────────────┐
│  Raw Text    │────▶│  Enqueue &   │────▶│  Chunk by Token  │────▶│  Extract       │
│  Documents   │     │  Deduplicate │     │  Size (1200 tok) │     │  Entities &    │
│              │     │              │     │  with Overlap     │     │  Relations     │
└─────────────┘     └──────────────┘     └──────────────────┘     └────────┬───────┘
                                                                           │
                    ┌──────────────┐     ┌──────────────────┐              │
                    │  Persist All │◀────│  Merge into KG   │◀─────────────┘
                    │  Storages    │     │  (Entities first, │
                    │              │     │   then Relations)  │
                    └──────────────┘     └──────────────────┘
```

**What happens at each stage:**

1. **Enqueue & Deduplicate**: Documents get unique IDs (MD5 hash), duplicates are filtered out, doc status is set to `PENDING`.
2. **Chunking**: Text is split into overlapping chunks of ~1200 tokens. Each chunk gets a unique ID and maintains metadata about its source document.
3. **Entity & Relationship Extraction**: Each chunk is sent to the LLM with the `entity_extraction` prompt. The LLM identifies entities (with type + description) and relationships (source → target + description + weight). Optional "gleaning" does additional extraction passes.
4. **Merge into Knowledge Graph**: Extracted entities and relationships are merged into the graph. If an entity already exists, descriptions are combined via map-reduce summarization. This is done in two phases: all entities first, then all relationships.
5. **Persist**: All 10 storage instances (full docs, text chunks, entities KV, relations KV, entity VDB, relation VDB, chunk VDB, graph, doc status, LLM cache) are saved to disk.

### 3.2 Query Pipeline

```
┌────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌────────────────┐
│  User Query │────▶│  Check Cache │────▶│  Extract Keywords│────▶│  Build Query   │
│             │     │  (hit→return)│     │  (high + low     │     │  Context       │
│             │     │              │     │   level)         │     │  (mode-based)  │
└────────────┘     └──────────────┘     └──────────────────┘     └────────┬───────┘
                                                                          │
                    ┌──────────────┐     ┌──────────────────┐             │
                    │  Cache &     │◀────│  LLM Generates   │◀────────────┘
                    │  Return      │     │  Response         │
                    └──────────────┘     └──────────────────┘
```

**Context building by mode:**

| Mode | Entity Source | Relation Source | Chunk Source |
|------|--------------|-----------------|--------------|
| **local** | Low-level keyword → VDB → entities | Entities → graph edges | Entities + Relations → chunks |
| **global** | High-level keyword → VDB → entities | Entities → graph edges | Entities + Relations → chunks |
| **hybrid** | Both low + high keywords, round-robin merged | Both sets, round-robin merged | Both sets, round-robin merged |
| **mix** | hybrid entities + relations + chunks | (same) | PLUS naive VDB chunk search |
| **naive** | — | — | Query → VDB → raw text chunks |
| **bypass** | — | — | — (direct LLM call) |

### 3.3 Storage Architecture Overview

```
LightRAG Instance
├── full_docs          : BaseKVStorage     ─── stores raw document content
├── text_chunks        : BaseKVStorage     ─── stores chunked text pieces
├── full_entities      : BaseKVStorage     ─── stores entity metadata (name, type, description)
├── full_relations     : BaseKVStorage     ─── stores relationship metadata
├── entities_vdb       : BaseVectorStorage ─── entity embeddings for similarity search
├── relationships_vdb  : BaseVectorStorage ─── relationship embeddings for similarity search
├── chunks_vdb         : BaseVectorStorage ─── chunk embeddings for similarity search
├── chunk_entity_relation_graph : BaseGraphStorage ─── the actual knowledge graph (nodes + edges)
├── doc_status         : DocStatusStorage  ─── document processing state machine
└── llm_response_cache : BaseKVStorage     ─── LLM call result cache
```

---

## 4. Detailed Flow — Functions & Parameters

### 4.1 Document Insertion — [`LightRAG.ainsert()`](lightrag/lightrag.py:899)

```python
async def ainsert(
    self,
    input: str | list[str],          # Document text(s)
    ids: list[str] | None = None,    # Optional custom IDs
    file_paths: list[str] | None = None,  # Optional source file paths
    track_id: str | None = None,     # Batch tracking identifier
)
```

**Internal call chain:**

1. **[`ainsert()`](lightrag/lightrag.py:899)** → calls `apipeline_enqueue_documents()` then `apipeline_process_enqueue_documents()`

2. **[`apipeline_enqueue_documents()`](lightrag/lightrag.py:1006)**
   ```python
   async def apipeline_enqueue_documents(
       self,
       input: str | list[str],
       ids: list[str] | None = None,
       file_paths: list[str] | None = None,
       track_id: str | None = None,
   )
   ```
   - Normalizes `input` to a list of strings
   - Generates document IDs via [`compute_mdhash_id(content, prefix="doc-")`](lightrag/utils.py:370) if not provided
   - Validates ID count matches input count
   - Removes duplicate content (keeps first occurrence)
   - Checks existing documents in `full_docs` storage — skips already-processed ones
   - Creates [`DocProcessingStatus`](lightrag/base.py:684) entries with status `PENDING`
   - Upserts to `doc_status` and `full_docs` storages
   - Returns count of newly enqueued documents

3. **[`apipeline_process_enqueue_documents()`](lightrag/lightrag.py:1351)**
   ```python
   async def apipeline_process_enqueue_documents(
       self,
       track_id: str | None = None,
   )
   ```
   - Acquires pipeline status lock
   - Fetches all `PENDING` documents from `doc_status`
   - Calls `_validate_and_fix_document_consistency()` to repair any inconsistent states
   - Creates a semaphore with `max_parallel_insert` slots
   - For each document, spawns `process_document()`:

   **Stage 1 — Chunking** (inside `process_document()`):
   - Sets doc status to `PROCESSING`
   - Calls [`chunking_by_token_size()`](lightrag/operate.py:64)
   - Stores chunks in `text_chunks` KV storage and `chunks_vdb` vector storage

   **Stage 2 — Entity Extraction + Merge** (inside `process_document()`):
   - Calls [`self._process_extract_entities()`](lightrag/lightrag.py:1795) which calls [`extract_entities()`](lightrag/operate.py:1887) then [`merge_nodes_and_edges()`](lightrag/operate.py:1485)
   - On success: sets doc status to `PROCESSED`
   - On failure: sets doc status to `FAILED` with error message

### 4.2 Chunking — [`chunking_by_token_size()`](lightrag/operate.py:64)

```python
def chunking_by_token_size(
    content: str,                      # Text to chunk
    overlap_token_size: int = 100,     # Token overlap between chunks
    max_token_size: int = 1200,        # Maximum tokens per chunk
    tiktoken_model: str = "gpt-4o-mini",  # Tokenizer model
    content_type: str = "text",        # "text" or "char"
) -> dict[str, TextChunkSchema]
```

**Algorithm:**
- If `content_type == "char"`: splits by character count (no tokenizer needed)
- Otherwise: uses tiktoken to encode → splits encoded tokens into chunks of `max_token_size` with `overlap_token_size` overlap → decodes back to text
- Returns a dict mapping chunk ID → `TextChunkSchema`:
  ```python
  class TextChunkSchema(TypedDict):
      tokens: int           # Token count
      content: str          # Chunk text
      full_doc_id: str      # Source document ID
      chunk_order_index: int  # Position in document
  ```

### 4.3 Entity & Relationship Extraction — [`extract_entities()`](lightrag/operate.py:1887)

```python
async def extract_entities(
    chunks: dict[str, TextChunkSchema],
    knowledge_graph_inst: BaseGraphStorage,
    entity_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    global_config: dict,
) -> dict | None
```

**Parameters via `global_config`:**
- `llm_model_func` — The LLM callable
- `entity_extract_max_gleaning` — Number of extra extraction passes (default: 1)
- `llm_model_max_async` — Semaphore limit for concurrent LLM calls
- `entity_types` — List of entity types to extract (default: Organization, Person, Location, Event, Technology, Equipment, Product, Document, Category)

**Internal flow:**

1. **[`_process_single_content()`](lightrag/operate.py:1932)** — Called per chunk:
   - Checks LLM cache for prior extraction results via [`_get_cached_extraction_results()`](lightrag/operate.py:724)
   - If not cached, builds the entity extraction prompt from `PROMPTS["entity_extraction"]` with `{entity_types}`, `{input_text}`, `{tuple_delimiter}`, `{record_delimiter}`, `{completion_delimiter}`
   - Sends to LLM
   - **Gleaning**: For `entity_extract_max_gleaning` iterations, appends `PROMPTS["entity_continue_extraction"]` and sends again. This prompt asks the LLM to identify any entities it missed.
   - Processes result via [`_process_extraction_result()`](lightrag/operate.py:816)

2. **[`_process_extraction_result()`](lightrag/operate.py:816)** — Parses the LLM output:
   - Calls [`_parse_extraction_result()`](lightrag/operate.py:901) to split raw text into records
   - For each record, dispatches to:
     - [`_handle_single_entity_extraction()`](lightrag/operate.py:314) — Parses entity record (requires ≥ 4 attributes: type marker, name, type, description)
     - [`_handle_single_relationship_extraction()`](lightrag/operate.py:384) — Parses relationship record (requires ≥ 5 attributes: type marker, source, target, description, weight)

3. **[`_handle_single_entity_extraction()`](lightrag/operate.py:314)**:
   ```python
   async def _handle_single_entity_extraction(
       record_attributes: list[str],  # Parsed fields from LLM output
       chunk_key: str,                # Source chunk ID
   ) -> dict | None
   ```
   - Validates `record_attributes[0]` contains `"entity"`
   - Normalizes entity name (uppercase, trim quotes) via [`normalize_extracted_info()`](lightrag/utils.py:1804)
   - Returns: `{"entity_name": str, "entity_type": str, "description": str, "source_id": str}`

4. **[`_handle_single_relationship_extraction()`](lightrag/operate.py:384)**:
   ```python
   async def _handle_single_relationship_extraction(
       record_attributes: list[str],
       chunk_key: str,
   ) -> dict | None
   ```
   - Validates `record_attributes[0]` contains `"relationship"`
   - Normalizes source/target names
   - Parses weight (float, clamped to 0.0–1.0)
   - Returns: `{"src_id": str, "tgt_id": str, "weight": float, "description": str, "source_id": str, "keywords": str}`

### 4.4 Knowledge Graph Merging — [`merge_nodes_and_edges()`](lightrag/operate.py:1485)

```python
async def merge_nodes_and_edges(
    entity_data: list[dict],           # Extracted entities
    relationship_data: list[dict],     # Extracted relationships
    knowledge_graph_inst: BaseGraphStorage,
    entity_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    global_config: dict,
)
```

**Three-phase algorithm:**

**Phase 1 — Merge entities** via [`_locked_process_entity_name()`](lightrag/operate.py:1559):
- Groups entities by name
- For each unique entity name, acquires a keyed lock (prevents race conditions)
- Calls [`_merge_nodes_then_upsert()`](lightrag/operate.py:1224):
  - Checks if node exists in graph
  - If exists: merges `source_id` lists, combines descriptions via [`_handle_entity_relation_summary()`](lightrag/operate.py:119)
  - If new: creates node with entity data
  - Upserts node to graph storage
- After all entities: batch upserts entity data to `full_entities` KV storage and `entities_vdb` vector storage

**Phase 2 — Merge relationships** via [`_locked_process_edges()`](lightrag/operate.py:1682):
- Groups relationships by sorted `(src, tgt)` pair (undirected)
- For each unique edge, acquires a keyed lock
- Calls [`_merge_edges_then_upsert()`](lightrag/operate.py:1316):
  - Checks if edge exists
  - If exists: merges descriptions, combines keywords, recalculates weight
  - If new: creates edge
  - Upserts to graph storage
- After all relationships: batch upserts to `full_relations` KV storage and `relationships_vdb` vector storage

**Phase 3 — Persist**:
- Calls `index_done_callback()` on all storages to flush to disk

### 4.5 Entity/Relation Description Summarization — [`_handle_entity_relation_summary()`](lightrag/operate.py:119)

```python
async def _handle_entity_relation_summary(
    entity_or_relation_name: str,
    description: str,
    global_config: dict,
) -> str
```

**Map-reduce algorithm:**
- Splits combined descriptions by the separator `GRAPH_FIELD_SEP` (`<SEP>`)
- If total tokens < `summary_length_recommended` (default 200), returns as-is
- If `force_llm_summary_on_merge` threshold met:
  - Iteratively batches descriptions to fit within `llm_model_max_token_size`
  - Each batch is summarized via [`_summarize_descriptions()`](lightrag/operate.py:251) which calls the LLM with `PROMPTS["summarize_entity_descriptions"]`
  - Repeats until single summary remains or further reduction is not possible

### 4.6 Query Execution — [`LightRAG.aquery()`](lightrag/lightrag.py:2047)

```python
async def aquery(
    self,
    query: str,
    param: QueryParam = QueryParam(),
    system_prompt: str | None = None,
) -> str | AsyncIterator[str]
```

**Dispatch logic:**
- `mode in ("local", "global", "hybrid", "mix")` → [`kg_query()`](lightrag/operate.py:2092)
- `mode == "naive"` → [`naive_query()`](lightrag/operate.py:3570)
- `mode == "bypass"` → Direct LLM call with no retrieval context

### 4.7 Knowledge Graph Query — [`kg_query()`](lightrag/operate.py:2092)

```python
async def kg_query(
    query: str,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    chunks_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage,
    global_config: dict,
    hashing_kv: BaseKVStorage,      # Cache storage
    system_prompt: str | None = None,
    query_param: QueryParam = QueryParam(),
) -> str | AsyncIterator[str]
```

**Step-by-step flow:**

1. **Cache check**: Computes hash of (query + mode + system_prompt) via [`handle_cache()`](lightrag/utils.py:1032). If cached response exists and `enable_llm_cache=True`, returns it.

2. **Keyword extraction**: Calls [`get_keywords_from_query()`](lightrag/operate.py:2251) → [`extract_keywords_only()`](lightrag/operate.py:2283):
   - Sends query to LLM with `PROMPTS["keywords_extraction"]`
   - Parses result into `GPTKeywordExtractionFormat` with `high_level_keywords` (themes) and `low_level_keywords` (specific entities)

3. **Context building**: Calls [`_build_query_context()`](lightrag/operate.py:2456):

   **For `mode="local"`:**
   - Searches `entities_vdb` with low-level keywords → [`_get_node_data()`](lightrag/operate.py:2998)
   - Expands via [`_find_most_related_edges_from_entities()`](lightrag/operate.py:3056) — traverses graph edges from found entities
   - Finds chunks via [`_find_related_text_unit_from_entities()`](lightrag/operate.py:3112) and [`_find_related_text_unit_from_relations()`](lightrag/operate.py:3364)
   - Applies optional reranking via [`apply_rerank_if_enabled()`](lightrag/utils.py:2308)
   - Truncates to token budget

   **For `mode="global"`:**
   - Same as local but uses high-level keywords

   **For `mode="hybrid"`:**
   - Runs both local and global pipelines
   - Merges results via round-robin interleaving (fair combination)

   **For `mode="mix"`:**
   - Runs hybrid pipeline PLUS [`_get_vector_context()`](lightrag/operate.py:2402) for naive chunk retrieval
   - Appends raw chunks to the context

4. **LLM response generation**: Builds final prompt using `PROMPTS["rag_response"]` template with the assembled context, sends to LLM via [`use_llm_func_with_cache()`](lightrag/utils.py:1648)

5. **Cache save**: Stores result in `llm_response_cache` via [`save_to_cache()`](lightrag/utils.py:1072)

### 4.8 Context Building Detail — [`_build_query_context()`](lightrag/operate.py:2456)

```python
async def _build_query_context(
    query: str,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage,
    global_config: dict,
    query_param: QueryParam,
    using_keywords: list[str],        # Which keywords to use
    using_mode: str,                  # "local", "global", "hybrid", "mix"
) -> str
```

**Entity retrieval** — [`_get_node_data()`](lightrag/operate.py:2998):
```python
async def _get_node_data(
    query: str,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    top_k: int,
    cosine_threshold: float,
) -> list[dict]
```
- Queries `entities_vdb` with keyword text
- Retrieves full node data from graph via batch operations
- Returns entities sorted by degree (connectivity)

**Edge expansion** — [`_find_most_related_edges_from_entities()`](lightrag/operate.py:3056):
```python
async def _find_most_related_edges_from_entities(
    entity_node_ids: list[str],
    knowledge_graph_inst: BaseGraphStorage,
    query_param: QueryParam,
) -> list[dict]
```
- For each entity, fetches all connected edges via `get_node_edges()`
- Retrieves edge data in batch via `get_edges_batch()`
- Ranks by edge degree

**Chunk selection** — [`_find_related_text_unit_from_entities()`](lightrag/operate.py:3112):
```python
async def _find_related_text_unit_from_entities(
    entity_node_datas: list[dict],
    edge_datas: list[dict],
    text_chunks_db: BaseKVStorage,
    query_param: QueryParam,
    global_config: dict,
    query_text: str = "",
    chunks_vdb: BaseVectorStorage | None = None,
) -> dict
```
- Collects all `source_id` chunk references from entities and edges
- Selects chunks using one of two methods:
  - **WEIGHT** ([`pick_by_weighted_polling()`](lightrag/utils.py:2048)): Assigns linear gradient weights based on entity/edge ranking, then polls fairly
  - **VECTOR** ([`pick_by_vector_similarity()`](lightrag/utils.py:2128)): Computes cosine similarity between query embedding and chunk embeddings, sorts by similarity

**Round-robin merging** (for hybrid/mix modes):
- Takes local entities list and global entities list
- Interleaves them: `[local[0], global[0], local[1], global[1], ...]`
- Deduplicates while maintaining order
- Same for relations and chunks

### 4.9 Naive Query — [`naive_query()`](lightrag/operate.py:3570)

```python
async def naive_query(
    query: str,
    chunks_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage,
    global_config: dict,
    hashing_kv: BaseKVStorage,
    query_param: QueryParam,
    system_prompt: str | None = None,
) -> str | AsyncIterator[str]
```

- Simple RAG: embeds query → searches `chunks_vdb` → retrieves chunk text → sends to LLM with `PROMPTS["naive_rag_response"]`
- No knowledge graph involvement

---

## 5. Storage Architecture

### 5.1 Abstract Base Classes

All storage types inherit from [`StorageNameSpace`](lightrag/base.py:162):
```python
@dataclass
class StorageNameSpace(ABC):
    namespace: str            # Unique identifier for this storage
    global_config: dict       # Shared configuration
    async def initialize(self): ...
    async def index_done_callback(self): ...
    async def finalize(self): ...
    @abstractmethod
    async def drop(self) -> dict[str, str]: ...
```

**[`BaseKVStorage`](lightrag/base.py:307)** — Key-value stores for documents, chunks, entities, relations, and cache:
```python
@dataclass
class BaseKVStorage(StorageNameSpace, ABC):
    embedding_func: EmbeddingFunc
    async def get_by_id(self, id: str) -> dict | None: ...
    async def get_by_ids(self, ids: list[str]) -> list[dict]: ...
    async def filter_keys(self, keys: set[str]) -> set[str]: ...
    @abstractmethod
    async def upsert(self, data: dict[str, dict]) -> None: ...
    @abstractmethod
    async def delete(self, ids: list[str]) -> None: ...
```

**[`BaseVectorStorage`](lightrag/base.py:207)** — Embedding vector stores for similarity search:
```python
@dataclass
class BaseVectorStorage(StorageNameSpace, ABC):
    embedding_func: EmbeddingFunc
    @abstractmethod
    async def query(self, query: str, top_k: int, ...) -> list[dict]: ...
    @abstractmethod
    async def upsert(self, data: dict[str, dict]) -> None: ...
    @abstractmethod
    async def delete_entity(self, entity_name: str) -> None: ...
    @abstractmethod
    async def delete_entity_relation(self, entity_name: str) -> None: ...
    @abstractmethod
    async def get_by_id(self, id: str) -> dict | None: ...
    @abstractmethod
    async def get_by_ids(self, ids: list[str]) -> list[dict]: ...
    @abstractmethod
    async def delete(self, ids: list[str]): ...
    @abstractmethod
    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]: ...
```

**[`BaseGraphStorage`](lightrag/base.py:348)** — The knowledge graph itself:
```python
@dataclass
class BaseGraphStorage(StorageNameSpace, ABC):
    # Node operations
    async def has_node(self, node_id: str) -> bool: ...
    async def get_node(self, node_id: str) -> dict | None: ...
    async def node_degree(self, node_id: str) -> int: ...
    async def upsert_node(self, node_id: str, node_data: dict) -> None: ...
    async def delete_node(self, node_id: str) -> None: ...
    async def remove_nodes(self, nodes: list[str]): ...
    async def get_all_labels(self) -> list[str]: ...
    async def get_all_nodes(self) -> list[dict]: ...

    # Edge operations (undirected)
    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool: ...
    async def get_edge(self, source_node_id: str, target_node_id: str) -> dict | None: ...
    async def edge_degree(self, src_id: str, tgt_id: str) -> int: ...
    async def upsert_edge(self, source_node_id: str, target_node_id: str, edge_data: dict) -> None: ...
    async def remove_edges(self, edges: list[tuple[str, str]]): ...
    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None: ...
    async def get_all_edges(self) -> list[dict]: ...

    # Batch operations (with default implementations)
    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]: ...
    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]: ...
    async def edge_degrees_batch(self, edges: list[tuple[str, str]]) -> dict[str, int]: ...
    async def get_edges_batch(self, edges: list[tuple[str, str]]) -> dict[tuple, dict]: ...
    async def get_nodes_edges_batch(self, node_ids: list[str]) -> dict[str, list[tuple]]: ...

    # Chunk-based retrieval
    async def get_nodes_by_chunk_ids(self, chunk_ids: list[str]) -> list[dict]: ...
    async def get_edges_by_chunk_ids(self, chunk_ids: list[str]) -> list[dict]: ...

    # Subgraph
    async def get_knowledge_graph(self, node_label: str, max_depth: int, ...) -> KnowledgeGraph: ...
```

**[`DocStatusStorage`](lightrag/base.py:712)** — Document lifecycle tracking:
```python
@dataclass
class DocStatusStorage(BaseKVStorage, ABC):
    async def get_docs_by_status(self, status: DocStatus) -> dict[str, Any]: ...
    async def get_docs_by_track_id(self, track_id: str, ...) -> dict[str, Any]: ...
    async def get_docs_paginated(self, page: int, page_size: int, ...) -> dict[str, Any]: ...
    async def get_all_status_counts(self) -> dict[str, int]: ...
```

### 5.2 Default Implementations

| Storage Type | Default Class | Backend | File Format |
|-------------|---------------|---------|-------------|
| KV Storage | [`JsonKVStorage`](lightrag/kg/json_kv_impl.py:27) | JSON files | `kv_store_{namespace}.json` |
| Vector Storage | [`NanoVectorDBStorage`](lightrag/kg/nano_vector_db_impl.py:26) | nano_vectordb | `vdb_{namespace}.json` |
| Graph Storage | [`NetworkXStorage`](lightrag/kg/networkx_impl.py:26) | NetworkX + GraphML | `graph_{namespace}.graphml` |
| Doc Status | [`JsonDocStatusStorage`](lightrag/kg/json_doc_status_impl.py:30) | JSON files | `kv_store_doc_status.json` |

### 5.3 Storage Registry — [`lightrag/kg/__init__.py`](lightrag/kg/__init__.py)

```python
STORAGE_IMPLEMENTATIONS = {
    "KVStorage": ["JsonKVStorage", ...],
    "VectorStorage": ["NanoVectorDBStorage", "MilvusVectorDBStorage", ...],
    "GraphStorage": ["NetworkXStorage", "Neo4JStorage", "MemgraphStorage", ...],
    "DocStatusStorage": ["JsonDocStatusStorage", ...],
}

STORAGES = {
    "JsonKVStorage": "lightrag.kg.json_kv_impl",
    "NanoVectorDBStorage": "lightrag.kg.nano_vector_db_impl",
    "NetworkXStorage": "lightrag.kg.networkx_impl",
    # ... more mappings
}
```

The [`verify_storage_implementation()`](lightrag/kg/__init__.py:107) function validates that a named storage class is compatible with its required storage type.

### 5.4 NameSpace Constants — [`lightrag/namespace.py`](lightrag/namespace.py)

```python
class NameSpace:
    KV_STORE_FULL_DOCS = "full_docs"
    KV_STORE_TEXT_CHUNKS = "text_chunks"
    KV_STORE_FULL_ENTITIES = "full_entities"
    KV_STORE_FULL_RELATIONS = "full_relations"
    KV_STORE_LLM_RESPONSE_CACHE = "llm_response_cache"
    KV_STORE_DOC_STATUS = "doc_status"
    VECTOR_STORE_ENTITIES = "entities"
    VECTOR_STORE_RELATIONSHIPS = "relationships"
    VECTOR_STORE_CHUNKS = "chunks"
    GRAPH_STORE_ENTITY_RELATION = "entity_relation"
```

Each storage instance is initialized in [`LightRAG.__post_init__()`](lightrag/lightrag.py:385) with its corresponding namespace, which determines the filename and data isolation.

---

## 6. Concurrency & Locking Model

### 6.1 Lock Types — [`lightrag/kg/shared_storage.py`](lightrag/kg/shared_storage.py)

**[`UnifiedLock`](lightrag/kg/shared_storage.py:120)** — Wraps either `asyncio.Lock` (single process) or `multiprocessing.Lock` (multi-process):
```python
class UnifiedLock(Generic[T]):
    def __init__(self, lock: T, name: str = "", ...): ...
    async def __aenter__(self): ...   # For async contexts
    async def __aexit__(self, ...): ...
    def __enter__(self): ...          # For sync contexts
    def __exit__(self, ...): ...
```

**[`KeyedUnifiedLock`](lightrag/kg/shared_storage.py:493)** — Per-key locking with deadlock prevention:
```python
class KeyedUnifiedLock:
    def __call__(self, namespace: str, *keys: str, ...) -> _KeyedLockContext: ...
```
- **Deadlock prevention**: Always acquires locks in sorted key order
- **Reference counting**: Tracks lock usage, cleans up idle locks periodically
- **Multi-key acquisition**: [`_KeyedLockContext`](lightrag/kg/shared_storage.py:781) acquires all requested keys atomically (in sorted order)

### 6.2 Global Lock Instances

| Lock Getter | Purpose |
|------------|---------|
| [`get_internal_lock()`](lightrag/kg/shared_storage.py:828) | Protects shared data structures (pipeline status, update flags) |
| [`get_storage_lock()`](lightrag/kg/shared_storage.py:840) | Protects storage read/write operations |
| [`get_pipeline_status_lock()`](lightrag/kg/shared_storage.py:852) | Protects document processing pipeline state changes |
| [`get_graph_db_lock()`](lightrag/kg/shared_storage.py:864) | Protects graph database operations during deletion |
| [`get_storage_keyed_lock()`](lightrag/kg/shared_storage.py:876) | Per-entity/per-edge keyed locks for merge operations |
| [`get_data_init_lock()`](lightrag/kg/shared_storage.py:888) | Protects one-time data initialization |

### 6.3 Initialization — [`initialize_share_data()`](lightrag/kg/shared_storage.py:955)

```python
def initialize_share_data(workers: int = 1):
```
- `workers=1`: Uses `asyncio.Lock()` (lightweight, single-process)
- `workers>1`: Uses `multiprocessing.Manager().Lock()` (cross-process safe)
- Creates all global locks and shared data structures

### 6.4 Update Flags (Cross-Process Cache Invalidation)

When one worker modifies a storage (e.g., inserts new entities), other workers need to know to reload their cached data:

- [`set_all_update_flags(namespace)`](lightrag/kg/shared_storage.py:1121) — Signals all workers that namespace data changed
- [`get_update_flag(namespace)`](lightrag/kg/shared_storage.py:1088) — Checks if current worker needs to reload
- [`clear_all_update_flags(namespace)`](lightrag/kg/shared_storage.py:1135) — Resets flags after reload

Used in [`NetworkXStorage._get_graph()`](lightrag/kg/networkx_impl.py:79) and [`NanoVectorDBStorage._get_client()`](lightrag/kg/nano_vector_db_impl.py:72) to detect when another process has updated the data files.

### 6.5 Async Task Pool — [`priority_limit_async_func_call()`](lightrag/utils.py:435)

```python
def priority_limit_async_func_call(
    max_async: int,               # Max concurrent calls
    max_queue_size: int = 100,    # Max pending tasks
    worker_timeout: int = 600,    # Per-task timeout (seconds)
    health_check_interval: int = 60,  # Health monitoring interval
)
```
- Returns a decorator that wraps async functions with worker pool management
- Used to limit concurrent LLM calls (via `llm_model_max_async`)
- Features: automatic retry, stuck task detection, graceful shutdown

---

## 7. Prompt Engineering

### 7.1 Prompt Templates — [`lightrag/prompt.py`](lightrag/prompt.py)

All prompts are in the `PROMPTS` dict. Key delimiters:
- **Tuple delimiter**: `<|>` — separates fields within a record
- **Record delimiter**: `##` — separates records
- **Completion delimiter**: `<|COMPLETE|>` — marks end of extraction

### 7.2 Entity Extraction Prompt

**`PROMPTS["entity_extraction"]`** — Template variables:
- `{entity_types}` — e.g., `[Organization, Person, Location, Event, ...]`
- `{input_text}` — The chunk text
- `{tuple_delimiter}`, `{record_delimiter}`, `{completion_delimiter}`

Expected LLM output format:
```
("entity"<|>ENTITY_NAME<|>ENTITY_TYPE<|>ENTITY_DESCRIPTION)
##
("relationship"<|>SOURCE_ENTITY<|>TARGET_ENTITY<|>RELATIONSHIP_DESCRIPTION<|>WEIGHT<|>KEYWORDS)
##
<|COMPLETE|>
```

### 7.3 Gleaning Prompt

**`PROMPTS["entity_continue_extraction"]`** — Asks the LLM to find additional entities it may have missed. Used iteratively `entity_extract_max_gleaning` times.

### 7.4 Summarization Prompt

**`PROMPTS["summarize_entity_descriptions"]`** — Template variables:
- `{entity_name}` — The entity being summarized
- `{description_list}` — Numbered list of descriptions to merge

Used when merging duplicate entities with multiple descriptions.

### 7.5 Keyword Extraction Prompt

**`PROMPTS["keywords_extraction"]`** — Extracts from a query:
- `high_level_keywords` — Broad themes/concepts for global search
- `low_level_keywords` — Specific entities/terms for local search

### 7.6 RAG Response Prompts

- **`PROMPTS["rag_response"]`** — For KG-based queries (local/global/hybrid/mix). Variables: `{context_data}`, `{response_type}`, `{user_prompt}`
- **`PROMPTS["naive_rag_response"]`** — For naive mode. Variables: `{content_data}`, `{response_type}`, `{user_prompt}`
- **`PROMPTS["fail_response"]`** — Returned when no relevant context is found

---

## 8. Constants & Configuration Reference

### 8.1 Default Constants — [`lightrag/constants.py`](lightrag/constants.py)

| Constant | Default Value | Purpose |
|----------|---------------|---------|
| `DEFAULT_MAX_GLEANING` | `1` | Extra entity extraction passes |
| `DEFAULT_ENTITY_TYPES` | `[Organization, Person, Location, Event, Technology, Equipment, Product, Document, Category]` | Entity types for extraction |
| `GRAPH_FIELD_SEP` | `"<SEP>"` | Separator for multi-value graph fields |
| `DEFAULT_TOP_K` | `40` | Entities/relations to retrieve per query |
| `DEFAULT_CHUNK_TOP_K` | `20` | Text chunks to retrieve per query |
| `DEFAULT_COSINE_THRESHOLD` | `0.2` | Minimum cosine similarity for VDB results |
| `DEFAULT_MAX_ASYNC` | `4` | Max concurrent LLM calls |
| `DEFAULT_EMBEDDING_BATCH_NUM` | `10` | Embedding batch size |
| `DEFAULT_TEMPERATURE` | `1.0` | LLM temperature |
| `DEFAULT_LLM_CACHE` | `True` | Enable LLM response caching |
| `DEFAULT_CHUNK_SIZE` | `1200` | Tokens per text chunk |
| `DEFAULT_CHUNK_OVERLAP_SIZE` | `100` | Token overlap between chunks |
| `DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE` | `100` | Description count threshold to force LLM summarization |
| `DEFAULT_MAX_PARALLEL_INSERT` | `2` | Max concurrent document insertions |

### 8.2 QueryParam — [`lightrag/base.py`](lightrag/base.py:82)

```python
@dataclass
class QueryParam:
    mode: str = "global"                    # Query mode
    only_need_context: bool = False         # Return context string only
    only_need_prompt: bool = False          # Return assembled prompt only
    response_type: str = "Multiple Paragraphs"  # Desired response format
    stream: bool = False                    # Enable streaming
    top_k: int = DEFAULT_TOP_K             # Entity/relation retrieval count
    max_token_for_text_unit: int = 4000    # Max tokens for text chunk context
    max_token_for_global_context: int = 4000  # Max tokens for global context
    max_token_for_local_context: int = 4000   # Max tokens for local context
    chunk_top_k: int = DEFAULT_CHUNK_TOP_K    # Chunk retrieval count
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD  # VDB similarity threshold
    user_prompt: str | None = None         # Custom user prompt override
    conversation_history: list | None = None  # Multi-turn conversation
    history_turns: int = 3                 # Max conversation turns to include
    ids: list[str] | None = None           # Filter by document IDs
    model_func_on_query: Callable | None = None  # Override LLM for query
    chunk_selection_method: str | None = None    # "WEIGHT" or "VECTOR"
```

---

## 9. LLM Provider Integration

### 9.1 Provider Contract

Every LLM provider must implement an async function with this signature:
```python
async def llm_complete_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list = [],
    keyword_extraction: bool = False,
    **kwargs,
) -> str | AsyncIterator[str]
```

### 9.2 OpenAI — [`lightrag/llm/openai.py`](lightrag/llm/openai.py)

**[`openai_complete_if_cache()`](lightrag/llm/openai.py:109)**:
```python
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError, InvalidResponseError)),
)
async def openai_complete_if_cache(
    model: str,
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list = [],
    base_url: str | None = None,
    api_key: str | None = None,
    stream: bool = False,
    **kwargs,
) -> str | AsyncIterator[str]
```

- Creates async OpenAI client via [`create_openai_async_client()`](lightrag/llm/openai.py:54)
- Builds messages array: `[system, ...history, user(prompt)]`
- Supports streaming via inner async generator
- Tracks token usage via `TokenTracker`
- Removes `<think>` tags from reasoning models via [`remove_think_tags()`](lightrag/utils.py:1640)

**Convenience wrappers**: [`openai_complete()`](lightrag/llm/openai.py:350), [`gpt_4o_complete()`](lightrag/llm/openai.py:372), [`gpt_4o_mini_complete()`](lightrag/llm/openai.py:393)

**[`openai_embed()`](lightrag/llm/openai.py:445)**:
```python
async def openai_embed(
    texts: list[str],
    model: str = "text-embedding-3-small",
    base_url: str | None = None,
    api_key: str | None = None,
    **kwargs,
) -> np.ndarray
```
- Sends texts with `encoding_format="base64"` for efficiency
- Returns numpy array of shape `(len(texts), embedding_dim)`

### 9.3 Ollama — [`lightrag/llm/ollama.py`](lightrag/llm/ollama.py)

**[`_ollama_model_if_cache()`](lightrag/llm/ollama.py:41)** — Core function with retry and streaming support

**[`ollama_model_complete()`](lightrag/llm/ollama.py:125)** — Wrapper that reads model from kwargs:
```python
async def ollama_model_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list = [],
    keyword_extraction: bool = False,
    **kwargs,
) -> str
```

**[`ollama_embed()`](lightrag/llm/ollama.py:141)** — Embedding via Ollama API:
```python
async def ollama_embed(
    texts: list[str],
    embed_model: str,
    host: str = "http://localhost:11434",
    **kwargs,
) -> np.ndarray
```

### 9.4 Model & MultiModel — [`lightrag/llm.py`](lightrag/llm.py)

**[`Model`](lightrag/llm.py:7)** — Wraps a generation function with its kwargs:
```python
class Model(BaseModel):
    gen_func: Callable[[Any], str]
    kwargs: dict[str, Any] = {}
    async def __call__(self, prompt, system_prompt=None, ...): ...
```

**[`MultiModel`](lightrag/llm.py:37)** — Round-robin load distribution:
```python
class MultiModel:
    def __init__(self, models: list[Model]): ...
    def _next_model(self) -> Model:   # Round-robin selection
    async def llm_model_func(self, prompt, ...): ...
```

Usage:
```python
from lightrag.llm import Model, MultiModel

multi = MultiModel(models=[
    Model(gen_func=openai_complete, kwargs={"model": "gpt-4o", "api_key": "key1"}),
    Model(gen_func=openai_complete, kwargs={"model": "gpt-4o", "api_key": "key2"}),
])

rag = LightRAG(llm_model_func=multi.llm_model_func, ...)
```

### 9.5 EmbeddingFunc — [`lightrag/utils.py`](lightrag/utils.py:339)

```python
@dataclass
class EmbeddingFunc:
    embedding_dim: int        # Output dimension
    max_token_size: int       # Max input tokens
    func: Callable            # Async embedding function
```

Used to wrap custom embedding functions with metadata:
```python
embedding_func = EmbeddingFunc(
    embedding_dim=768,
    max_token_size=8192,
    func=lambda texts: ollama_embed(texts, embed_model="nomic-embed-text"),
)
```

---

## 10. API Server

### 10.1 Server Architecture — [`lightrag/api/lightrag_server.py`](lightrag/api/lightrag_server.py)

**[`create_app(args)`](lightrag/api/lightrag_server.py:149)** — Factory function that:

1. Creates a `LightRAG` instance with configured storage, LLM, and embedding functions
2. Sets up FastAPI lifespan (startup/shutdown):
   - [`lifespan()`](lightrag/api/lightrag_server.py:202): Initializes storages, pipeline status, optional auto-scan
3. Configures CORS middleware
4. Registers route groups:
   - **Document routes** — upload, list, delete documents
   - **Query routes** — RAG queries with all modes
   - **Graph routes** — knowledge graph visualization endpoints
   - **Ollama API** — Emulates Ollama API for compatibility
5. Mounts WebUI static files

### 10.2 LLM Configuration — [`LLMConfigCache`](lightrag/api/lightrag_server.py:100)

```python
class LLMConfigCache:
    def __init__(self, args): ...
```
Pre-processes and caches LLM/embedding configuration at startup to avoid repeated parsing.

### 10.3 LLM Binding Factory — [`create_llm_model_func()`](lightrag/api/lightrag_server.py:368)

```python
def create_llm_model_func(binding: str):
```
- `"lollms"` → LoLLMs provider
- `"ollama"` → Ollama provider
- `"openai"` → OpenAI provider (with optimized pre-built client)
- `"azure_openai"` → Azure OpenAI provider
- `"aws_bedrock"` → AWS Bedrock provider

### 10.4 Key Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Redirect to WebUI |
| `GET` | `/health` | System status with storage info |
| `GET` | `/auth-status` | Authentication status |
| `POST` | `/login` | OAuth2 login |
| — | `/documents/*` | Document CRUD (from `document_routes`) |
| — | `/query/*` | RAG queries (from `query_routes`) |
| — | `/graph/*` | Graph visualization (from `graph_routes`) |

### 10.5 Running

```python
def main():
    # Parses CLI args, configures logging, runs uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
```

---

## 11. Data Lifecycle — Deletion & Rebuild

### 11.1 Delete by Document — [`LightRAG.adelete_by_doc_id()`](lightrag/lightrag.py:2215)

```python
async def adelete_by_doc_id(self, doc_id: str) -> DeletionResult
```

**10-step cascade deletion:**

1. **Validate** document exists in `doc_status`
2. **Set status** to `PROCESSING`
3. **Find chunks** belonging to document via `text_chunks` storage
4. **Find affected graph elements** via `chunk_entity_relation_graph.get_nodes_by_chunk_ids()` and `get_edges_by_chunk_ids()`
5. **Rebuild affected entities/relations** that still have chunks from other documents via [`_rebuild_knowledge_from_chunks()`](lightrag/operate.py:462)
6. **Acquire graph DB lock** for atomic graph modifications
7. **Delete chunks** from `chunks_vdb`
8. **Delete orphaned entities** from graph, `entities_vdb`, and `full_entities`
9. **Delete orphaned relations** from graph, `relationships_vdb`, and `full_relations`
10. **Delete document** from `full_docs`, `text_chunks`, `doc_status`; persist all storages

### 11.2 Rebuild After Deletion — [`_rebuild_knowledge_from_chunks()`](lightrag/operate.py:462)

```python
async def _rebuild_knowledge_from_chunks(
    affected_nodes: list[dict],
    affected_edges: list[dict],
    chunk_ids_to_delete: set[str],
    knowledge_graph_inst: BaseGraphStorage,
    entity_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    global_config: dict,
) -> tuple[list[str], list[str], list[tuple]]
```

- For each affected entity: rebuilds description from remaining chunks' cached extraction results via [`_rebuild_single_entity()`](lightrag/operate.py:934)
- For each affected relationship: rebuilds similarly via [`_rebuild_single_relationship()`](lightrag/operate.py:1088)
- Returns lists of orphaned entities, relations, and edges to delete

### 11.3 Other Deletion Methods

- [`adelete_by_entity(entity_name)`](lightrag/lightrag.py:2588) — Removes entity and its relations
- [`adelete_by_relation(src, tgt)`](lightrag/lightrag.py:2618) — Removes a specific relation
- [`amerge_entities(source, target, ...)`](lightrag/lightrag.py:2836) — Merges two entities into one

### 11.4 CRUD Operations

```python
# Create
await rag.acreate_entity(entity_name, entity_data)
await rag.acreate_relation(src, tgt, relation_data)

# Edit
await rag.aedit_entity(entity_name, entity_data)
await rag.aedit_relation(src, tgt, relation_data)

# Delete
await rag.adelete_by_entity(entity_name)
await rag.adelete_by_relation(src, tgt)

# Merge
await rag.amerge_entities(source_entity, target_entity, strategy={"description": "longest"})
```

---

## 12. Export & Utilities

### 12.1 Export — [`LightRAG.aexport_data()`](lightrag/lightrag.py:2889)

```python
async def aexport_data(
    self,
    output_path: str,          # Output file path
    file_format: str = "csv",  # "csv", "excel", "md", "txt"
    include_vector_data: bool = False,
)
```

Delegates to [`aexport_data()`](lightrag/utils.py:1234) in utils, which exports entities and relations from all storages.

### 12.2 Custom KG Insertion — [`LightRAG.ainsert_custom_kg()`](lightrag/lightrag.py:1851)

```python
async def ainsert_custom_kg(
    self,
    custom_kg: KnowledgeGraph,  # Pre-built graph with nodes and edges
)
```

Allows inserting a pre-constructed `KnowledgeGraph` (from [`lightrag/types.py`](lightrag/types.py)) directly into the storage, bypassing the extraction pipeline.

### 12.3 Token Tracking — [`TokenTracker`](lightrag/utils.py:2251)

```python
class TokenTracker:
    def reset(self): ...
    def add_usage(self, token_counts): ...
    def get_usage(self) -> dict: ...
    def __str__(self) -> str: ...
```

Tracks prompt tokens, completion tokens, and total tokens across all LLM calls.

### 12.4 Reranking — [`lightrag/rerank.py`](lightrag/rerank.py)

```python
# Generic reranking with retry
async def generic_rerank_api(
    query: str,
    documents: list[str],
    base_url: str,
    api_key: str,
    model: str,
    top_n: int = 5,
    ...,
) -> dict

# Provider-specific wrappers
async def cohere_rerank(query, documents, model, api_key, top_n) -> dict
async def jina_rerank(query, documents, model, api_key, top_n) -> dict
async def ali_rerank(query, documents, model, api_key, top_n) -> dict
```

Reranking is applied during query context building via [`apply_rerank_if_enabled()`](lightrag/utils.py:2308) when configured in `addon_params`.

### 12.5 Key Utility Functions — [`lightrag/utils.py`](lightrag/utils.py)

| Function | Line | Purpose |
|----------|------|---------|
| [`compute_mdhash_id()`](lightrag/utils.py:370) | 370 | MD5-based content hashing for IDs |
| [`compute_args_hash()`](lightrag/utils.py:349) | 349 | Hash computation for cache keys |
| [`handle_cache()`](lightrag/utils.py:1032) | 1032 | Check cache for existing results |
| [`save_to_cache()`](lightrag/utils.py:1072) | 1072 | Save results to cache |
| [`use_llm_func_with_cache()`](lightrag/utils.py:1648) | 1648 | Unified LLM call with caching and text sanitization |
| [`truncate_list_by_token_size()`](lightrag/utils.py:1007) | 1007 | Trim data lists to fit token budget |
| [`normalize_extracted_info()`](lightrag/utils.py:1804) | 1804 | Normalize entity/relation names (uppercase, trim, clean) |
| [`pick_by_weighted_polling()`](lightrag/utils.py:2048) | 2048 | Linear gradient weighted polling for chunk selection |
| [`pick_by_vector_similarity()`](lightrag/utils.py:2128) | 2128 | Cosine similarity-based chunk selection |
| [`pack_user_ass_to_openai_messages()`](lightrag/utils.py:987) | 987 | Format conversation as OpenAI message array |
| [`split_string_by_multi_markers()`](lightrag/utils.py:994) | 994 | Split text by multiple delimiter patterns |
| [`always_get_an_event_loop()`](lightrag/utils.py:1209) | 1209 | Get or create an asyncio event loop |

### 12.6 DocStatus State Machine — [`lightrag/base.py`](lightrag/base.py:675)

```python
class DocStatus(str, Enum):
    PENDING = "pending"         # Queued for processing
    PROCESSING = "processing"   # Currently being processed
    PROCESSED = "processed"     # Successfully completed
    FAILED = "failed"           # Processing failed

@dataclass
class DocProcessingStatus:
    content_summary: str          # First ~100 chars of content
    content_length: int           # Total character count
    status: DocStatus             # Current status
    created_at: str               # ISO timestamp
    updated_at: str               # ISO timestamp
    chunks_count: int | None      # Number of chunks (after processing)
    error: str | None             # Error message (if failed)
    track_id: str | None          # Batch tracking ID
    file_path: str | None         # Source file path
```

### 12.7 DeletionResult — [`lightrag/base.py`](lightrag/base.py:772)

```python
@dataclass
class DeletionResult:
    status: str                     # "success" or "error"
    message: str                    # Human-readable message
    doc_id: str | None              # Deleted document ID
    deleted_chunks: int             # Number of chunks removed
    deleted_entities: int           # Number of entities removed
    deleted_relations: int          # Number of relations removed
    rebuilt_entities: int           # Number of entities rebuilt
    rebuilt_relations: int          # Number of relations rebuilt
```

---

## Appendix: Complete Data Flow Diagram

```
User inserts document
    │
    ▼
LightRAG.ainsert(text)
    │
    ├──▶ apipeline_enqueue_documents()
    │       ├── compute_mdhash_id(text) → doc_id
    │       ├── Filter duplicates via full_docs.filter_keys()
    │       ├── Create DocProcessingStatus(PENDING)
    │       ├── doc_status.upsert()
    │       └── full_docs.upsert()
    │
    └──▶ apipeline_process_enqueue_documents()
            │
            ├── Get PENDING docs from doc_status
            ├── For each document (via semaphore):
            │
            │   ▼ STAGE 1: CHUNKING
            │   ├── chunking_by_token_size(text, 1200, 100)
            │   │     └── Returns {chunk_id: TextChunkSchema}
            │   ├── text_chunks.upsert(chunks)
            │   └── chunks_vdb.upsert(chunks)  [embeds chunk text]
            │
            │   ▼ STAGE 2: EXTRACTION
            │   ├── extract_entities(chunks)
            │   │     ├── For each chunk (via semaphore):
            │   │     │   ├── Check LLM cache
            │   │     │   ├── Build prompt: PROMPTS["entity_extraction"]
            │   │     │   ├── LLM call → raw extraction text
            │   │     │   ├── Gleaning: PROMPTS["entity_continue_extraction"] × N
            │   │     │   └── _process_extraction_result()
            │   │     │         ├── _parse_extraction_result() → records
            │   │     │         ├── _handle_single_entity_extraction() × M
            │   │     │         └── _handle_single_relationship_extraction() × K
            │   │     └── Returns {entities: [...], relationships: [...]}
            │   │
            │   └── merge_nodes_and_edges(entities, relationships)
            │         ├── Phase 1: For each unique entity (keyed lock):
            │         │     └── _merge_nodes_then_upsert()
            │         │           ├── Check graph.has_node()
            │         │           ├── If exists: merge descriptions
            │         │           │     └── _handle_entity_relation_summary()
            │         │           └── graph.upsert_node()
            │         │
            │         ├── Batch: full_entities.upsert(), entities_vdb.upsert()
            │         │
            │         ├── Phase 2: For each unique edge (keyed lock):
            │         │     └── _merge_edges_then_upsert()
            │         │           ├── Check graph.has_edge()
            │         │           ├── If exists: merge descriptions, keywords, weight
            │         │           └── graph.upsert_edge()
            │         │
            │         ├── Batch: full_relations.upsert(), relationships_vdb.upsert()
            │         │
            │         └── Phase 3: index_done_callback() on all storages
            │
            └── Update doc_status → PROCESSED
```

```
User queries
    │
    ▼
LightRAG.aquery(query, QueryParam(mode="hybrid"))
    │
    ├── mode in (local,global,hybrid,mix) ──▶ kg_query()
    │     │
    │     ├── handle_cache() → check for cached answer
    │     │
    │     ├── get_keywords_from_query()
    │     │     ├── LLM call: PROMPTS["keywords_extraction"]
    │     │     └── Returns {high_level: [...], low_level: [...]}
    │     │
    │     ├── _build_query_context()
    │     │     │
    │     │     ├── LOCAL path (low_level keywords):
    │     │     │   ├── entities_vdb.query(keywords) → entity IDs
    │     │     │   ├── _get_node_data() → entity details from graph
    │     │     │   ├── _find_most_related_edges_from_entities() → edges
    │     │     │   ├── _find_related_text_unit_from_entities() → chunks
    │     │     │   └── apply_rerank_if_enabled()
    │     │     │
    │     │     ├── GLOBAL path (high_level keywords):
    │     │     │   └── (same steps with different keywords)
    │     │     │
    │     │     ├── HYBRID: round-robin merge(local, global)
    │     │     │
    │     │     ├── MIX: hybrid + _get_vector_context(chunks_vdb)
    │     │     │
    │     │     └── Truncate to token budgets → context string
    │     │
    │     ├── LLM call: PROMPTS["rag_response"] with context
    │     │
    │     └── save_to_cache()
    │
    ├── mode == "naive" ──▶ naive_query()
    │     ├── chunks_vdb.query(query_text)
    │     ├── text_chunks_db.get_by_ids()
    │     └── LLM call: PROMPTS["naive_rag_response"]
    │
    └── mode == "bypass" ──▶ Direct LLM call (no retrieval)
```

---

*This document covers the complete LightRAG codebase as of the current version. For production deployments, refer to the [Docker deployment docs](docs/DockerDeployment.md) and [K8s deployment scripts](k8s-deploy/README.md).*
