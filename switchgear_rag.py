"""Switchgear & Circuit Breaker knowledge-graph engine for the LangGraph deep-research pipeline.

This module wraps LightRAG and exposes a minimal, stable contract for the surrounding
LangGraph orchestrator:

    1. ``build_or_update_graph(...)`` -- ingest MinerU-extracted markdown into the
       switchgear knowledge graph. LightRAG merges/deduplicates entities and
       relationships into the *existing* graph, so the graph evolves incrementally
       every time new manuals are added. No graph rebuild is required.

    2. ``retrieve_context(...)`` -- given a user query, return the relevant chunks and
       their source references *without* generating a final answer. LangGraph's deep
       research stage consumes these chunks (alongside web / Windchill / other sources)
       to compose the final answer.

LightRAG's role ends at retrieval; answer synthesis happens downstream in LangGraph.

All runtime configuration (entity types, workspace, input/working dirs, LLM and
embedding bindings) is sourced from the project ``.env`` so this module stays in lockstep
with the server configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv

from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.llm.ollama import ollama_embed
from lightrag.utils import EmbeddingFunc, logger

try:  # Progress bars are optional; ingestion still works without tqdm installed.
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is unavailable.
    tqdm = None

try:  # tiktoken gives an accurate token count for chunk estimation.
    import tiktoken

    _TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fall back to a rough char-based estimate.
    _TOKEN_ENCODER = None

# Load the project .env without overriding real environment variables.
load_dotenv(dotenv_path=".env", override=False)

# --- Resolved configuration (single source of truth: .env) ---------------------------
INPUT_DIR = os.getenv("INPUT_DIR", "./SWGRinput")
MINERU_INPUT_DIR = os.getenv(
    "MINERU_INPUT_DIR",
    "/home/motormaven/chandan/projects/OptiFit/DeepResearch/switchgears/mineru_hybrid",
)
WORKING_DIR = os.getenv("WORKING_DIR", "./SWGRgraph")
WORKSPACE = os.getenv("WORKSPACE", "switchgear")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "5000"))
CHUNK_OVERLAP_SIZE = int(os.getenv("CHUNK_OVERLAP_SIZE", "200"))
CHUNK_SPLIT_BY_CHARACTER = os.getenv("CHUNK_SPLIT_BY_CHARACTER", "\n\n")

# Concurrency tuning (governs KG-build throughput; cap to the LLM provider's rate limits).
# Defaults are tuned for a Gemini paid Tier 1 quota (~1000 RPM). Lower MAX_ASYNC /
# MAX_PARALLEL_INSERT for free-tier keys to avoid 429 rate-limit errors.
LLM_MODEL_MAX_ASYNC = int(os.getenv("MAX_ASYNC", "24"))
MAX_PARALLEL_INSERT = int(os.getenv("MAX_PARALLEL_INSERT", "6"))
EMBEDDING_FUNC_MAX_ASYNC = int(os.getenv("EMBEDDING_FUNC_MAX_ASYNC", "16"))
EMBEDDING_BATCH_NUM = int(os.getenv("EMBEDDING_BATCH_NUM", "32"))
# Gleaning passes per chunk: higher = more entities but more LLM calls (1 is a good default).
MAX_GLEANING = int(os.getenv("MAX_GLEANING", "1"))

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
LLM_BINDING_HOST = os.getenv("LLM_BINDING_HOST", "https://api.openai.com/v1")
LLM_BINDING_API_KEY = (
    os.getenv("LLM_BINDING_API_KEY")
    or os.getenv("GEMINI_API_KEY")
    or os.getenv("OPENAI_API_KEY")
)

EMBEDDING_BINDING = os.getenv("EMBEDDING_BINDING", "ollama").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3:latest")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
EMBEDDING_BINDING_HOST = os.getenv("EMBEDDING_BINDING_HOST", "http://localhost:11434")
EMBEDDING_BINDING_API_KEY = os.getenv("EMBEDDING_BINDING_API_KEY")
MAX_EMBED_TOKENS = int(os.getenv("OLLAMA_EMBEDDING_NUM_CTX", "8192"))

SUPPORTED_EXTENSIONS = (".md", ".markdown")
PRIMARY_MARKDOWN_FILE = "content.md"
FALLBACK_MARKDOWN_FILE = "content.raw.md"
IMAGE_MARKDOWN_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def _count_tokens(text: str) -> int:
    """Best-effort token count (tiktoken if available, else ~4 chars/token heuristic)."""
    if _TOKEN_ENCODER is not None:
        return len(_TOKEN_ENCODER.encode(text))
    return max(1, len(text) // 4)


def _estimate_chunk_count(text: str) -> int:
    """Estimate how many chunks LightRAG will split ``text`` into.

    Mirrors LightRAG token-window chunking: a sliding window of CHUNK_SIZE tokens with
    CHUNK_OVERLAP_SIZE overlap. Used only to size the chunk progress bar, so an estimate
    is sufficient.
    """
    total_tokens = _count_tokens(text)
    step = max(1, CHUNK_SIZE - CHUNK_OVERLAP_SIZE)
    if total_tokens <= CHUNK_SIZE:
        return 1
    return 1 + -(-(total_tokens - CHUNK_SIZE) // step)  # ceil division


async def _llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, str]] | None = None,
    keyword_extraction: bool = False,
    **kwargs: Any,
) -> str:
    """OpenAI-compatible LLM completion driven by .env bindings (works for Gemini/OpenRouter/vLLM).

    ``keyword_extraction`` is part of LightRAG's ``llm_model_func`` calling convention
    (LightRAG passes ``keyword_extraction=True`` during keyword extraction). It is
    intentionally absorbed here so it is never forwarded to the OpenAI-compatible client.
    """
    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key=LLM_BINDING_API_KEY,
        base_url=LLM_BINDING_HOST,
        **kwargs,
    )


def _build_embedding_func() -> EmbeddingFunc:
    """Construct the embedding function for the configured binding.

    The embedding model must remain fixed for the life of the graph; changing it after
    the first document is processed corrupts vector similarity. Keep EMBEDDING_* stable.
    """
    if EMBEDDING_BINDING == "openai":
        async def _embed(texts: list[str]):
            return await openai_embed(
                texts,
                model=EMBEDDING_MODEL,
                api_key=EMBEDDING_BINDING_API_KEY or LLM_BINDING_API_KEY,
                base_url=EMBEDDING_BINDING_HOST,
            )
    else:  # default: ollama
        async def _embed(texts: list[str]):
            return await ollama_embed(
                texts,
                embed_model=EMBEDDING_MODEL,
                host=EMBEDDING_BINDING_HOST,
            )

    return EmbeddingFunc(
        embedding_dim=EMBEDDING_DIM,
        max_token_size=MAX_EMBED_TOKENS,
        func=_embed,
    )


async def init_rag() -> LightRAG:
    """Create and initialize a LightRAG instance bound to the switchgear workspace."""
    Path(WORKING_DIR).mkdir(parents=True, exist_ok=True)

    rag = LightRAG(
        working_dir=WORKING_DIR,
        workspace=WORKSPACE,
        llm_model_func=_llm_model_func,
        llm_model_name=LLM_MODEL,
        embedding_func=_build_embedding_func(),
        chunk_token_size=CHUNK_SIZE,
        chunk_overlap_token_size=CHUNK_OVERLAP_SIZE,
        llm_model_max_async=LLM_MODEL_MAX_ASYNC,
        max_parallel_insert=MAX_PARALLEL_INSERT,
        embedding_func_max_async=EMBEDDING_FUNC_MAX_ASYNC,
        embedding_batch_num=EMBEDDING_BATCH_NUM,
        entity_extract_max_gleaning=MAX_GLEANING,
    )
    await rag.initialize_storages()
    await initialize_pipeline_status()
    return rag


def _iter_markdown_files(input_dir: str) -> list[Path]:
    """Pick one markdown file per MinerU document folder.

    Selection order per directory:
    1) content.md (preferred: includes image descriptions)
    2) content.raw.md (fallback only when content.md is absent)
    """
    base = Path(input_dir)
    if not base.exists():
        logger.warning("Switchgear input directory does not exist: %s", base)
        return []

    files: list[Path] = []
    for directory, _dirs, _file_names in os.walk(base):
        folder = Path(directory)
        preferred = folder / PRIMARY_MARKDOWN_FILE
        fallback = folder / FALLBACK_MARKDOWN_FILE

        if preferred.is_file():
            files.append(preferred)
        elif fallback.is_file():
            files.append(fallback)

    return sorted(files)


def _to_root_relative_doc_path(path: Path, input_root: Path) -> str:
    """Return path relative to input root when possible (portable across folder moves)."""
    try:
        return path.resolve().relative_to(input_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _to_root_relative_image_path(image_ref: str, doc_path: Path, input_root: Path) -> str:
    """Normalize image reference to a path relative to input_root when possible.

    This keeps stored references relocatable. If input_root moves, only MINERU_INPUT_DIR
    must be updated to resolve the same stored relative paths.
    """
    lowered = image_ref.lower()
    if lowered.startswith(("http://", "https://", "data:")):
        return image_ref

    image_path = Path(image_ref)
    candidate = image_path if image_path.is_absolute() else (doc_path.parent / image_path)

    try:
        return candidate.resolve().relative_to(input_root.resolve()).as_posix()
    except ValueError:
        return image_ref


def resolve_stored_image_path(stored_path: str, input_dir: str = MINERU_INPUT_DIR) -> str:
    """Resolve a stored mineru_hybrid-relative image path to an absolute filesystem path."""
    path = Path(stored_path)
    if path.is_absolute():
        return str(path)
    return str((Path(input_dir).resolve() / path).resolve())


def _preprocess_markdown_for_ingestion(content: str, doc_path: Path, input_root: Path) -> str:
    """Make markdown chunk-safe for image semantics.

    - Keep image descriptions glued to their image line (+ optional FIG caption) by
      removing blank lines between these elements.
    - Rewrite local image paths to mineru_hybrid-root relative paths for portability.
    """
    lines = content.splitlines()
    output: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("> **Image description:**"):
            block: list[str] = [line]
            i += 1

            # Continue the blockquote paragraph (if wrapped).
            while i < len(lines) and lines[i].strip().startswith(">"):
                block.append(lines[i])
                i += 1

            # Skip blank lines between description and image reference.
            while i < len(lines) and lines[i].strip() == "":
                i += 1

            image_line: str | None = None
            fig_line: str | None = None

            if i < len(lines):
                match = IMAGE_MARKDOWN_RE.search(lines[i].strip())
                if match:
                    image_ref = match.group(1).strip()
                    image_rel = _to_root_relative_image_path(image_ref, doc_path, input_root)
                    image_line = IMAGE_MARKDOWN_RE.sub(f"![]({image_rel})", lines[i].strip())
                    i += 1

                    # Skip blank lines between image and optional figure caption.
                    while i < len(lines) and lines[i].strip() == "":
                        i += 1

                    if i < len(lines) and lines[i].strip().upper().startswith("FIG"):
                        fig_line = lines[i].strip()
                        i += 1

            if image_line is not None:
                # Write as a single contiguous paragraph-like block.
                output.extend(block)
                output.append(image_line)
                if fig_line is not None:
                    output.append(fig_line)
                output.append("")
                continue

            # If no image line follows, keep original block behavior.
            output.extend(block)
            output.append("")
            continue

        output.append(line)
        i += 1

    return "\n".join(output)


async def build_or_update_graph(
    rag: LightRAG | None = None,
    input_dir: str = INPUT_DIR,
    file_paths: Iterable[str | Path] | None = None,
) -> dict[str, Any]:
    """Ingest switchgear markdown into the knowledge graph (incremental & idempotent).

    Pass ``file_paths`` to ingest a specific set of newly pulled manuals (the common
    LangGraph case), or leave it ``None`` to scan ``input_dir`` for all markdown files.
    Re-ingesting an unchanged document is a no-op because LightRAG deduplicates by
    content hash, so the graph only ever grows with genuinely new information.
    """
    owns_rag = rag is None
    if owns_rag:
        rag = await init_rag()
    input_root = Path(input_dir).resolve()

    try:
        if file_paths is not None:
            raw_paths = [Path(p) for p in file_paths]
        else:
            raw_paths = _iter_markdown_files(input_dir)

        # First pass: validate, preprocess, and estimate chunk counts so both progress
        # bars have known totals before ingestion begins.
        prepared: list[tuple[str, str, int]] = []  # (source_ref, content, est_chunks)
        for path in raw_paths:
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.is_file():
                logger.warning("Skipping unsupported or missing file: %s", path)
                continue
            raw_content = path.read_text(encoding="utf-8")
            content = _preprocess_markdown_for_ingestion(
                raw_content,
                doc_path=path,
                input_root=input_root,
            )
            source_ref = _to_root_relative_doc_path(path, input_root)
            prepared.append((source_ref, content, _estimate_chunk_count(content)))

        total_docs = len(prepared)
        total_chunks = sum(est for _ref, _content, est in prepared)
        logger.info(
            "PROGRESS: starting ingestion of %d document(s), ~%d estimated chunk(s) "
            "(chunk_size=%d tokens, overlap=%d).",
            total_docs,
            total_chunks,
            CHUNK_SIZE,
            CHUNK_OVERLAP_SIZE,
        )

        # Set up progress bars (no-op shims if tqdm is unavailable).
        if tqdm is not None:
            doc_bar = tqdm(total=total_docs, desc="Documents", unit="doc", position=0)
            chunk_bar = tqdm(
                total=total_chunks, desc="Chunks (est.)", unit="chunk", position=1
            )
        else:
            doc_bar = chunk_bar = None

        ingested: list[str] = []
        try:
            for index, (source_ref, content, est_chunks) in enumerate(prepared, start=1):
                logger.info(
                    "PROGRESS: [%d/%d] ingesting %s (~%d chunks)",
                    index,
                    total_docs,
                    source_ref,
                    est_chunks,
                )

                # Split by paragraph boundaries first so image descriptions stay attached
                # to image/caption blocks. Token splitting only applies if a paragraph
                # exceeds CHUNK_SIZE.
                await rag.ainsert(
                    content,
                    split_by_character=CHUNK_SPLIT_BY_CHARACTER,
                    split_by_character_only=False,
                    file_paths=source_ref,
                )
                ingested.append(source_ref)

                if doc_bar is not None:
                    doc_bar.update(1)
                    chunk_bar.update(est_chunks)
                logger.info(
                    "PROGRESS: [%d/%d] done %s", index, total_docs, source_ref
                )
        finally:
            if doc_bar is not None:
                doc_bar.close()
                chunk_bar.close()

        logger.info(
            "PROGRESS: completed - switchgear graph updated with %d/%d document(s), "
            "~%d chunk(s) processed.",
            len(ingested),
            total_docs,
            total_chunks,
        )
        return {
            "ingested_files": ingested,
            "count": len(ingested),
            "estimated_chunks": total_chunks,
        }
    finally:
        if owns_rag:
            await rag.finalize_storages()


def _parse_context(raw: Any) -> dict[str, Any]:
    """Normalize LightRAG's only_need_context payload into chunks + references."""
    if raw is None:
        return {"chunks": [], "references": []}

    text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)

    chunks: list[dict[str, Any]] = []
    references: list[str] = []

    # Extract every ```json ... ``` block (Document Chunks / Entities / Relationships).
    marker = "```json"
    cursor = 0
    while True:
        start = text.find(marker, cursor)
        if start == -1:
            break
        start += len(marker)
        end = text.find("```", start)
        if end == -1:
            break
        block = text[start:end].strip()
        cursor = end + 3
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            if isinstance(item, dict) and "content" in item:
                file_path = item.get("file_path", "unknown_source")
                chunks.append(
                    {
                        "content": item["content"],
                        "file_path": file_path,
                        "id": item.get("id"),
                    }
                )
                if file_path and file_path != "unknown_source":
                    references.append(file_path)

    # Preserve order while deduplicating references.
    references = list(dict.fromkeys(references))
    return {"chunks": chunks, "references": references, "raw_context": text}


async def retrieve_context(
    query: str,
    rag: LightRAG | None = None,
    mode: str = "mix",
    top_k: int | None = None,
    chunk_top_k: int | None = None,
    enable_rerank: bool | None = None,
) -> dict[str, Any]:
    """Return relevant chunks + references for ``query`` WITHOUT generating an answer.

    This is the hand-off point to LangGraph deep research. ``only_need_context=True``
    makes LightRAG return retrieved KG context and document chunks only; the LLM is not
    asked to synthesize a response.
    """
    owns_rag = rag is None
    if owns_rag:
        rag = await init_rag()

    try:
        param_kwargs: dict[str, Any] = {"mode": mode, "only_need_context": True}
        if top_k is not None:
            param_kwargs["top_k"] = top_k
        if chunk_top_k is not None:
            param_kwargs["chunk_top_k"] = chunk_top_k
        if enable_rerank is not None:
            param_kwargs["enable_rerank"] = enable_rerank

        raw = await rag.aquery(query, param=QueryParam(**param_kwargs))
        result = _parse_context(raw)
        result["query"] = query
        result["mode"] = mode
        return result
    finally:
        if owns_rag:
            await rag.finalize_storages()


async def _demo() -> None:
    """Build the graph from INPUT_DIR then run a sample retrieval (manual smoke test)."""
    rag = await init_rag()
    try:
        await build_or_update_graph(rag=rag)
        context = await retrieve_context(
            "What is the interrupting capacity of the DB-50 circuit breaker?",
            rag=rag,
        )
        print(json.dumps(context, ensure_ascii=False, indent=2))
    finally:
        await rag.finalize_storages()


async def build_knowledge_graph(input_dir: str = MINERU_INPUT_DIR) -> dict[str, Any]:
    """Standalone entrypoint to build/update KG from MinerU markdown tree."""
    rag = await init_rag()
    try:
        return await build_or_update_graph(rag=rag, input_dir=input_dir)
    finally:
        await rag.finalize_storages()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Switchgear knowledge graph utilities")
    subparsers = parser.add_subparsers(dest="command")

    build = subparsers.add_parser(
        "build_knowledge_graph",
        help="Ingest MinerU markdown into LightRAG knowledge graph",
    )
    build.add_argument(
        "--input-dir",
        default=MINERU_INPUT_DIR,
        help="Root directory of MinerU markdown folders",
    )

    resolve = subparsers.add_parser(
        "resolve_image_path",
        help="Resolve stored mineru-relative image path to absolute path",
    )
    resolve.add_argument("stored_path", help="Stored image path from retrieved context")
    resolve.add_argument(
        "--input-dir",
        default=MINERU_INPUT_DIR,
        help="Root directory of MinerU markdown folders",
    )

    subparsers.add_parser("demo", help="Run smoke-test demo")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.command in (None, "build_knowledge_graph"):
        input_dir = getattr(args, "input_dir", MINERU_INPUT_DIR)
        result = asyncio.run(build_knowledge_graph(input_dir=input_dir))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "resolve_image_path":
        print(resolve_stored_image_path(args.stored_path, input_dir=args.input_dir))
        return

    if args.command == "demo":
        asyncio.run(_demo())
        return

    parser.print_help()


if __name__ == "__main__":
    main()
