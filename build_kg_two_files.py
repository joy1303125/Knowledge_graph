"""CLI runner to ingest two MinerU ``content.md`` files into the switchgear knowledge graph.

This is a focused wrapper around ``switchgear_rag.build_or_update_graph`` that ingests
exactly two ``content.md`` files from the MinerU tree into the existing LightRAG
knowledge graph. LightRAG merges/deduplicates entities and relationships into the
*existing* graph, so this is incremental and idempotent: re-ingesting an unchanged file
is a no-op.

Only ``content.md`` files are used (the preferred MinerU markdown that includes image
descriptions). ``content.raw.md`` and other markdown variants are ignored.

You can either let the script auto-discover the first two ``content.md`` files under the
MinerU root, or pass two explicit paths. Each explicit path may be:
  - an absolute or relative path to a ``content.md`` file, or
  - a document folder (the script will append ``content.md``).
Relative paths are resolved against the MinerU root (``MINERU_INPUT_DIR``, overridable
via ``--input-dir``).

Usage examples
--------------
Auto-pick the first two ``content.md`` files::

    python build_kg_two_files.py

Explicit document folders (``content.md`` appended automatically)::

    python build_kg_two_files.py \
        "Westinghouse/DB/1966_W1001317" \
        "Unknown/Unknown/DS200-OM-24114501"

Explicit ``content.md`` paths::

    python build_kg_two_files.py \
        "Westinghouse/DB/1966_W1001317/content.md" \
        "Unknown/Unknown/2223583/content.md"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from switchgear_rag import (
    MINERU_INPUT_DIR,
    PRIMARY_MARKDOWN_FILE,
    build_or_update_graph,
    init_rag,
)

NUM_FILES = 2


def _discover_content_md(input_root: Path, limit: int = NUM_FILES) -> list[Path]:
    """Return the first ``limit`` ``content.md`` files found under ``input_root`` (sorted)."""
    found: list[Path] = []
    for directory, _dirs, file_names in os.walk(input_root):
        if PRIMARY_MARKDOWN_FILE in file_names:
            found.append(Path(directory) / PRIMARY_MARKDOWN_FILE)
    found.sort()
    return found[:limit]


def _resolve_to_content_md(raw: str, input_root: Path) -> Path:
    """Resolve a user-supplied path to a ``content.md`` file.

    - Absolute paths are used as-is; relative paths resolve against the MinerU root.
    - If the path points to a directory, ``content.md`` is appended.
    """
    path = Path(raw)
    if not path.is_absolute():
        path = input_root / path
    if path.is_dir():
        path = path / PRIMARY_MARKDOWN_FILE
    return path


def _validate_content_md(path: Path) -> str | None:
    """Return an error message if ``path`` is not an ingestible ``content.md`` file."""
    if path.name != PRIMARY_MARKDOWN_FILE:
        return (
            f"Only '{PRIMARY_MARKDOWN_FILE}' files are accepted; got '{path.name}' "
            f"for {path}"
        )
    if not path.exists():
        return f"File does not exist: {path}"
    if not path.is_file():
        return f"Path is not a file: {path}"
    return None


async def _ingest(file_paths: list[Path], input_dir: str) -> dict[str, Any]:
    """Initialize LightRAG and ingest the given files into the knowledge graph."""
    rag = await init_rag()
    try:
        return await build_or_update_graph(
            rag=rag,
            input_dir=input_dir,
            file_paths=file_paths,
        )
    finally:
        await rag.finalize_storages()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest two MinerU content.md files into the switchgear knowledge graph"
        )
    )
    parser.add_argument(
        "files",
        nargs="*",
        metavar="PATH",
        help=(
            "Optional: exactly two content.md files or document folders. "
            "If omitted, the first two content.md files under the MinerU root are used."
        ),
    )
    parser.add_argument(
        "--input-dir",
        default=MINERU_INPUT_DIR,
        help=(
            "MinerU root directory used to discover/resolve content.md files "
            "(default: %(default)s)"
        ),
    )
    args = parser.parse_args()

    input_root = Path(args.input_dir).resolve()

    if len(args.files) == 0:
        resolved = _discover_content_md(input_root)
        if len(resolved) < NUM_FILES:
            print(
                f"error: found only {len(resolved)} content.md file(s) under "
                f"{input_root}; need {NUM_FILES}",
                file=sys.stderr,
            )
            sys.exit(1)
    elif len(args.files) == NUM_FILES:
        resolved = []
        errors: list[str] = []
        for raw in args.files:
            path = _resolve_to_content_md(raw, input_root)
            error = _validate_content_md(path)
            if error:
                errors.append(error)
            else:
                resolved.append(path)
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            sys.exit(1)
    else:
        print(
            f"error: expected exactly {NUM_FILES} paths (or none for auto-discovery), "
            f"got {len(args.files)}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Ingesting content.md files:")
    for path in resolved:
        print(f"  - {path}")

    result = asyncio.run(_ingest(resolved, input_dir=str(input_root)))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
