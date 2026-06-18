"""CLI runner to ingest MinerU markdown and build/update the switchgear knowledge graph.

This is a thin wrapper around switchgear_rag.build_knowledge_graph so it can be run
directly in a separate tmux terminal.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from switchgear_rag import MINERU_INPUT_DIR, build_knowledge_graph


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build/update switchgear knowledge graph from MinerU markdown"
    )
    parser.add_argument(
        "--input-dir",
        default=MINERU_INPUT_DIR,
        help="Root MinerU directory containing extracted markdown folders",
    )
    args = parser.parse_args()

    result = asyncio.run(build_knowledge_graph(input_dir=args.input_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

