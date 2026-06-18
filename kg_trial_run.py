import asyncio
import json
from pathlib import Path

from switchgear_rag import MINERU_INPUT_DIR, build_or_update_graph, init_rag

base = Path(MINERU_INPUT_DIR)
paths = sorted(base.rglob('content.md'))[:3]
print('TRIAL_FILES:')
for p in paths:
    print('-', p)

async def main() -> None:
    rag = await init_rag()
    try:
        result = await build_or_update_graph(
            rag=rag,
            input_dir=str(base),
            file_paths=paths,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        await rag.finalize_storages()

asyncio.run(main())
