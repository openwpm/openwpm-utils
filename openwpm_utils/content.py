"""Read what OpenWPM's save_content stored in LevelDB. Needs plyvel."""

from collections.abc import Iterable
from pathlib import Path

import plyvel


def read_content(path: str | Path, hashes: Iterable[str]) -> dict[str, bytes]:
    """Content by ``content_hash`` of http_responses; hashes it lacks are left out.

    LevelDB allows one process at a time and writes to its directory even to read.
    """
    db = plyvel.DB(str(path), create_if_missing=False)
    try:
        found = ((h, db.get(h.encode("ascii"))) for h in hashes)
        return {h: content for h, content in found if content is not None}
    finally:
        db.close()
