"""SHA-256 hashing utilities for cache key generation.

Problem: the persistence layer needs a stable, collision-resistant key
to identify datasets and LLM prompt inputs.
Approach: SHA-256 over raw bytes — hash_bytes for in-memory blobs,
hash_file streams the file in 64 KB chunks to avoid loading large files
into memory.
"""

import hashlib
from collections import deque
from pathlib import Path

_FILE_CHUNK_SIZE = 65_536


def hash_bytes(data: bytes) -> str:
    """Returns the SHA-256 hex digest of a byte sequence.

    Args:
        data (bytes): arbitrary byte sequence to hash.

    Returns:
        digest (str): 64-character lowercase hex string.
    """
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    """Returns the SHA-256 hex digest of a file's contents, reading in 64 KB chunks.

    Args:
        path (Path): path to the file to hash.

    Returns:
        digest (str): 64-character lowercase hex string.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        deque(map(digest.update, iter(lambda: f.read(_FILE_CHUNK_SIZE), b"")), maxlen=0)
    return digest.hexdigest()
