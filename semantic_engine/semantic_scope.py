"""Live source checks for user-selected folders in the standalone index."""

import hashlib
import os
from pathlib import Path
import stat

from .semantic_extract import MAX_FILE_BYTES


class FolderScope:
    def __init__(self, folder: Path, expected_identity: str | None = None):
        self.selected = folder.expanduser().absolute()
        self.root = self.selected.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError(f"Expected a search or indexing folder: {self.root}")
        self.identity = self.root.stat()
        if expected_identity is not None and expected_identity != f"{self.identity.st_dev}:{self.identity.st_ino}":
            raise ValueError("The selected folder changed since discovery. Select it again.")

    def source(self, path: Path) -> Path:
        given = path.expanduser().absolute()
        # Let the user select the folder through its own symlink. Descendant
        # symlinks, including one substituted after discovery, cannot select a file.
        if given.is_relative_to(self.selected):
            given = self.root / given.relative_to(self.selected)
        self.authorize(given)
        return given

    def authorize(self, path: Path, fd=None):
        if (not os.path.samestat(self.identity, self.root.stat())
                or not path.is_relative_to(self.root) or path.resolve(strict=True) != path):
            raise ValueError("The source is outside the selected folder or its path changed.")
        if fd is not None and os.readlink(f"/proc/self/fd/{fd}") != str(path):
            raise ValueError("The opened file moved outside its indexed path.")

    def current(self, name: str, digest: str) -> bool:
        path = Path(name)
        try:
            self.authorize(path)
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                self.authorize(path, fd)
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_FILE_BYTES:
                    return False
                same_bytes = hashlib.file_digest(stream, "sha256").hexdigest() == digest
                after = path.stat()
                self.authorize(path, fd)
                return same_bytes and os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns
        except (OSError, ValueError, RuntimeError):
            return False
