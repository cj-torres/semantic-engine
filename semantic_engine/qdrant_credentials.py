"""Read a bounded Qdrant API-key file for HTTP requests or revision checks."""

import os
import stat


def read_key_file(path) -> bytes:
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("Qdrant API-key file must be a regular file.")
            raw = stream.read(4099)
        key = raw.decode("ascii").rstrip("\r\n")
    except FileNotFoundError:
        raise FileNotFoundError("Qdrant API-key file was not found.") from None
    except (OSError, UnicodeError):
        raise ValueError("Qdrant API-key file could not be read.") from None
    if len(raw) > 4098 or not key or len(key) > 4096 or not key.isprintable():
        raise ValueError("Qdrant API-key file contains an invalid key.")
    return raw
