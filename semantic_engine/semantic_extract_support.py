"""Shared document extraction types, text decoding, and bounded helper execution."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import signal
import subprocess


MAX_TEXT_BYTES = 8 * 1024 * 1024
HELPER_TIMEOUT = 20


@dataclass(frozen=True)
class ExtractedSection:
    text: str
    locator: str


class ExtractionError(ValueError):
    """The source could not be extracted completely within supported limits."""


def decode_text(data: bytes) -> str:
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    value = data.decode(encoding)
    if "\x00" in value:
        raise ExtractionError("Unexpected binary data in text source")
    return value


def find_helper(name):
    system_path = Path("/usr/bin", name)
    if name != "tesseract" and system_path.is_file() and os.access(system_path, os.X_OK):
        return str(system_path)
    if executable := shutil.which(name):
        return executable
    if name == "tesseract":
        local = Path(__file__).resolve().parents[1] / ".runtime" / "ocr" / "bin" / "tesseract"
        if local.is_file() and os.access(local, os.X_OK):
            return str(local)
    raise ExtractionError(f"Document extractor requires the {name} executable")


def run_helper(name, args, source, *, data=None, limit=MAX_TEXT_BYTES, timeout=HELPER_TIMEOUT):
    program = find_helper(name)
    prlimit = find_helper("prlimit")
    command = [
        prlimit, "--as=1073741824", "--cpu=20", f"--fsize={limit}", "--core=0", "--",
        program, *args,
    ]
    env = {"PATH": os.defpath, "LC_ALL": "C.UTF-8", "OMP_THREAD_LIMIT": "1"}
    try:
        with os.fdopen(os.memfd_create("semantic-output"), "w+b") as stdout, \
                os.fdopen(os.memfd_create("semantic-errors"), "w+b") as stderr:
            with subprocess.Popen(
                command, stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                stdout=stdout, stderr=stderr, env=env, start_new_session=True,
                pass_fds=(source.fileno(),),
            ) as process:
                try:
                    process.communicate(data, timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.communicate()
                    raise ExtractionError(f"{name} exceeded the extraction time limit") from exc
                stdout.seek(0)
                result = stdout.read(limit)
                if len(result) == limit:
                    raise ExtractionError(f"{name} exceeded the extraction output limit")
                if process.returncode:
                    stderr.seek(0)
                    detail = " ".join(stderr.read(500).decode("utf-8", "replace").split())
                    raise ExtractionError(f"{name} extraction failed ({process.returncode}): {detail}")
                return result
    except OSError as exc:
        raise ExtractionError(f"Unable to run {name}: {exc.strerror}") from exc
