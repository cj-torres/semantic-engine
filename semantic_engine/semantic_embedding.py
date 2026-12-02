"""Use inferenced's public socket for local semantic passage embeddings."""

from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


DEFAULT_MODEL = "harrier-0.6b"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_IDENTITY = re.compile(r"sha256:[0-9a-f]{64}")
_MAX_ASSET_BYTES = 32 * 1024 * 1024
_MAX_BATCH_BYTES = 240 * 1024
_MAX_BATCH_TOKENS = 8192
_JOB_TIMEOUT_SECONDS = 120


class EmbeddingError(RuntimeError):
    """The daemon or configured profile cannot provide verified embeddings."""


def _cached_tokenizer(source):
    repository = source.get("repository", "")
    revision = source.get("revision", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        return None
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        return None
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    hf_home = Path(os.environ.get("HF_HOME") or cache / "huggingface")
    hub = Path(
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or hf_home / "hub"
    )
    return hub / ("models--" + repository.replace("/", "--")) / "snapshots" / revision / "tokenizer.json"


def _local_tokenizer(model, source):
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model):
        local = Path(__file__).resolve().parents[1] / ".runtime" / "models" / model / "tokenizer.json"
        if local.is_file():
            return local
    return _cached_tokenizer(source)


def _verified_asset(path, expected):
    if not isinstance(expected, str) or not _DIGEST.fullmatch(expected):
        raise EmbeddingError("The registered model has no valid tokenizer asset digest.")
    try:
        if not path.is_file():
            raise OSError("expected a readable regular file")
        with path.open("rb") as stream:
            raw = stream.read(_MAX_ASSET_BYTES + 1)
    except OSError as error:
        raise EmbeddingError(f"Could not read tokenizer asset {path}: {error}") from error
    if len(raw) > _MAX_ASSET_BYTES or hashlib.sha256(raw).hexdigest() != expected:
        raise EmbeddingError(f"Tokenizer asset {path} does not match the registered model profile.")
    return raw


def _catalog_text_profile(contract, recipe):
    """Map the public MiniLM and BGE-small recipe contracts to index settings."""
    if recipe not in ("minilm-mean.v1", "bge-cls.v1") or contract.get("recipe") != recipe:
        raise EmbeddingError("Unsupported InferenceD catalog text embedding recipe.")
    settings = contract["settings"]
    # These two recipes use the serialized tokenizer as-is and normalize vectors
    # before returning them. Other catalog workers can change the tokenizer.
    assets = [entry for entry in contract["processor_assets"] if entry["path"] == "tokenizer.json"]
    if len(assets) != 1:
        raise EmbeddingError("Expected exactly one tokenizer.json in the catalog embedding profile.")
    return {
        "dimension": settings.get("dimension"),
        "max_input_tokens": settings.get("max_input_tokens"),
        "distance": "cosine",
        "normalization": settings.get("normalization"),
        "purposes": {
            "query": {"prefix": settings.get("query_prefix"), "suffix": ""},
            "document": {"prefix": settings.get("document_prefix", ""), "suffix": ""},
        },
        "tokenizer": {"files": {"tokenizer.json": assets[0]["sha256"]}},
    }


def _catalog_token_counts(receipt, purpose, max_tokens):
    """Read the per-batch, unpadded token counts recorded by the public worker."""
    counts = []
    transforms = receipt.get("transformations")
    if not isinstance(transforms, list):
        raise EmbeddingError("Inference receipt is missing its tokenization transformations.")
    for transform in transforms:
        if not isinstance(transform, dict):
            raise EmbeddingError("Invalid transformation in inference receipt.")
        if transform.get("type") != "tokenization":
            continue
        tokens = transform.get("tokens")
        truncated = transform.get("truncated")
        if (
            transform.get("purpose") != purpose or transform.get("max_tokens") != max_tokens
            or not isinstance(tokens, list) or not tokens
            or not all(type(count) is int and 1 <= count <= max_tokens for count in tokens)
            or not isinstance(truncated, list) or len(truncated) != len(tokens)
            or any(value is not False for value in truncated)
        ):
            raise EmbeddingError("Inference receipt contains invalid token counts, purpose or truncation.")
        counts.extend(tokens)
    return counts


class EmbeddingClient:
    """Pin a registered text embedding profile and verify each inference receipt."""

    def __init__(self, model=DEFAULT_MODEL, socket=None, tokenizer_path=None):
        try:
            from inference_client import API, Fault
            from inference_client.results import validate
            from tokenizers import AddedToken, Tokenizer
        except ImportError as error:
            raise EmbeddingError("Use a Python environment with inference_client and tokenizers installed.") from error

        self._fault = Fault
        self._validate_result = validate
        try:
            self._api = API(socket)
        except (Fault, OSError) as error:
            raise EmbeddingError(f"Could not connect to inferenced: {error}") from error
        try:
            description = self._api.call("models.describe", {"model": model})
            files = self._configure_profile(model, description)
            path = Path(tokenizer_path).expanduser() if tokenizer_path else _local_tokenizer(
                model, description.get("source", {})
            )
            if path is None or (not tokenizer_path and not path.is_file()):
                raise EmbeddingError(f"Set the local tokenizer.json path for '{model}' in the semantic configuration.")
            raw = _verified_asset(path, files.get("tokenizer.json"))
            self._tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
            if "special_tokens_map.json" in files:
                special = json.loads(
                    _verified_asset(path.with_name("special_tokens_map.json"), files["special_tokens_map.json"])
                )
                self._tokenizer.add_special_tokens([
                    value if isinstance(value, str) else AddedToken(**value)
                    for value in special.values()
                ])
            self._tokenizer.no_truncation()
            self._tokenizer.no_padding()
        except Fault as error:
            self.close()
            raise EmbeddingError(f"Could not describe '{model}' in inferenced ({error.code}): {error}") from error
        except EmbeddingError:
            self.close()
            raise
        except Exception as error:
            self.close()
            raise EmbeddingError(f"Could not load the embedding profile for '{model}': {error}") from error

    def _configure_profile(self, model, description):
        contract = description.get("contract", {})
        io = description.get("io", {})
        model_id = description.get("model_id")
        vector_space_id = description.get("vector_space_id")
        self._catalog_profile = contract.get("version") == 2
        if self._catalog_profile:
            contract = _catalog_text_profile(contract, description.get("recipe"))
        dimension = contract.get("dimension")
        max_tokens = contract.get("max_input_tokens")
        purposes = contract.get("purposes", {})
        max_items = io.get("input_schema", {}).get("properties", {}).get("items", {}).get("maxItems")
        if (
            description.get("task") != "embedding"
            or description.get("registration_state") != "REGISTERED"
            or io.get("inference_method") != "infer.submit"
            or "text" not in io.get("input_modalities", [])
            or not all(isinstance(identity, str) and _IDENTITY.fullmatch(identity)
                       for identity in (model_id, vector_space_id))
            or type(dimension) is not int or not 1 <= dimension <= 4096
            or type(max_tokens) is not int or not 1 <= max_tokens <= _MAX_BATCH_TOKENS
            or type(max_items) is not int or max_items < 1
            or contract.get("distance") != "cosine"
            or contract.get("normalization") != "l2"
            or not all(isinstance(purposes.get(purpose, {}).get(key), str)
                       for purpose in ("document", "query") for key in ("prefix", "suffix"))
        ):
            raise EmbeddingError(f"'{model}' does not expose a compatible registered text embedding profile.")

        files = contract.get("tokenizer", {}).get("files", {})
        self.max_tokens = max_tokens
        self._max_items = min(max_items, 8)
        self._purposes = purposes
        self.profile = {
            "model_id": model_id,
            "vector_space_id": vector_space_id,
            "dimension": dimension,
            "distance": contract["distance"],
        }
        return files

    def close(self):
        self._api.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def count_tokens(self, text, purpose="document"):
        if purpose not in ("document", "query"):
            raise ValueError("Embedding purpose must be 'document' or 'query'.")
        spec = self._purposes[purpose]
        prepared = spec["prefix"] + text + spec["suffix"]
        return len(self._tokenizer.encode(prepared, add_special_tokens=True).ids)

    def embed(self, texts, purpose="document"):
        vectors = []
        batch, counts = [], []
        token_count = byte_count = 0
        for text in texts:
            if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 65536:
                raise ValueError("Each embedding input must contain nonblank text of at most 65536 UTF-8 bytes.")
            tokens = self.count_tokens(text, purpose)
            if tokens > self.max_tokens:
                raise ValueError(
                    f"{purpose.capitalize()} input has {tokens} tokens, exceeding the model limit of {self.max_tokens}."
                )
            item = {"parts": [{"type": "text", "text": text}]}
            item_bytes = len(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) + 1
            if item_bytes > _MAX_BATCH_BYTES:
                raise ValueError("Text exceeds the encoded inference request limit.")
            if batch and (
                len(batch) >= self._max_items
                or token_count + tokens > _MAX_BATCH_TOKENS
                or byte_count + item_bytes > _MAX_BATCH_BYTES
            ):
                vectors.extend(self._embed_batch(batch, counts, purpose))
                batch, counts = [], []
                token_count = byte_count = 0
            batch.append(item)
            counts.append(tokens)
            token_count += tokens
            byte_count += item_bytes
        if batch:
            vectors.extend(self._embed_batch(batch, counts, purpose))
        return vectors

    def _embed_batch(self, items, counts, purpose):
        request = {
            "model": self.profile["model_id"],
            "schema_version": 1,
            "task": "embedding",
            "input": {"items": items},
            "options": {"purpose": purpose},
            "timeout_ms": _JOB_TIMEOUT_SECONDS * 1000,
        }
        job_id = None
        try:
            job = self._api.call("infer.submit", {"request": request, "idempotency_key": uuid.uuid4().hex})
            job_id = job["job_id"]
            result = self._api.wait(job_id, timeout=_JOB_TIMEOUT_SECONDS + 5)
            try:
                self._validate_result(result, model_id=self.profile["model_id"], task="embedding")
                receipt = result["receipt"]
                if self._catalog_profile:
                    tokens_match = _catalog_token_counts(receipt, purpose, self.max_tokens) == counts
                else:
                    tokens_match = (
                        receipt.get("purpose") == purpose and receipt.get("token_counts") == counts
                        and receipt.get("truncated_tokens") == [0] * len(items)
                    )
                if (
                    receipt["vector_space_id"] != self.profile["vector_space_id"]
                    or result["dimension"] != self.profile["dimension"]
                    or len(result["vectors"]) != len(items) or not tokens_match
                ):
                    raise EmbeddingError("Inference receipt does not match the requested model profile or token counts.")
            finally:
                with suppress(self._fault, OSError):
                    self._api.call("job.release", {"job_id": job_id})
        except self._fault as error:
            job_note = f" for job {job_id}" if job_id else ""
            raise EmbeddingError(f"inferenced embedding failed{job_note} ({error.code}): {error}") from error
        return result["vectors"]
