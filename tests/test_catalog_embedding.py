"""Selected public models.describe and inference receipt fields from the pinned Hub revisions."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from semantic_engine.semantic_embedding import EmbeddingClient, EmbeddingError

EXAMPLES = json.loads(Path(__file__).with_name("catalog-embedding-examples.json").read_text())


@pytest.mark.parametrize("recipe", EXAMPLES)
def test_public_catalog_descriptions_and_receipts(recipe):
    example = EXAMPLES[recipe]
    desc, receipt = example["description"], example["receipt"]
    client = object.__new__(EmbeddingClient)
    assets = client._configure_profile(recipe, desc)
    tokenizer = next(v for v in desc["contract"]["processor_assets"] if v["path"] == "tokenizer.json")
    assert assets == {"tokenizer.json": tokenizer["sha256"]}
    assert client.profile == {**{k: desc[k] for k in ("model_id", "vector_space_id")}, "dimension": 384, "distance": "cosine"}
    tokenization = next(t for t in receipt["transformations"] if t["type"] == "tokenization")
    count, = tokenization["tokens"]
    assert client._purposes["query"]["prefix"] == desc["contract"]["settings"]["query_prefix"]
    client._api = Mock()
    client._fault = OSError
    client._validate_result = Mock()
    client._api.call.return_value = {"job_id": "test"}
    client._api.wait.return_value = {"dimension": 384, "vectors": [[0.0] * 384], "receipt": receipt}
    assert len(client._embed_batch([{"parts": [{"type": "text", "text": "example"}]}], [count], "query")) == 1
    with pytest.raises(EmbeddingError):
        client._embed_batch([{}], [count], "document")
    with pytest.raises(EmbeddingError):
        client._embed_batch([{}], [count + 1], "query")


def test_catalog_batch_rejects_truncation_and_requires_each_count():
    from semantic_engine.semantic_embedding import _catalog_token_counts
    record = {"type": "tokenization", "purpose": "document", "max_tokens": 256}
    groups = [{**record, "tokens": [6, 3, 8, 2], "truncated": [False] * 4},
              {**record, "tokens": [5], "truncated": [False]}]
    assert _catalog_token_counts({"transformations": groups}, "document", 256) == [6, 3, 8, 2, 5]
    groups[-1]["truncated"] = [True]
    with pytest.raises(EmbeddingError):
        _catalog_token_counts({"transformations": groups}, "document", 256)
    groups[-1]["truncated"] = []
    with pytest.raises(EmbeddingError):
        _catalog_token_counts({"transformations": groups}, "document", 256)


def test_unknown_or_incomplete_catalog_recipe_fails_closed():
    desc = EXAMPLES["minilm-mean.v1"]["description"]
    client = object.__new__(EmbeddingClient)
    with pytest.raises(EmbeddingError):
        client._configure_profile("unreviewed", {**desc, "recipe": "another-text-model.v1"})
    without_tokenizer = {**desc["contract"], "processor_assets": []}
    with pytest.raises(EmbeddingError):
        client._configure_profile("incomplete", {**desc, "contract": without_tokenizer})
