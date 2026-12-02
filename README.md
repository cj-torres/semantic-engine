# Semantic Engine

Semantic Engine indexes local documents and searches them by meaning. Applications can also store notes in a named collection and search them by meaning, with optional tag filters. It splits documents into passages, asks InferenceD for embeddings, and returns matching passages with their source locations. The Python library also provides a command-line interface. Each command prints JSON and exits. The older `loa-semantic` command uses the same registration.

## Where it fits

| Project | What it does |
| --- | --- |
| InferenceD | Runs the registered embedding model and identifies the vector space it produced. Semantic Engine uses its Python client and Unix socket. [InferenceD](https://github.com/cj-torres/inferenced) |
| LOA | Exposes engine operations as MCP tools and applies its workspace access policy. [LOA](https://github.com/cj-torres/LOA) |
| Ridulian | Adds directory-scoped search to Nemo, the Cinnamon file manager. Its desktop client sends requests to the directory index service built here. [Ridulian](https://github.com/cj-torres/ridulian) |

## Install the CLI

Use Linux and Python 3.12 or newer. From this checkout, install the engine and the InferenceD SDK in a virtual environment. The SDK URL selects the revision used to build the release.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'inference-client @ git+https://github.com/cj-torres/inferenced.git@674575226104185f53ca8f9e31e6e844fc70f8e8#subdirectory=packages/inference-client' .
semantic-engine --help
```

To use the released wheel, replace the final `.` in the install command with the downloaded wheel's path. Start the local daemon with the InferenceD installation guide, then register an embedding model. [InferenceD installation and model recipes](https://github.com/cj-torres/inferenced#readme)

## Register a model

BGE-small works with the public InferenceD 0.4.2rc6 catalog. Run these commands from the matching **InferenceD checkout**, using the virtual environment where you installed the daemon. The catalog client fetches the pinned model and registers it as `bge-small-en-v1.5`. [Tested InferenceD source](https://github.com/cj-torres/inferenced/tree/674575226104185f53ca8f9e31e6e844fc70f8e8)

```sh
python -m pip install ./packages/inference-client ./packages/hf-infget
python -m pip wheel --no-deps -w wheelhouse ./packages/inferenced-recipe-text-embedding
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
hf-infget --cache-dir "$HF_HUB_CACHE" install bge-small --wheelhouse "$PWD/wheelhouse"
```

Semantic Engine uses the model name and verifies the tokenizer in that Hub cache against the registered digest. The public MiniLM recipe also works with an existing compatible registration. InferenceD 0.4.2rc6 rejects a fresh MiniLM catalog registration with `NEEDS_ADAPTER`. We verified fresh MiniLM registration and retrieval on 0.4.2rc3. [Earlier MiniLM-compatible revision](https://github.com/cj-torres/inferenced/tree/7512041f8793cb1556c515306a1e0f30369e8aee)

## Search your first file

Return to the Semantic Engine environment. This example uses BGE-small and creates an isolated SQLite index in a temporary directory.

```sh
demo=$(mktemp -d)
mkdir "$demo/notes"
printf '%s\n' 'The pressure gauge is calibrated every six months.' > "$demo/notes/lab.md"
semantic-engine --config "$demo/semantic.ini" register-db "$demo/index.sqlite3" \
  --model bge-small-en-v1.5
semantic-engine --config "$demo/semantic.ini" ingest --folder "$demo/notes" -- "$demo/notes/lab.md"
semantic-engine --config "$demo/semantic.ini" search --folder "$demo/notes" --limit 3 -- 'How often do we check the gauge?'
```

The result contains a passage from `lab.md`, its path and its locator. A document search checks the source before returning indexed text. For a tokenizer outside the Hub cache, pass `--tokenizer /absolute/path/to/tokenizer.json`. Add `--socket /absolute/path/to/inference.sock` to the registration command if you use a custom InferenceD socket.

## Desktop storage

For personal notes, `semantic-engine setup-personal --model bge-small-en-v1.5` sets up private Qdrant storage under `$XDG_DATA_HOME/semantic-engine/qdrant`, normally `~/.local/share/semantic-engine/qdrant`. It creates the credentials for that account. The standalone CLI needs a local Qdrant 1.16+ binary and OpenSSL for this command. Existing SQLite collections can be migrated and verified before switching. [Personal storage and migration](OPERATIONS.md#desktop-storage)

For shared directory search, install the `ridulian-index` Debian package on a systemd-based amd64 desktop. It runs its own Qdrant and stores indexes under `/var/lib/ridulian` by default. Each query runs source checks with the requesting user’s file permissions. The administrator selects the model and tokenizer in the service configuration. Each desktop account supplies its own InferenceD registration. [Set up BGE-small for Nemo](OPERATIONS.md#use-bge-small-in-files) [Service packages](https://github.com/cj-torres/semantic-engine/releases) · [Ridulian](https://github.com/cj-torres/ridulian)

## Development

```sh
python -m pip install pytest
python -m pytest -q
```

For the Qdrant integration tests, set `SEMANTIC_ENGINE_TEST_QDRANT` to the absolute path of an executable Qdrant 1.16.3. Poppler, Tesseract, catdoc and util-linux enable the document extraction tests. [Build the directory service package](OPERATIONS.md#build-the-ridulian-service-package-from-source)
