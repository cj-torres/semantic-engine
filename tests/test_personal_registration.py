"""Check first install, upgrade and verified migration at the public CLI."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from semantic_engine.personal_qdrant import stop_personal_qdrant
from semantic_engine.semantic_config import ProtectedSources, load_config
from test_collection_migration import database

CLI = Path(__file__).resolve().parents[1] / 'semantic-engine'


def invoke(config, *args, success=True):
    result = subprocess.run([CLI, '--config', config, *args], capture_output=True, text=True, timeout=45)
    if success:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode != 0
    return result.stderr


def test_existing_registration_survives_ordinary_install(tmp_path, database):
    config = tmp_path / 'semantic.ini'
    invoke(config, 'register-db', database)
    before = config.read_bytes()
    assert invoke(config, 'setup-personal')['setup'] == 'existing'
    assert '--migrate-collections' in invoke(config, 'setup-personal', '--data-dir', tmp_path/'new', success=False)
    assert 'register-db' in invoke(config, 'setup-personal', '--model', 'another-model', success=False)
    assert config.read_bytes() == before and not (tmp_path/'new').exists()


@pytest.mark.skipif(not os.environ.get('SEMANTIC_ENGINE_TEST_QDRANT'), reason='requires a disposable Qdrant executable')
def test_migrate_to_personal_without_system_credentials(tmp_path, database):
    config, data = tmp_path/'semantic.ini', tmp_path/'private'
    invoke(config, 'register-db', database)
    before = database.read_bytes()
    try:
        receipt = invoke(config, 'setup-personal', '--migrate-collections', '--data-dir', data,
                         '--qdrant-binary', os.environ['SEMANTIC_ENGINE_TEST_QDRANT'])
        assert receipt['verified'] == {'collections': 2, 'items': 1}
        assert receipt['document_backend'] == 'sqlite' and receipt['collection_backend'] == 'qdrant'
        assert receipt['data_directory'] == str(data) and database.read_bytes() == before
        assert invoke(config, 'setup-personal', '--migrate-collections')['setup'] == 'ready'
        assert invoke(config, 'list-items', 'sapho')[0]['text'] == 'A reviewed note.'
        assert 'separate registration' in invoke(config, 'setup-personal', '--data-dir', tmp_path/'wrong', success=False)
        protected = ProtectedSources(load_config(config)['semantic'], config)
        assert not protected.allows(data/'storage'/'example')
        alias = tmp_path/'ordinary.txt'
        os.link(data/'tls-key.pem', alias)
        assert not protected.allows(alias)
        alias.unlink()
        assert not protected.allows_revision(alias, protected.tls_digest)
    finally:
        if (data/'run.json').exists():
            stop_personal_qdrant(data)


@pytest.mark.skipif(not os.environ.get('SEMANTIC_ENGINE_TEST_QDRANT'), reason='requires a disposable Qdrant executable')
def test_personal_model_options_survive_repeated_setup(tmp_path):
    config, data = tmp_path/'semantic.ini', tmp_path/'private'
    tokenizer = tmp_path/'tokenizer.json'
    socket = tmp_path/'inference.sock'
    try:
        receipt = invoke(config, 'setup-personal', '--data-dir', data, '--model', 'bge-small-en-v1.5',
                         '--socket', socket, '--tokenizer', tokenizer,
                         '--qdrant-binary', os.environ['SEMANTIC_ENGINE_TEST_QDRANT'])
        assert receipt['model'] == 'bge-small-en-v1.5' and receipt['document_backend'] == 'qdrant'
        assert invoke(config, 'setup-personal')['model'] == receipt['model']
        settings = load_config(config)['semantic']
        assert settings['socket'] == str(socket) and settings['tokenizer'] == str(tokenizer)
    finally:
        if (data/'run.json').exists():
            stop_personal_qdrant(data)
