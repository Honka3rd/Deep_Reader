"""Reading-options business guard: real routing/projection, no runtime or storage."""
from collections import Counter
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from learning_routes import get_learning_runtime, router


# Independent reviewed expectations: language design LLRN-01's curated table.
# Never call the production registry/projection to construct expected output.
EXPECTED_SCHEMES = {
    'en': 'cefr_reading', 'zh': 'tocfl_reading', 'ja': 'jlpt_reading',
    'ko': 'topik_reading', 'es': 'cefr_reading', 'pt': 'cefr_reading',
    'fr': 'cefr_reading', 'de': 'cefr_reading', 'it': 'cefr_reading',
    'ru': 'cefr_reading', 'ar': 'deep_reader_reading', 'hi': 'deep_reader_reading',
    'tr': 'cefr_reading', 'nl': 'cefr_reading', 'pl': 'cefr_reading',
    'uk': 'cefr_reading', 'id': 'deep_reader_reading', 'vi': 'deep_reader_reading',
    'th': 'deep_reader_reading',
}


@pytest.fixture
def options_api():
    app = FastAPI()
    app.include_router(router)

    def unexpected_runtime():
        raise AssertionError('reading options must not acquire a learning runtime')

    app.dependency_overrides[get_learning_runtime] = unexpected_runtime
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def test_options_catalog_contract(options_api):
    response = options_api.get('/reading-preferences/options')
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    catalog = response.json()
    assert set(catalog) == {'language_codes', 'proficiency_schemes'}
    codes = catalog['language_codes']
    assert isinstance(codes, list)
    assert 'unknown' not in codes
    assert Counter(codes) == Counter({code: 1 for code in EXPECTED_SCHEMES})

    schemes = catalog['proficiency_schemes']
    assert isinstance(schemes, list)
    assert Counter(scheme['language_code'] for scheme in schemes) == Counter(
        {code: 1 for code in EXPECTED_SCHEMES})
    for scheme in schemes:
        assert set(scheme) == {
            'language_code', 'scheme_id', 'version', 'label', 'scope_note', 'levels',
        }
        assert scheme['scheme_id'] == EXPECTED_SCHEMES[scheme['language_code']]
        assert scheme['version'] == '1'
        assert isinstance(scheme['levels'], list) and scheme['levels']


def test_options_important_proficiency_levels(options_api):
    response = options_api.get('/reading-preferences/options')
    assert response.status_code == 200
    schemes = {item['language_code']: item for item in response.json()['proficiency_schemes']}
    expected = {
        'en': ('cefr_reading', ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']),
        'zh': ('tocfl_reading', ['1', '2', '3', '4', '5', '6']),
        'ja': ('jlpt_reading', ['N5', 'N4', 'N3', 'N2', 'N1']),
    }
    for code, (scheme_id, level_ids) in expected.items():
        scheme = schemes[code]
        assert scheme['scheme_id'] == scheme_id
        assert scheme['version'] == '1'
        for field in ('label', 'scope_note'):
            assert isinstance(scheme[field], str) and scheme[field].strip(), (code, field)
        assert [level['level_id'] for level in scheme['levels']] == level_ids, code
        assert [level['order'] for level in scheme['levels']] == list(range(1, len(level_ids) + 1)), code
        for level in scheme['levels']:
            assert set(level) == {'level_id', 'order', 'label', 'reading_description'}
            assert type(level['order']) is int
            for field in ('label', 'reading_description'):
                assert isinstance(level[field], str) and level[field].strip(), (code, field)


def test_options_readonly_without_runtime_or_backends(options_api):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    assert not hasattr(options_api.app.state, 'learning_runtime')
    assert not hasattr(options_api.app.state, 'learning_container')
    first = options_api.get('/reading-preferences/options')
    second = options_api.get('/reading-preferences/options')
    assert first.status_code == second.status_code == 200
    assert first.headers['cache-control'] == second.headers['cache-control'] == 'no-store'
    assert first.json() == second.json()
    assert not hasattr(options_api.app.state, 'learning_runtime')
    forbidden = (
        'main', 'llm', 'llama_index', 'openai', 'transformers', 'torch', 'faiss',
        'learning.worker', 'config', 'db',
        'psycopg', 'psycopg2', 'asyncpg', 'sqlalchemy',
        'reading_preferences.file_repository',
        'document_structure.learning_file_repository',
        'document_structure.structured_document_artifact_repository',
        'document_structure.structured_document_store',
    )
    assert not [name for name in (sys.modules.keys() - modules_before)
                if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden)]
