"""Real HTTP routing/schema/service with storage replaced by per-test memory.

This does not test database transactions, persistence or application startup.
"""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from learning import LearningBusy, LearningModeUnavailable
from learning_route_errors import error_detail
from learning_routes import get_learning_runtime, router
from reading_preferences.effective import issue
from reading_preferences.models import PreferenceStorageError, WorkspacePreferences, WorkspaceScope
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.service import ReadingPreferencesService
from section_tasks.learning_errors import LearningHintsError, LearningTranslationError


class MemoryWorkspaceRepository:
    """Only a storage double; no simulated SQL, CAS or retry algorithm."""

    def __init__(self):
        self.scope = WorkspaceScope('api-test')
        self.workspace = WorkspacePreferences(self.scope)
        self.save_calls = []
        self.failure = None

    def read_workspace(self):
        return self.workspace

    def save_workspace(self, native_language, *, expected_revision, mutation_id):
        self.save_calls.append((native_language, expected_revision, mutation_id))
        if self.failure is not None:
            raise self.failure
        self.workspace = replace(self.workspace, native_language=native_language,
                                 revision=self.workspace.revision + 1)
        return self.workspace


@pytest.fixture
def workspace_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    repository = MemoryWorkspaceRepository()
    profiles = Mock(spec=ExistingProfileLanguageReader)
    runtime = SimpleNamespace(preferences=ReadingPreferencesService(repository, profiles))
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_learning_runtime] = lambda: runtime
    try:
        with TestClient(app) as client:
            yield client, repository
    finally:
        app.dependency_overrides.clear()
        profiles.read.assert_not_called()
        forbidden = ('main', 'llm', 'llama_index', 'openai', 'psycopg', 'db', 'config',
                     'learning.worker',
                     'reading_preferences.file_repository')
        assert not [name for name in (sys.modules.keys() - modules_before)
                    if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden)]


def test_workspace_json_save_and_readback(workspace_api):
    client, repository = workspace_api
    initial = client.get('/reading-preferences/workspace')
    assert initial.status_code == 200
    assert initial.json() == {'revision': 0, 'native_language': None}
    assert repository.save_calls == []

    saved = client.put('/reading-preferences/workspace', json={
        'native_language': 'zh', 'expected_revision': 0, 'mutation_id': 'api-save-1',
    })
    assert saved.status_code == 200
    assert saved.json() == {'revision': 1, 'native_language': 'zh'}
    assert repository.save_calls == [('zh', 0, 'api-save-1')]
    assert repository.workspace == WorkspacePreferences(WorkspaceScope('api-test'), 1, 'zh')

    readback = client.get('/reading-preferences/workspace')
    assert readback.status_code == 200
    assert readback.json() == {'revision': 1, 'native_language': 'zh'}
    assert repository.save_calls == [('zh', 0, 'api-save-1')]
    for response in (initial, saved, readback):
        assert response.headers['cache-control'] == 'no-store'


def test_invalid_json_field_never_reaches_storage(workspace_api):
    client, repository = workspace_api
    response = client.put('/reading-preferences/workspace', json={
        'native_language': 'zh', 'expected_revision': True, 'mutation_id': 'api-invalid-1',
    })
    assert response.status_code == 422
    assert response.json() == {'detail': {
        'kind': 'invalid_request', 'code': 'preference_request_invalid',
    }}
    assert response.headers['cache-control'] == 'no-store'
    assert repository.save_calls == []
    assert repository.workspace == WorkspacePreferences(WorkspaceScope('api-test'))


def test_storage_failure_is_sanitized_and_preserves_memory(workspace_api):
    client, repository = workspace_api
    repository.workspace = WorkspacePreferences(repository.scope, 7, 'en')
    repository.failure = PreferenceStorageError('private storage diagnostic')
    response = client.put('/reading-preferences/workspace', json={
        'native_language': 'zh', 'expected_revision': 7, 'mutation_id': 'api-failure-1',
    })
    assert response.status_code == 503
    assert response.json() == {'detail': {
        'kind': 'unavailable', 'code': 'preference_storage_unavailable',
    }}
    assert response.headers['cache-control'] == 'no-store'
    assert repository.save_calls == [('zh', 7, 'api-failure-1')]
    assert repository.workspace == WorkspacePreferences(WorkspaceScope('api-test'), 7, 'en')


@pytest.mark.parametrize(('error', 'status', 'code'), [
    (LearningBusy('learning_worker_busy'), 503, 'learning_worker_busy'),
    (LearningModeUnavailable((issue('native_language_required'),)), 422, 'learning_mode_unavailable'),
    (LearningTranslationError('learning_translation_sentence_capacity_exceeded'), 422, 'learning_capacity_exceeded'),
    (LearningHintsError('private provider diagnostic', outcome_known=False), 503, 'learning_provider_unavailable'),
])
def test_extracted_error_types_keep_http_mapping(error, status, code):
    actual_status, detail = error_detail(error, preference=False, mutation=True)
    assert actual_status == status
    assert detail['code'] == code
    assert 'private provider diagnostic' not in str(detail)
