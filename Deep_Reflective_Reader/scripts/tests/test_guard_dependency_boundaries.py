"""Negative controls for the real note guard's immediate and teardown sentinels."""
from contextlib import contextmanager

import pytest
from test_note_api import note_api, get_note_coordinator


@pytest.mark.parametrize('port', ['chapter_summary_service', 'document_preparation_pipeline'])
def test_forbidden_dependency_use_fails_even_with_shared_collection(port):
    # Reuse the actual guard fixture, including client/override cleanup and audit.
    # The deliberate bad call is only in this negative control, never a business case.
    with pytest.raises(AssertionError, match="note forbidden dependency calls: \\['generate'\\]"):
        with contextmanager(note_api.__wrapped__)() as case:
            coordinator = case.client.app.dependency_overrides[get_note_coordinator]()
            with pytest.raises(pytest.fail.Exception, match='note accessed preparation/model/profile dependency: generate'):
                getattr(coordinator, port).generate()
