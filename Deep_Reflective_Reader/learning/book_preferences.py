"""Canonical-book preference read without worker or model dependencies."""


class BookPreferencesReader:
    def __init__(self, repository, preferences):
        self.repository = repository
        self.preferences = preferences

    def read_book_preferences(self, document_id):
        """Require a canonical existing book before exposing its settings."""
        self.repository.read_sources(document_id, limit=1)
        return self.preferences.read_book(document_id)
