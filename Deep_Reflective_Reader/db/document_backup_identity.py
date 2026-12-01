"""Read-only acceptance capture and opaque PostgreSQL deletion admission identity.

No credentials or captured payloads cross the HTTP boundary. This is an admission
snapshot, not a transaction spanning filesystem cleanup and SQL deletion.
"""
import hashlib
import json
from pathlib import Path

from config.storage_namespace_helper import StorageNamespaceHelper as Names

TABLES = ("raw_source_metadata", "document_profile", "parse_events", "chapters", "sections",
          "task_units", "content_blocks", "artifacts", "structured_document_snapshots", "ocr_runs")
LEARNING = ("learning_sentences", "learning_cache_entries", "learning_operations",
            "learning_commands", "learning_checkpoints")


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, indent=2).encode()


def capture(connection, filename, namespace, raw_root):
    """Resolve within the same repeatable-read snapshot used for all captured rows."""
    stem = Names.stem(filename)
    rows = connection.execute(
        "SELECT * FROM documents WHERE namespace=%s AND (document_name=%s OR "
        "(left(document_name,-4)=%s AND lower(right(document_name,4)) IN ('.pdf','.txt'))) ORDER BY id",
        (namespace, stem, stem)).fetchall()
    name = Names.resolve(filename, existing={r['document_name'] for r in rows},
                         raw_names=Names.raw_names(raw_root, filename))
    rows = [r for r in rows if r['document_name'] == name]
    if len(rows) != 1:
        raise ValueError('backup_document_missing_or_ambiguous')
    doc_id = rows[0]['id']
    snapshot = {'documents': rows}
    for table in TABLES + LEARNING:
        if connection.execute('SELECT to_regclass(%s) AS name', (table,)).fetchone()['name']:
            column = 'document_row_id' if table in LEARNING else 'document_id'
            snapshot[table] = connection.execute(
                f'SELECT * FROM {table} WHERE {column}=%s ORDER BY 1,2', (doc_id,)).fetchall()
    if connection.execute("SELECT to_regclass('ocr_pages') AS name").fetchone()['name']:
        snapshot['ocr_pages'] = connection.execute(
            'SELECT p.* FROM ocr_pages p JOIN ocr_runs r ON r.id=p.ocr_run_id '
            'WHERE r.document_id=%s ORDER BY p.id', (doc_id,)).fetchall()
    for table, predicate, args in (
        ('reading_workspace_preferences', 'namespace=%s', (namespace,)),
        ('reading_book_preferences', 'namespace=%s AND document_id=%s', (namespace, name)),
    ):
        if connection.execute('SELECT to_regclass(%s) AS name', (table,)).fetchone()['name']:
            snapshot[table] = connection.execute(f'SELECT * FROM {table} WHERE {predicate}', args).fetchall()
    return name, snapshot


def storage_scope(connection):
    """Actual catalog identity, opaque outside the DB/backup boundary."""
    cluster = connection.execute(
        'SELECT system_identifier::text AS identity FROM pg_catalog.pg_control_system()').fetchone()
    scope = connection.execute(
        "SELECT pg_catalog.current_database() AS database, d.oid AS database_oid, "
        "n.nspname AS schema, n.oid AS schema_oid, c.oid AS documents_oid "
        "FROM pg_catalog.pg_database d, pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace "
        "WHERE d.datname=pg_catalog.current_database() AND c.oid='documents'::regclass").fetchone()
    if not cluster or not scope:
        raise ValueError('backup_identity_unavailable')
    return hashlib.sha256(encoded(['postgres-backup-scope-v1', cluster, scope])).hexdigest()


def _stat_identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _deletion_rows(snapshot, namespace):
    """Normalize only lifecycle materialization of an untouched workspace.

    Capture/backup validation retain the actual rows. An absent workspace already
    means these defaults to the preferences owner. Exact row equality deliberately
    retains every receipt/revision change and any future additional column.
    """
    pristine = dict(namespace=namespace, scope_kind='workspace', schema_version=1,
                    revision=0, native_language=None, receipt=None)
    if snapshot.get('reading_workspace_preferences') == [pristine]:
        return {**snapshot, 'reading_workspace_preferences': []}
    return snapshot


def delete_token(dsn, namespace, doc_name, *, raw_root, derived_root):
    """Fail closed when actual database identity cannot be established.

    pg_control_system() requires permission. Never substitute configured DSN,
    current_database alone, or a caller-supplied namespace for cluster identity.
    """
    raw_root, derived_root = Path(raw_root), Path(derived_root)
    source = Names.resolve_raw_source(raw_root, doc_name)
    before = source.stat()
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    with _connect(dsn) as connection:
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        scope = storage_scope(connection)
        name, snapshot = capture(connection, doc_name, namespace, raw_root)
    after = source.stat()
    if _stat_identity(before) != _stat_identity(after) or Names.resolve_raw_source(raw_root, doc_name) != source:
        raise ValueError('backup_source_changed')
    identity = ['backup-delete-v2', scope, namespace, name, _deletion_rows(snapshot, namespace),
                str(raw_root.resolve()), str(derived_root.resolve()), str(source),
                _stat_identity(after), digest.hexdigest()]
    return hashlib.sha256(encoded(identity)).hexdigest()


def _connect(dsn):
    """Load the driver only when a real storage connection is requested."""
    import psycopg
    from psycopg.rows import dict_row
    return psycopg.connect(dsn, row_factory=dict_row)
