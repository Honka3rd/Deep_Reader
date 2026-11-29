"""Real lifecycle preflight, memory identity/IO ports; never physical mutation."""
from contextlib import ExitStack,contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock,call,create_autospec
import pytest
from pydantic import ValidationError
from api_schemas import DocumentDeleteContextResponse
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.document_file_identity import DocumentFileIdentity
from app.document_rename import DocumentRename
from document_structure.document_artifact_repository import DocumentArtifactRepository
from document_structure.structured_document import StructuredDocument
from document_lifecycle_routes import router,get_lifecycle_ports
DOC='Book.pdf';NEW='Renamed.pdf';ROOT=Path('/memory-unit23/raw');DERIVED=Path('/memory-unit23/derived')
COMMAND='11111111-2222-4333-8444-555555555555';GEN='a'*32;BACKUP='b'*64


def expected_token(name=DOC):
    scope=sha256(json.dumps(['memory-repository',str(ROOT),str(DERIVED)]).encode()).hexdigest()
    return sha256(json.dumps([scope,name,'incarnation-1',None,GEN]).encode()).hexdigest()


@pytest.fixture
def lifecycle_api(monkeypatch):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(mode='normal',doc_name=DOC):
            doc=StructuredDocument.from_dict({'document_id':doc_name,'title':'Book','language':'en','raw_text':'Protected body',
                'chapters':[{'chapter_id':'chapter-1','title':'Main Body','level':1,'sections':[
                    {'section_id':'section-1','section_index':0,'title':'Main Body','level':2,
                     'content':'Protected body','char_start':0,'char_end':14,'parent_chapter_id':'chapter-1',
                     'task_units':[{'unit_id':'unit-1','title':'Main Body','container_title':'Main Body',
                         'content':'Protected body','source_section_ids':['section-1'],
                         'parent_section_id':'section-1','is_fallback_generated':False}]}]}],'parse_provenance':{'interaction_epoch':'incarnation-1'},
                'document_task_artifacts':{'metadata':{'note':{'keep':'Note'},'preferences':{'native_language':'zh'},'receipts':{'keep':1}}}})
            # This validates a fixed external-port value, not physical backup identity.
            backup_context = DocumentDeleteContextResponse.model_validate({
                'doc_name': doc_name, 'backup_token': BACKUP})
            state={'document':doc,'backup_context':backup_context,
                   'other':{'name':'Other.txt','body':'Other book'}};before=deepcopy(state)
            events=[]
            class Repository:
                lifecycle_storage_identity='memory-repository'
                def resolve_document_name(self,name):events.append(('resolve',name));return name
                def load_document(self,name):
                    events.append(('load',name));assert name==doc_name
                    if mode=='missing':raise FileNotFoundError('missing')
                    if mode=='storage':raise OSError('private lifecycle diagnostic')
                    return deepcopy(doc)
                def contains_document(self,name):events.append(('contains',name));return mode=='collision' and name==NEW
                def get_backup_delete_token(self,name,**roots):
                    events.append(('backup',name));assert roots=={'raw_root':ROOT,'derived_root':DERIVED}
                    if mode=='storage':raise OSError('private backup diagnostic')
                    return backup_context.backup_token
                def __getattr__(self,name):pytest.fail('unauthorized lifecycle repository '+name)
            # Only external filesystem observations and locking are replaced. Formal
            # rename/source/destination/name/preflight methods execute unchanged.
            for method in ('exists','is_symlink','is_file','is_dir'):
                original=getattr(Path,method)
                monkeypatch.setattr(Path,method,lambda path,*a,_original=original,**k:
                    False if str(path).startswith('/memory-unit23') else _original(path,*a,**k))
            original_resolve=Path.resolve
            monkeypatch.setattr(Path,'resolve',lambda path,*a,**k:path if str(path).startswith('/memory-unit23') else original_resolve(path,*a,**k))
            @contextmanager
            def identity_lock(identity):
                events.append(('identity_lock',))
                try:yield
                finally:events.append(('identity_unlock',))
            @contextmanager
            def rename_lock(rename):
                events.append(('rename_lock',))
                try:yield
                finally:events.append(('rename_unlock',))
            def identity_read(identity,name):events.append(('generation',name));return GEN
            monkeypatch.setattr(DocumentFileIdentity,'locked',identity_lock)
            monkeypatch.setattr(DocumentFileIdentity,'read',identity_read)
            monkeypatch.setattr(DocumentFileIdentity,'advance',lambda *a,**k:pytest.fail('identity advance forbidden'))
            monkeypatch.setattr(DocumentRename,'_locked',rename_lock)
            monkeypatch.setattr(DocumentRename,'_save',lambda *a,**k:pytest.fail('journal publication forbidden'))
            activity=SimpleNamespace(snapshot=Mock(return_value={DOC:'building'} if mode=='building' else {}),
                forget=Mock(side_effect=lambda *a:pytest.fail('forget forbidden')))
            external = Repository()
            repository = create_autospec(DocumentArtifactRepository, instance=True, spec_set=True)
            for name in dir(DocumentArtifactRepository):
                if name.startswith('_'):
                    continue
                port = getattr(repository, name)
                if isinstance(port, Mock):
                    port.side_effect = lambda *a, _name=name, **k: pytest.fail('unauthorized lifecycle repository ' + _name)
            for name in ('resolve_document_name', 'load_document', 'contains_document', 'get_backup_delete_token'):
                getattr(repository, name).side_effect = getattr(external, name)
            repository.lifecycle_storage_identity = external.lifecycle_storage_identity
            ports=SimpleNamespace(repository=repository,raw_root=ROOT,derived_root=DERIVED,activity=activity)
            app=FastAPI();app.include_router(router);app.dependency_overrides[get_lifecycle_ports]=lambda:ports
            def cleanup():
                app.dependency_overrides.clear();assert state==before;activity.forget.assert_not_called()
                banned=('main','llm','llama_index','faiss','openai','learning.worker','document_preparation')
                banned += ('db','psycopg','psycopg2','reading_preferences.file_repository',
                                    'document_structure.learning_file_repository','document_structure.structured_document_store',
                                    'document_structure.structured_document_artifact_repository')
                assert not [n for n in (sys.modules.keys() - modules_before) if any(n==p or n.startswith(p+'.') for p in banned)]
            stack.callback(cleanup);client=stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client,events=events,activity=activity,repository=repository)
        yield create


def payload(**extra):
    return {'doc_name':DOC,'action':'rename','new_doc_name':NEW,'command_id':COMMAND,
        'expected_source_token':'0'*64,**extra}


def rejected(action,reason,status='rejected',**extra):
    return {'doc_name':DOC,'action':action,'status':status,'new_doc_name':None,'reason':reason,
        'source_affected':False,'structured_artifacts_affected':False,'derived_resources_affected':False,
        'archived':None,'deleted':False if action=='delete' else None,'recovery_required':False,'operation_id':None,**extra}


@pytest.mark.parametrize('name',['Book.pdf','Book.txt'],ids=['pdf','txt'])
def test_contexts_are_read_only_and_source_bound(lifecycle_api,name):
    c=lifecycle_api(doc_name=name);r=c.client.get('/documents/lifecycle/rename-context',params={'doc_name':name})
    assert r.status_code==200 and r.json()=={'doc_name':name,'source_token':expected_token(name)}
    assert c.events==[('resolve',name),('load',name),('generation',name)]
    r=c.client.get('/documents/lifecycle/delete-context',params={'doc_name':name})
    assert r.status_code==200 and r.json()=={'doc_name':name,'backup_token':BACKUP}
    assert c.events[-2:]==[('resolve',name),('backup',name)]
    assert 'cache-control' not in r.headers;c.activity.snapshot.assert_not_called()


@pytest.mark.parametrize('endpoint,body,expected',[
 ('delete',{'doc_name':DOC,'action':'archive'},rejected('archive','unsupported_action',deleted=False)),
 ('delete',{'doc_name':DOC,'action':'delete','confirm':False},rejected('delete','validation_failure')),
 ('rename',{'doc_name':DOC,'action':'archive'},rejected('archive','unsupported_action')),
],ids=['wrong_delete_action','unconfirmed_delete','wrong_rename_action'])
def test_action_and_confirmation_stop_before_io(lifecycle_api,endpoint,body,expected):
    c=lifecycle_api();r=c.client.post('/documents/lifecycle/'+endpoint,json=body)
    assert r.status_code==400 and r.json()==expected and 'cache-control' not in r.headers
    assert not c.events;c.activity.snapshot.assert_not_called()


@pytest.mark.parametrize('change',[{'new_doc_name':None},{'new_doc_name':'../unsafe.txt'}],ids=['missing_name','unsafe_name'])
def test_rename_schema_rejects_before_io(lifecycle_api,change):
    c=lifecycle_api();r=c.client.post('/documents/lifecycle/rename',json=payload(**change))
    assert r.status_code==422 and r.json()['detail'][0]['type']=='value_error'
    assert not c.events;c.activity.snapshot.assert_not_called()


@pytest.mark.parametrize('endpoint',['delete','rename'])
def test_building_stops_before_identity_or_mutation(lifecycle_api,endpoint):
    c=lifecycle_api('building');body=payload() if endpoint=='rename' else {'doc_name':DOC,'action':'delete','confirm':True}
    r=c.client.post('/documents/lifecycle/'+endpoint,json=body)
    assert r.status_code==409 and r.json()==rejected(endpoint,'conflict','conflict')
    assert not c.events;c.activity.snapshot.assert_called_once_with()


def test_destination_collision_executes_formal_predicate(lifecycle_api):
    c=lifecycle_api('collision');r=c.client.post('/documents/lifecycle/rename',json=payload(expected_source_token=expected_token()))
    assert r.status_code==409 and r.json()==rejected('rename','conflict','conflict')
    assert ('contains',NEW) in c.events and not any(e[0] in ('load','rename_lock') for e in c.events)
    c.activity.snapshot.assert_called_once_with()


def test_stale_source_stops_before_journal(lifecycle_api):
    c=lifecycle_api();r=c.client.post('/documents/lifecycle/rename',json=payload())
    assert r.status_code==409 and r.json()==rejected('rename','conflict','conflict')
    assert c.events.count(('load',DOC))==1 and c.events.count(('generation',DOC))==1
    assert c.events[-1]==('rename_unlock',) and c.events.count(('rename_lock',))==1


def test_stale_backup_stops_before_delete(lifecycle_api):
    c=lifecycle_api();r=c.client.post('/documents/lifecycle/delete',json={
        'doc_name':DOC,'action':'delete','confirm':True,'expected_backup_token':'0'*64})
    assert r.status_code==409 and r.json()==rejected('delete','conflict','conflict')
    assert c.events==[('identity_lock',),('resolve',DOC),('backup',DOC),('identity_unlock',)]


@pytest.mark.parametrize('mode,status,detail',[
    ('missing',404,'missing_document'),('storage',503,'storage_failure')])
def test_context_read_failure(lifecycle_api,mode,status,detail):
    c=lifecycle_api(mode);r=c.client.get('/documents/lifecycle/rename-context',params={'doc_name':DOC})
    assert r.status_code==status and r.json()=={'detail':detail}
    assert c.events==[('resolve',DOC),('load',DOC)]
    assert 'private' not in r.text;c.activity.snapshot.assert_not_called()


def test_delete_evidence_storage_failure_is_sanitized(lifecycle_api):
    c=lifecycle_api('storage');r=c.client.get('/documents/lifecycle/delete-context',params={'doc_name':DOC})
    assert r.status_code==503 and r.json()=={'detail':'backup_identity_unavailable'}
    assert c.events==[('resolve',DOC),('backup',DOC)] and 'private' not in r.text


def test_empty_hierarchy_remains_rejected():
    with pytest.raises(ValueError,match='hierarchy chapters are required'):
        StructuredDocument.from_dict({'document_id':DOC,'title':'Book','raw_text':'Protected body','chapters':[]})


@pytest.mark.parametrize('value,error_type', [
    (None, 'string_type'), (True, 'string_type'), ('z'*64, 'string_pattern_mismatch')
], ids=['null', 'boolean', 'non_hex'])
def test_invalid_backup_fixture_rejected_by_formal_schema(value, error_type):
    with pytest.raises(ValidationError) as caught:
        DocumentDeleteContextResponse.model_validate({'doc_name': DOC, 'backup_token': value})
    assert [(e['loc'], e['type']) for e in caught.value.errors()] == [(('backup_token',), error_type)]


def test_invalid_backup_request_stops_before_external_ports(lifecycle_api):
    c = lifecycle_api()
    response = c.client.post('/documents/lifecycle/delete', json={
        'doc_name': DOC, 'action': 'delete', 'confirm': True, 'expected_backup_token': True})
    assert response.status_code == 422
    assert response.json() == {'detail': [{'type': 'string_type',
        'loc': ['body', 'expected_backup_token'], 'msg': 'Input should be a valid string', 'input': True}]}
    assert 'cache-control' not in response.headers
    assert not c.events and not c.repository.mock_calls
    c.activity.snapshot.assert_not_called()


def test_memory_repository_cannot_invent_port_or_signature(lifecycle_api):
    c = lifecycle_api()
    with pytest.raises(AttributeError):
        c.repository.invented_backup_method = Mock()
    with pytest.raises(TypeError, match='raw_root'):
        c.repository.get_backup_delete_token(DOC)
    assert not c.events and not c.repository.mock_calls
    c.activity.snapshot.assert_not_called()
