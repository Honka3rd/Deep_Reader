"""Real catalog merging and multipart rejection over memory external data."""
from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
from pathlib import PurePosixPath
import sys
from types import SimpleNamespace
from unittest.mock import Mock,call
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
import main_upload
from document_structure.document_artifact_repository import DocumentListItem
from document_library_routes import router,get_library_ports


@pytest.fixture
def library_api(monkeypatch):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(empty=False,failure=False):
            rows=[] if empty else [DocumentListItem(doc_name='Book.pdf',title='Book',source='structured')]
            before=deepcopy(rows);entries=[]
            for name in ([] if empty else ['Zebra.txt','Book.txt','Book.pdf','ignored.png']):
                p=PurePosixPath(name)
                entries.append(SimpleNamespace(name=p.name,stem=p.stem,suffix=p.suffix,
                    is_file=Mock(return_value=True),stat=Mock(return_value=SimpleNamespace(st_size=4,st_mtime=0))))
            root=SimpleNamespace(exists=Mock(return_value=True),iterdir=Mock(return_value=entries),
                mkdir=Mock(side_effect=lambda *a,**k:pytest.fail('destination mkdir forbidden')))
            def listed(*,query,limit):
                assert limit==200
                if failure:raise OSError('catalog read failure')
                # These are external structured candidates, not a prepared response.
                return deepcopy(rows)
            repository=Mock(spec=['list_documents','resolve_document_names'])
            repository.list_documents.side_effect=listed
            repository.resolve_document_names.side_effect=lambda names:{name:name for name in names}
            activity=SimpleNamespace(snapshot=Mock(return_value={'Book.pdf':'building'}))
            ports=SimpleNamespace(repository=repository,raw_root=root,activity=activity,
                namespace=Mock(side_effect=lambda *a:pytest.fail('namespace write boundary forbidden')),
                file_limit=50*1024*1024,request_limit=51*1024*1024)
            streams=[]
            def temporary(*,mode):
                assert mode=='w+b';stream=BytesIO();streams.append(stream);return stream
            monkeypatch.setattr(main_upload,'TemporaryFile',temporary)
            app=FastAPI();app.include_router(router);app.dependency_overrides[get_library_ports]=lambda:ports
            def cleanup():
                app.dependency_overrides.clear();assert rows==before;assert all(s.closed for s in streams)
                root.mkdir.assert_not_called();ports.namespace.assert_not_called()
                banned=('main','llm','llama_index','faiss','openai','learning.worker','document_preparation')
                banned += ('db','psycopg','psycopg2','reading_preferences.file_repository',
                                    'document_structure.learning_file_repository','document_structure.structured_document_store',
                                    'document_structure.structured_document_artifact_repository')
                assert not [n for n in (sys.modules.keys() - modules_before) if any(n==p or n.startswith(p+'.') for p in banned)]
            stack.callback(cleanup);client=stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client,repo=repository,root=root,activity=activity,streams=streams)
        yield create


def test_empty_catalog(library_api):
    c=library_api(empty=True)
    for path in ('/documents','/documents/management'):
        r=c.client.get(path);assert r.status_code==200 and r.json()=={'items':[],'query':None,'total':0}
        assert 'cache-control' not in r.headers
    assert c.repo.list_documents.call_args_list==[call(query=None,limit=200)]*2


def test_merge_filter_limit_preserve_pdf_txt_identity(library_api):
    c=library_api();r=c.client.get('/documents',params={'q':' Book ','limit':2});assert r.status_code==200
    assert r.json()=={'items':[{'doc_name':'Book.pdf','title':'Book','source':'raw.pdf+structured'},
        {'doc_name':'Book.txt','title':'Book','source':'raw.txt'}],'query':'Book','total':2}
    c.repo.list_documents.assert_called_once_with(query='Book',limit=200)
    c.repo.resolve_document_names.assert_called_once_with(['Book.pdf','Book.txt']);c.activity.snapshot.assert_not_called()


def test_management_projects_raw_and_preparation_status(library_api):
    c=library_api();r=c.client.get('/documents/management',params={'q':'Book'});assert r.status_code==200
    common={'title':'Book','source_size_bytes':4,'source_status':'available','review_required':False,
        'uploaded_at':None,'updated_at':'1970-01-01T00:00:00+00:00','last_error':None}
    assert r.json()=={'query':'Book','total':2,'items':[
        {**common,'doc_name':'Book.pdf','source':'raw.pdf+structured','source_filename':'Book.pdf','source_type':'pdf','preparation_status':'building'},
        {**common,'doc_name':'Book.txt','source':'raw.txt','source_filename':'Book.txt','source_type':'txt','preparation_status':'not_prepared'}]}
    c.activity.snapshot.assert_called_once_with();c.repo.list_documents.assert_called_once_with(query='Book',limit=200)


@pytest.mark.parametrize('path',['/documents','/documents/management'])
def test_invalid_limit_stops_before_storage(library_api,path):
    c=library_api();r=c.client.get(path,params={'limit':0})
    assert r.status_code==422 and r.json()['detail'][0]['loc']==['query','limit']
    c.repo.list_documents.assert_not_called();c.root.exists.assert_not_called()


@pytest.mark.parametrize('path',['/documents','/documents/management'])
def test_storage_failure_is_not_an_empty_catalog(library_api,path):
    c=library_api(failure=True);r=c.client.get(path)
    assert r.status_code==500 and r.json()=={'detail':'catalog read failure'}
    c.repo.list_documents.assert_called_once_with(query=None,limit=200);c.root.exists.assert_not_called()


@pytest.mark.parametrize('mode,status,reason,filename,size,opened',[
    ('non_multipart',400,'validation_failure','upload',0,False),
    ('no_boundary',400,'validation_failure','upload',0,False),
    ('missing_file',400,'missing_source','upload',0,True),
    ('empty_file',400,'missing_source','Book.txt',0,True),
    ('unsafe_name',400,'unsafe_filename','bad.txt',1,True),
    ('extra_field',400,'validation_failure','upload',0,True),
    ('oversize',413,'file_too_large','upload',0,False),
],ids=['non_multipart','no_boundary','missing_file','empty_file','unsafe_name','extra_field','declared_oversize'])
def test_upload_rejections_close_stream_without_publication(library_api,mode,status,reason,filename,size,opened):
    c=library_api()
    if mode=='non_multipart':r=c.client.post('/documents/upload',json={'file':'x'})
    elif mode=='no_boundary':r=c.client.post('/documents/upload',content=b'x',headers={'Content-Type':'multipart/form-data'})
    elif mode=='oversize':r=c.client.post('/documents/upload',content=b'x',headers={
        'Content-Type':'multipart/form-data; boundary=x','Content-Length':str(51*1024*1024+1)})
    elif mode=='missing_file':r=c.client.post('/documents/upload',files={'title':(None,'Title')})
    elif mode=='extra_field':r=c.client.post('/documents/upload',files={'unexpected':(None,'x')})
    else:r=c.client.post('/documents/upload',files={'file':('../bad.txt' if mode=='unsafe_name' else 'Book.txt',b'' if mode=='empty_file' else b'x','text/plain')})
    assert r.status_code==status and 'cache-control' not in r.headers
    stem=PurePosixPath(filename).stem
    assert r.json()=={'doc_name':stem,'title':stem if mode=='empty_file' else None,'source_filename':filename,
        'source_type':'txt' if filename.endswith('.txt') else 'unknown','source_size_bytes':size,
        'source_hash':None,'uploaded_at':None,'source_status':'failed','preparation_status':'unknown',
        'conflict_policy':'reject','reason':reason}
    assert len(c.streams)==int(opened);assert all(s.closed for s in c.streams)
    c.repo.list_documents.assert_not_called();c.root.exists.assert_not_called();c.activity.snapshot.assert_not_called()
