"""Recovery admission uses real coordinator/store callbacks over memory ports."""
from copy import deepcopy
import pytest
from test_thinking_api import thinking_api, generate, post, ANSWER, QUESTION, EVALUATION, expected, revision


def record(c, sid):
    return c.repo.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['critical_thinking_session'][sid]


def leave_submitted(c, monkeypatch):
    sid = generate(c)
    original = c.repo.mutate_document_artifacts
    def fail_final(name, callback):
        if c.repo.commits == 2:
            raise RuntimeError('private final save diagnostic')
        return original(name, callback)
    with monkeypatch.context() as patch:
        patch.setattr(c.repo, 'mutate_document_artifacts', fail_final)
        r = post(c, 'submit-answer', session_id=sid, answer=ANSWER)
        assert r.status_code == 500 and r.json() == {'detail':'critical_thinking_save_unconfirmed'}
    assert record(c, sid)['status'] == 'answer_submitted'
    assert record(c, sid)['payload'] == {'question':QUESTION, 'answer':ANSWER}
    assert (len(c.qprompts), len(c.eprompts), c.repo.commits) == (1, 1, 2)
    return sid


def test_submitted_read_exposes_explicit_recovery_without_dispatch(thinking_api, monkeypatch):
    c = thinking_api(); sid = leave_submitted(c, monkeypatch)
    before = deepcopy(c.repo.state); c.repo.events.clear()
    r = post(c, 'read', session_id=sid)
    assert r.status_code == 200
    assert r.json() == expected('answer_submitted', sid, ANSWER, revision=revision(c, sid))
    assert r.json()['payload']['retry_eligible'] is True
    assert r.json()['payload']['retry_requires_confirmation'] is True
    assert r.json()['payload']['session_revision'] == record(c, sid)['metadata']['session_revision']
    assert c.repo.events == ['load', 'load'] and c.repo.state == before
    assert (len(c.qprompts), len(c.eprompts), c.repo.commits) == (1, 1, 2)


def retry(c, sid, rev, **overrides):
    return post(c, 'retry-evaluation', session_id=sid, **{
        'expected_session_revision':rev, 'acknowledge_possible_duplicate_cost':True, **overrides})


def test_confirmed_recovery_claims_before_evaluation_and_replay_stops(thinking_api, monkeypatch):
    c=thinking_api();sid=leave_submitted(c,monkeypatch);old=revision(c,sid)
    c.repo.events.clear();r=retry(c,sid,old)
    assert r.status_code==200 and r.json()==expected('completed',sid,ANSWER,EVALUATION,revision=revision(c,sid))
    assert revision(c,sid)!=old and c.repo.events==['load','load','save','evaluation','save']
    before=deepcopy(c.repo.state);c.repo.events.clear()
    r=retry(c,sid,old)
    assert r.status_code==409 and r.json()=={'detail':'stale_critical_thinking_session'}
    assert c.repo.events==['load','load'] and c.repo.state==before
    r=post(c,'read',session_id=sid)
    assert r.json()==expected('completed',sid,ANSWER,EVALUATION,revision=revision(c,sid))
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,2,4)


@pytest.mark.parametrize('override',[
    {'acknowledge_possible_duplicate_cost':False}, {'expected_session_revision':None},
],ids=['no_consent','no_revision'])
def test_unknown_requires_read_revision_and_consent(thinking_api,monkeypatch,override):
    c=thinking_api();sid=leave_submitted(c,monkeypatch);before=deepcopy(c.repo.state);c.repo.events.clear()
    r=retry(c,sid,revision(c,sid),**override)
    assert r.status_code==400 and r.json()=={'detail':'critical_thinking_recovery_confirmation_required'}
    assert c.repo.state==before and c.repo.events==['load','load']
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,1,2)


def test_retry_claim_save_failure_never_dispatches(thinking_api,monkeypatch):
    c=thinking_api();sid=leave_submitted(c,monkeypatch);before=deepcopy(c.repo.state);c.repo.events.clear()
    def fail(*args):raise RuntimeError('PRIVATE admission error')
    monkeypatch.setattr(c.repo,'mutate_document_artifacts',fail)
    r=retry(c,sid,revision(c,sid))
    assert r.status_code==500 and r.json()=={'detail':'critical_thinking_save_unconfirmed'}
    assert c.repo.events==['load','load','load'] and c.repo.state==before
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,1,2)


def test_late_original_evaluation_cannot_publish_over_recovery(thinking_api):
    # A deterministic provider callback, not a concurrency executor or fake CAS.
    c=thinking_api();sid=generate(c);observed=[]
    def recover():
        c.controls.pop('on_evaluation')
        r=post(c,'read',session_id=sid);rev=r.json()['payload']['session_revision']
        assert r.json()==expected('answer_submitted',sid,ANSWER,revision=rev)
        observed.append(retry(c,sid,rev))
        # The same recovery command cannot dispatch while/after its revision advanced.
        duplicate=retry(c,sid,rev)
        assert duplicate.status_code==409 and duplicate.json()=={'detail':'stale_critical_thinking_session'}
    c.controls['on_evaluation']=recover
    r=post(c,'submit-answer',session_id=sid,answer=ANSWER)
    assert r.status_code==409 and r.json()=={'detail':'stale_critical_thinking_session'}
    assert observed[0].status_code==200
    assert observed[0].json()==expected('completed',sid,ANSWER,EVALUATION,revision=revision(c,sid))
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,2,4)
    assert c.repo.events==['load','question','save','load','load','save','evaluation',
                          'load','load','load','load','save','evaluation','save','load','load']


def test_source_change_before_retry_claim_stops_provider(thinking_api,monkeypatch):
    from dataclasses import replace
    c=thinking_api();sid=leave_submitted(c,monkeypatch);rev=revision(c,sid)
    original=c.repo.mutate_document_artifacts
    def change_source(name,callback):
        for state in (c.repo.state,c.before):
            doc=state['document'];state['document']=replace(doc,parse_provenance={**doc.parse_provenance,'artifact_generation_epoch':'changed'})
        return original(name,callback)
    monkeypatch.setattr(c.repo,'mutate_document_artifacts',change_source)
    c.repo.events.clear();r=retry(c,sid,rev)
    assert r.status_code==409 and r.json()=={'detail':'stale_critical_thinking_source'}
    assert c.repo.events==['load','load'] and record(c,sid)['status']=='answer_submitted'
    assert revision(c,sid)==rev
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,1,2)


@pytest.mark.parametrize('fields',[{'expected_session_revision':True},{'acknowledge_possible_duplicate_cost':'yes'}])
def test_recovery_request_types_reject_before_ports(thinking_api,fields):
    c=thinking_api();r=post(c,'retry-evaluation',session_id='known',**fields)
    assert r.status_code==422 and r.json()['detail'][0]['loc'][-1]==next(iter(fields))
    assert c.repo.events==[] and c.repo.state==c.before and not c.qprompts and not c.eprompts


def test_final_commit_ack_loss_reads_exact_saved_revision_without_re_evaluation(thinking_api,monkeypatch):
    c=thinking_api();sid=generate(c);original=c.repo.mutate_document_artifacts
    def lose_final_ack(name,callback):
        result=original(name,callback)
        if c.repo.commits==3:raise RuntimeError('PRIVATE lost acknowledgement')
        return result
    monkeypatch.setattr(c.repo,'mutate_document_artifacts',lose_final_ack)
    r=post(c,'submit-answer',session_id=sid,answer=ANSWER)
    assert r.status_code==200 and r.json()==expected('completed',sid,ANSWER,EVALUATION,revision=revision(c,sid))
    before=deepcopy(c.repo.state)
    assert post(c,'read',session_id=sid).json()==r.json()
    assert c.repo.state==before and (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,1,3)
    assert c.repo.events==['load','question','save','load','load','save','evaluation','save','load','load','load']


def test_legacy_failed_without_revision_retries_same_answer_after_formal_claim(thinking_api):
    c = thinking_api(); sid = generate(c); c.controls['failure'] = True
    assert post(c, 'submit-answer', session_id=sid, answer=ANSWER).json()['envelope']['status'] == 'evaluation_failed'
    record(c, sid)['metadata'].pop('session_revision')
    before = deepcopy(c.repo.state); c.repo.events.clear()
    r = post(c, 'read', session_id=sid)
    assert r.status_code == 200
    assert r.json() == expected('evaluation_failed', sid, ANSWER, reason='evaluation_provider_failed')
    assert c.repo.state == before and c.repo.events == ['load', 'load']
    c.controls['failure'] = False; c.repo.events.clear()
    r = post(c, 'retry-evaluation', session_id=sid)
    assert r.status_code == 200
    assert r.json() == expected('completed', sid, ANSWER, EVALUATION, revision=revision(c, sid))
    assert c.repo.events == ['load', 'load', 'save', 'evaluation', 'save']
    assert (len(c.qprompts), len(c.eprompts), c.repo.commits) == (1, 2, 5)


def test_legacy_submitted_without_revision_remains_readonly_until_confirmable(thinking_api, monkeypatch):
    c = thinking_api(); sid = leave_submitted(c, monkeypatch)
    record(c, sid)['metadata'].pop('session_revision')
    before = deepcopy(c.repo.state); c.repo.events.clear()
    r = post(c, 'read', session_id=sid)
    assert r.status_code == 200 and r.json() == expected('answer_submitted', sid, ANSWER)
    assert c.repo.events == ['load', 'load'] and c.repo.state == before
    c.repo.events.clear()
    r = post(c, 'retry-evaluation', session_id=sid, acknowledge_possible_duplicate_cost=True)
    assert r.status_code == 400 and r.json() == {'detail':'critical_thinking_recovery_confirmation_required'}
    assert c.repo.events == ['load', 'load'] and c.repo.state == before
    assert (len(c.qprompts), len(c.eprompts), c.repo.commits) == (1, 1, 2)
