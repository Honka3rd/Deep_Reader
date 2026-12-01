"""Real detector/split decisions, controlled external transport; no preparation writes."""
from unittest.mock import Mock
import json
import httpx
import pytest
from openai import OpenAI, APITimeoutError
from language.document_language_detector import DocumentLanguageDetector
from llm.openai_llm_provider import OpenAILLMProvider
import llm.openai_llm_provider as provider_module
from section_tasks.embedding_semantic_boundary_scorer import EmbeddingSemanticBoundaryScorer
from section_tasks.heuristic_task_unit_split_resolver import HeuristicTaskUnitSplitResolver


def test_detector_uses_single_attempt_transport_without_changing_ordinary_policy(monkeypatch):
    provider = OpenAILLMProvider(Mock(get=lambda: 'test-not-a-real-key'))
    ordinary_retries = provider.llm.max_retries
    attempts, clients = [], []
    def transport(request):
        attempts.append(json.loads(request.content))
        raise httpx.ReadTimeout('private-diagnostic', request=request)
    def client(**kwargs):
        assert kwargs['max_retries'] == 0
        assert kwargs['timeout'] == provider.llm.timeout
        result = OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        clients.append(result)
        return result
    monkeypatch.setattr(provider_module, 'OpenAIClient', client)
    monkeypatch.setattr(type(provider.llm), 'complete', lambda *a, **kw: pytest.fail('ordinary retrying completion must not serve detector'))
    with pytest.raises(APITimeoutError):
        DocumentLanguageDetector(provider).detect('A small English source.')
    assert len(attempts) == 1
    assert attempts[0]['model'] == 'gpt-4.1-mini'
    assert attempts[0]['max_output_tokens'] == provider.get_default_output_budget()
    assert len(clients) == 1 and clients[0].is_closed()
    assert provider.llm.max_retries == ordinary_retries


class FixedScorer:
    def __init__(self, scores=None):
        self.calls = []
        self.scores = scores or {}
    def score_bounds(self):
        return (-1.0, 3.0)
    def score_boundaries(self, *, text, boundary_indices):
        self.calls.append(tuple(boundary_indices))
        return {i: self.scores.get(i, 0.0) for i in boundary_indices}


def cut(resolver, text, ideal, lower, upper, context=None):
    context = context or resolver._build_semantic_context(section_id='section-1')
    result = resolver._find_best_cut_index(text=text, lower_bound=lower, upper_bound=upper,
        ideal_cut=ideal, section_id='section-1', language_code='en', semantic_context=context,
        semantic_top_k_candidates=3)
    return result, context


def test_unambiguous_sentence_does_not_dispatch_optional_embeddings():
    scorer = FixedScorer()
    resolver = HeuristicTaskUnitSplitResolver(split_mode='progressive', semantic_boundary_scorer=scorer)
    text = 'x' * 99 + '. ' + 'y' * 100
    actual, context = cut(resolver, text, 100, 80, 120)
    assert actual == 101  # Formal terminal normalization includes the following space.
    assert scorer.calls == []
    # Original candidate allowance must still be consumed, not reassigned later.
    assert context.remaining_section_budget == 11


def test_embedding_batch_failure_does_not_fan_out_to_individual_calls():
    embedder = Mock(spec_set=['get_text_embedding_batch', 'get_text_embedding'])
    embedder.get_text_embedding_batch.side_effect = ConnectionError('private-batch-error')
    embedder.get_text_embedding.side_effect = AssertionError('unexpected per-snippet retry')
    scorer = EmbeddingSemanticBoundaryScorer(embedder=embedder)
    with pytest.raises(ConnectionError, match='private-batch-error'):
        scorer.score_boundaries(text='a' * 800 + 'b' * 800, boundary_indices=[800])
    embedder.get_text_embedding_batch.assert_called_once()
    embedder.get_text_embedding.assert_not_called()


def test_optional_batch_failure_preserves_formal_heuristic_split():
    embedder = Mock(spec_set=['get_text_embedding_batch', 'get_text_embedding'])
    embedder.get_text_embedding_batch.side_effect = ConnectionError('private-batch-error')
    embedder.get_text_embedding.side_effect = AssertionError('unexpected per-snippet retry')
    resolver = HeuristicTaskUnitSplitResolver(
        split_mode='progressive',
        semantic_boundary_scorer=EmbeddingSemanticBoundaryScorer(embedder=embedder),
    )
    text = 'a' * 99 + '. ' + 'b' * 15 + '. ' + 'c' * 100
    actual, _ = cut(resolver, text, 110, 90, 125)
    assert actual == 118
    embedder.get_text_embedding_batch.assert_called_once()
    embedder.get_text_embedding.assert_not_called()


@pytest.mark.parametrize('model', ['gpt-4.1-mini', 'gpt-4o-mini'])
def test_detector_single_transport_retains_valid_language_for_both_api_modes(monkeypatch, model):
    provider = OpenAILLMProvider(Mock(get=lambda: 'test-key'), model=model)
    calls, clients = [], []
    def transport(request):
        calls.append(json.loads(request.content))
        if model == 'gpt-4.1-mini':
            payload = {'id': 'resp-fixed', 'created_at': 1, 'model': model, 'object': 'response',
                'status': 'completed', 'error': None, 'incomplete_details': None,
                'output': [{'id': 'msg-fixed', 'type': 'message', 'role': 'assistant', 'status': 'completed',
                            'content': [{'type': 'output_text', 'text': 'EN.', 'annotations': []}]}]}
        else:
            payload = {'id': 'chatcmpl-fixed', 'created': 1, 'object': 'chat.completion', 'model': model,
                       'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'EN.'}}]}
        return httpx.Response(200, json=payload)
    def client(**kwargs):
        assert kwargs['max_retries'] == 0
        actual = OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        clients.append(actual)
        return actual
    monkeypatch.setattr(provider_module, 'OpenAIClient', client)
    assert DocumentLanguageDetector(provider).detect('English, 中文 and accents é.') == 'en'
    assert len(calls) == 1 and clients[0].is_closed()


@pytest.mark.parametrize('reply', ['unknown', '', '...', {'private': 'not-language'}, None])
def test_single_attempt_unknown_is_not_invented_language(reply):
    from llm.llm_provider import LLMProvider
    class MemoryProvider(LLMProvider):
        def __init__(self): self.calls = 0
        def get_model_capabilities(self): raise AssertionError('not used')
        def complete_text(self, prompt):
            self.calls += 1
            return reply
    provider = MemoryProvider()
    assert DocumentLanguageDetector(provider).detect('Small source') is None
    assert provider.calls == 1


@pytest.mark.parametrize('winner_score,other_score', [(-1, 3), (3, -1), (0, 0)])
def test_proven_score_gap_preserves_original_winner_and_budget(winner_score, other_score):
    from section_tasks.heuristic_task_unit_split_resolver import BoundaryKind
    scorer = FixedScorer({100: winner_score, 160: other_score})
    resolver = HeuristicTaskUnitSplitResolver(split_mode='progressive', semantic_boundary_scorer=scorer)
    context = resolver._build_semantic_context(section_id='section-1')
    result = resolver._score_semantic_top_candidates(text='source', candidate_indices=[100, 160],
        heuristic_scores={100: 3.0, 160: -4.5},
        boundary_kind_by_index={100: BoundaryKind.SENTENCE_END, 160: BoundaryKind.SENTENCE_END},
        ideal_cut=100, semantic_context=context, semantic_top_k_candidates=3)
    assert result == {} and scorer.calls == []
    assert context.remaining_section_budget == 10
    assert 3.0 + winner_score > -4.5 + other_score


def test_ambiguous_score_and_exact_bound_tie_still_dispatch():
    from section_tasks.heuristic_task_unit_split_resolver import BoundaryKind
    for gap in (1.0, 4.0):
        scorer = FixedScorer({100: -1.0, 108: 3.0})
        resolver = HeuristicTaskUnitSplitResolver(split_mode='progressive', semantic_boundary_scorer=scorer)
        result = resolver._score_semantic_top_candidates(text='source', candidate_indices=[100, 108],
            heuristic_scores={100: 3.0, 108: 3.0-gap},
            boundary_kind_by_index={100: BoundaryKind.SENTENCE_END, 108: BoundaryKind.SENTENCE_END},
            ideal_cut=100, semantic_context=resolver._build_semantic_context(section_id='section-1'),
            semantic_top_k_candidates=3)
        assert result == {100: -1.0, 108: 3.0}
        assert scorer.calls == [(100, 108)]


@pytest.mark.parametrize('weight,expected', [(1, (-1, 3)), (-2, (-6, 2)), (0, (0, 0))])
def test_formal_embedding_score_bounds(weight, expected):
    assert EmbeddingSemanticBoundaryScorer(score_weight=weight).score_bounds() == expected


def test_malformed_embedding_batch_cannot_trigger_hidden_single_requests():
    embedder = Mock(spec_set=['get_text_embedding_batch', 'get_text_embedding'])
    embedder.get_text_embedding_batch.return_value = []
    scorer = EmbeddingSemanticBoundaryScorer(embedder=embedder)
    with pytest.raises(ValueError, match='^invalid_embedding_batch_length$'):
        scorer.score_boundaries(text='a'*800 + 'b'*800, boundary_indices=[800])
    embedder.get_text_embedding.assert_not_called()


def test_real_split_preserves_all_units_against_unpruned_path():
    from document_structure.structured_document import StructuredSection
    class Unpruned(HeuristicTaskUnitSplitResolver):
        def _semantic_winner_is_fixed(self, **kwargs): return False
    text = '\n\n'.join(('長い文章 中文 🌊. ' + 'A full sentence with accents é. ' * 17) for _ in range(12))
    section = StructuredSection.from_dict(dict(section_id='sec-1', section_index=0, title='Original',
        level=2, content=text, char_start=0, char_end=len(text), parent_chapter_id='chapter-1'))
    before = section.to_dict()
    original, optimized = FixedScorer(), FixedScorer()
    kwargs = dict(section=section, section_index=0, task_unit_min_chars=150,
                  task_unit_max_chars=450, language_code='en')
    expected = Unpruned(split_mode='progressive', semantic_boundary_scorer=original,
                        semantic_scoring_debug_log=False).split_section(**kwargs)
    actual = HeuristicTaskUnitSplitResolver(split_mode='progressive', semantic_boundary_scorer=optimized,
                        semantic_scoring_debug_log=False).split_section(**kwargs)
    assert [unit.to_dict() for unit in actual] == [unit.to_dict() for unit in expected]
    assert len(actual) > 1
    assert all(unit.source_section_ids == ['sec-1'] for unit in actual)
    assert section.to_dict() == before
    assert len(optimized.calls) <= len(original.calls)
