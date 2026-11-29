"""Public exports, resolved on demand; leaf imports need no model or storage runtime."""
from importlib import import_module

_EXPORTS = {'ChapterQuizTaskPromptBuilder': ('section_tasks.chapter_quiz_task_prompt_builder',
                                  'ChapterQuizTaskPromptBuilder'),
 'AbstractTaskUnitSplitResolver': ('section_tasks.abstract_task_unit_split_resolver',
                                   'AbstractTaskUnitSplitResolver'),
 'ChapterSummaryService': ('section_tasks.chapter_summary_service', 'ChapterSummaryService'),
 'ChapterQuizService': ('section_tasks.chapter_quiz_service', 'ChapterQuizService'),
 'DocumentTaskLayout': ('section_tasks.document_task_layout', 'DocumentTaskLayout'),
 'DocumentTaskLayoutSectionDTO': ('section_tasks.document_task_layout',
                                  'DocumentTaskLayoutSectionDTO'),
 'EnhancedParseRecommendationDTO': ('section_tasks.document_task_layout',
                                    'EnhancedParseRecommendationDTO'),
 'SectionTaskMode': ('section_tasks.document_task_layout', 'SectionTaskMode'),
 'TaskUnitDTO': ('section_tasks.document_task_layout', 'TaskUnitDTO'),
 'QuizQuestion': ('section_tasks.quiz_question', 'QuizQuestion'),
 'ReparseDocumentStructureResult': ('section_tasks.reparse_document_structure_result',
                                    'ReparseDocumentStructureResult'),
 'HeuristicTaskUnitSplitResolver': ('section_tasks.heuristic_task_unit_split_resolver',
                                    'HeuristicTaskUnitSplitResolver'),
 'LLMTaskUnitSplitResolver': ('section_tasks.llm_task_unit_split_resolver',
                              'LLMTaskUnitSplitResolver'),
 'SectionQuizTaskPromptBuilder': ('section_tasks.section_quiz_task_prompt_builder',
                                  'SectionQuizTaskPromptBuilder'),
 'TaskUnit': ('section_tasks.task_unit', 'TaskUnit'),
 'TaskUnitSplitMode': ('section_tasks.task_unit_split_mode', 'TaskUnitSplitMode'),
 'TaskUnitBoundaryMatchMode': ('section_tasks.task_unit_split_plan', 'TaskUnitBoundaryMatchMode'),
 'TaskUnitSplitParserMode': ('section_tasks.task_unit_split_plan', 'TaskUnitSplitParserMode'),
 'TaskUnitSplitBoundaryInstruction': ('section_tasks.task_unit_split_plan',
                                      'TaskUnitSplitBoundaryInstruction'),
 'TaskUnitSplitPlan': ('section_tasks.task_unit_split_plan', 'TaskUnitSplitPlan'),
 'TaskUnitSplitResolverSelector': ('section_tasks.task_unit_split_resolver_selector',
                                   'TaskUnitSplitResolverSelector'),
 'TaskUnitResolver': ('section_tasks.task_unit_resolver', 'TaskUnitResolver'),
 'TopicGuidanceRegistry': ('section_tasks.topic_guidance_registry', 'TopicGuidanceRegistry'),
 'TopicGuidanceRule': ('section_tasks.topic_guidance_registry', 'TopicGuidanceRule'),
 'AbstractResult': ('shared.abstract_result', 'AbstractResult'),
 'AbstractTaskPromptBuilder': ('section_tasks.abstract_task_prompt_builder',
                               'AbstractTaskPromptBuilder'),
 'EmbeddingSemanticBoundaryScorer': ('section_tasks.embedding_semantic_boundary_scorer',
                                     'EmbeddingSemanticBoundaryScorer'),
 'SectionTaskPromptBuilderFactory': ('section_tasks.section_task_prompt_builder_factory',
                                     'SectionTaskPromptBuilderFactory'),
 'SectionTaskType': ('section_tasks.section_task_prompt_builder_factory', 'SectionTaskType'),
 'SectionTaskPromptCommon': ('section_tasks.section_task_prompt_common', 'SectionTaskPromptCommon'),
 'SectionTaskContext': ('section_tasks.section_task_context_builder', 'SectionTaskContext'),
 'SectionTaskContextBuilder': ('section_tasks.section_task_context_builder',
                               'SectionTaskContextBuilder'),
 'SectionTaskContextReason': ('section_tasks.section_task_context_builder',
                              'SectionTaskContextReason'),
 'SectionTaskResult': ('section_tasks.section_task_result', 'SectionTaskResult'),
 'SummaryTaskPromptBuilder': ('section_tasks.summary_task_prompt_builder',
                              'SummaryTaskPromptBuilder')}
_OPTIONAL = set()
__all__ = ['ChapterSummaryService',
 'ChapterQuizService',
 'DocumentTaskLayout',
 'DocumentTaskLayoutSectionDTO',
 'EnhancedParseRecommendationDTO',
 'SectionTaskMode',
 'TaskUnitDTO',
 'AbstractResult',
 'AbstractTaskUnitSplitResolver',
 'AbstractTaskPromptBuilder',
 'EmbeddingSemanticBoundaryScorer',
 'SectionTaskPromptBuilderFactory',
 'SectionTaskPromptCommon',
 'SectionTaskType',
 'SummaryTaskPromptBuilder',
 'SectionQuizTaskPromptBuilder',
 'ChapterQuizTaskPromptBuilder',
 'QuizQuestion',
 'ReparseDocumentStructureResult',
 'TaskUnitSplitMode',
 'TaskUnitBoundaryMatchMode',
 'TaskUnitSplitParserMode',
 'TaskUnitSplitBoundaryInstruction',
 'TaskUnitSplitPlan',
 'HeuristicTaskUnitSplitResolver',
 'LLMTaskUnitSplitResolver',
 'TaskUnitSplitResolverSelector',
 'TaskUnit',
 'TaskUnitResolver',
 'TopicGuidanceRegistry',
 'TopicGuidanceRule',
 'SectionTaskContext',
 'SectionTaskContextBuilder',
 'SectionTaskContextReason',
 'SectionTaskResult']


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    try:
        value = getattr(import_module(module), attribute)
    except ModuleNotFoundError:
        if name not in _OPTIONAL:
            raise
        value = None
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
