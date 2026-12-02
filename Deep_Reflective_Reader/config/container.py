from dependency_injector import containers, providers
from config.learning_storage import build_learning_storage
from config.learning_runtime import open_learning_runtime
from section_tasks.learning_generation_policy import AllowValidGeneration

from bundle_provider import BundleProvider
from bundle_factory import BundleFactory
from context.document_context_builder import DocumentContextBuilder
from context.context_orchestrator import ContextOrchestrator
from context.coverage_oriented_context_builder import CoverageOrientedContextBuilder
from context.token_budget_manager import TokenBudgetManager
from doc_loaders.document_loader_factory import DocumentLoaderFactory
from document_preparation.document_preparation_pipeline import DocumentPreparationPipeline
from document_structure.enhanced_parse_trigger_evaluator import (
    EnhancedParseTriggerEvaluator,
)
from document_structure.document_structure_language_registry import (
    DocumentStructureLanguageRegistry,
)
from document_structure.structured_document_artifact_repository import (
    StructuredDocumentArtifactRepository,
)
from document_structure.heading_normalization.chinese_chapter_ocr_normalization_plugin import (
    ChineseChapterOcrNormalizationPlugin,
)
from document_structure.heading_normalization.common_heading_typography_normalization_plugin import (
    CommonHeadingTypographyNormalizationPlugin,
)
from document_structure.heading_normalization.heading_normalization_executor import (
    HeadingNormalizationExecutor,
)
from document_structure.heading_normalization.heading_normalization_plugin_factory import (
    HeadingNormalizationPluginFactory,
)
from document_structure.heading_normalization.heading_normalizer import HeadingNormalizer
from document_structure.llm_section_splitter import LLMSectionSplitter
from document_structure.section_splitter import CommonSectionSplitter
from document_structure.section_splitter_selector import SectionSplitterSelector
from document_structure.structured_document_builder import StructuredDocumentBuilder
from document_structure.structured_document_store import StructuredDocumentStore
from db.postgres_structured_document_artifact_repository import (
    PostgresStructuredDocumentArtifactRepository,
)
from db.postgres_structured_document_store import PostgresStructuredDocumentStore
from language.document_language_detector import DocumentLanguageDetector
from profile.document_profile_builder import DocumentProfileBuilder
from profile.document_profile_evidence_builder import DocumentProfileEvidenceBuilder
from profile.versioned_document_profile_store import VersionedDocumentProfileStore
from profile.post_structure_metadata_enricher import PostStructureMetadataEnricher
from retrieval.faiss_index_builder import FaissIndexBuilder
from retrieval.faiss_index_store import FaissIndexStore
from fingerprint_handler import FingerprintHandler
from retrieval.node_provider import NodeProvider
from embeddings.configured_embedder import ConfiguredEmbedder
from embeddings.embedding_similarity_service import EmbeddingSimilarityService
from llm.provider_registry import LLMProviderResolver
from config.llm_settings import LLMSettings
from config.llm_runtime import ConfiguredImageTranscriber, open_llm_provider
from prompts.prompt_assembler import PromptAssembler
from question.question_scope_keywords_provider import QuestionScopeKeywordsProvider
from question.question_scope_resolver import QuestionScopeResolver
from section_tasks.chapter_quiz_task_prompt_builder import (
    ChapterQuizTaskPromptBuilder,
)
from section_tasks.chapter_quiz_service import ChapterQuizService
from section_tasks.chapter_summary_service import ChapterSummaryService
from section_tasks.analysis_interaction_llm_generator import (
    AnalysisInteractionLLMGenerator,
)
from section_tasks.analysis_interaction_orchestrator import (
    AnalysisInteractionOrchestrator,
)
from section_tasks.analysis_interaction_service import AnalysisInteractionService
from section_tasks.summary_interaction_service import SummaryInteractionService
from section_tasks.translation_service import TranslationService
from app.translation_action import TranslationAction
from section_tasks.critical_thinking_llm_generator import (
    CriticalThinkingLLMGenerator,
)
from section_tasks.critical_thinking_session_service import (
    CriticalThinkingSessionService,
)
from section_tasks.quiz_interaction_llm_generator import QuizInteractionLLMGenerator
from section_tasks.quiz_interaction_orchestrator import QuizInteractionOrchestrator
from section_tasks.quiz_interaction_service import QuizInteractionService
from section_tasks.section_quiz_task_prompt_builder import (
    SectionQuizTaskPromptBuilder,
)
from section_tasks.section_task_context_builder import SectionTaskContextBuilder
from section_tasks.section_task_prompt_builder_factory import (
    SectionTaskPromptBuilderFactory,
)
from section_tasks.section_task_prompt_common import SectionTaskPromptCommon
from section_tasks.summary_task_prompt_builder import SummaryTaskPromptBuilder
from section_tasks.embedding_semantic_boundary_scorer import (
    EmbeddingSemanticBoundaryScorer,
)
from section_tasks.heuristic_task_unit_split_resolver import (
    HeuristicTaskUnitSplitResolver,
)
from section_tasks.llm_task_unit_split_resolver import LLMTaskUnitSplitResolver
from section_tasks.task_unit_split_mode import TaskUnitSplitMode
from section_tasks.task_unit_split_resolver_selector import (
    TaskUnitSplitResolverSelector,
)
from section_tasks.task_unit_resolver import TaskUnitResolver
from section_tasks.topic_guidance_registry import TopicGuidanceRegistry
from section_tasks.reading_interaction_artifact_store import (
    DocumentReadingInteractionArtifactStore,
)
from app.section_task_coordinator import SectionTaskCoordinator
from app.cleanup_runtime import build_cleanup_service
from question.standardized.question_standardizer import QuestionStandardizer
from config.faiss_storage_config import FaissStorageConfig
from llama_index.core.node_parser import SentenceSplitter
from evaluated_answer.question_relevance import QuestionRelevanceEvaluator
from config.app_DI_config import AppDIConfig
from session.session_manager import SessionManager

class ApplicationLookupContainer(containers.DeclarativeContainer):
    """Dependency-injection container that wires runtime providers and factories."""
    wiring_config = containers.WiringConfiguration()
    config = providers.Configuration()

    llm_settings = providers.Singleton(LLMSettings.from_environment)
    llm_resolver = providers.Singleton(
        LLMProviderResolver, settings=llm_settings, model=config.llm_model,
        target_max_output_tokens=config.target_max_output_tokens,
    )
    llm_provider = providers.Resource(open_llm_provider, resolver=llm_resolver)
    embedder = providers.Singleton(
        ConfiguredEmbedder, settings=llm_settings, model=config.embedding_model,
    )
    similarity_service = providers.Singleton(
        EmbeddingSimilarityService,
    )

    prompt_assembler = providers.Singleton(PromptAssembler)
    token_budget_manager = providers.Singleton(
        TokenBudgetManager,
        prompt_assembler=prompt_assembler,
    )
    document_context_builder = providers.Singleton(
        DocumentContextBuilder,
        token_budget_manager=token_budget_manager,
    )

    question_standardizer = providers.Singleton(
        QuestionStandardizer,
        llm_provider=llm_provider,
    )

    relevance_evaluator = providers.Singleton(
        QuestionRelevanceEvaluator,
    )

    document_language_detector = providers.Singleton(
        DocumentLanguageDetector,
        llm_provider=llm_provider,
    )

    document_structure_language_registry = providers.Singleton(
        DocumentStructureLanguageRegistry,
    )

    document_profile_evidence_builder = providers.Singleton(
        DocumentProfileEvidenceBuilder,
        structure_language_registry=document_structure_language_registry,
    )

    document_profile_builder = providers.Singleton(
        DocumentProfileBuilder,
        llm_provider=llm_provider,
        prompt_text_normalization=config.prompt_text_normalization,
        profile_prompt_policy=config.profile_prompt_policy,
        evidence_builder=document_profile_evidence_builder,
    )

    document_profile_store = providers.Singleton(
        VersionedDocumentProfileStore,
    )
    post_structure_metadata_enricher = providers.Singleton(
        PostStructureMetadataEnricher,
    )

    sentence_splitter = providers.Factory(
        SentenceSplitter,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    node_provider = providers.Factory(
        NodeProvider,
        parser=sentence_splitter,
        detector=document_language_detector,
    )

    faiss_index_builder = providers.Singleton(
        FaissIndexBuilder,
        embedder=embedder,
        llm_provider=llm_provider,
        target_max_input_tokens=config.target_max_input_tokens,
        target_max_output_tokens=config.target_max_output_tokens,
        target_max_context_tokens=config.target_max_context_tokens,
        input_budget_utilization_ratio=config.input_budget_utilization_ratio,
        context_budget_utilization_ratio=config.context_budget_utilization_ratio,
        batch_size=config.embedding_batch_size,
    )

    storage_config_factory = providers.Factory(
        FaissStorageConfig,
    )

    fingerprint_handler_factory = providers.Factory(
        FingerprintHandler,
        embedding_model=config.embedding_model,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    faiss_index_store = providers.Singleton(
        FaissIndexStore,
        embedder=embedder,
        llm_provider=llm_provider,
        target_max_input_tokens=config.target_max_input_tokens,
        target_max_output_tokens=config.target_max_output_tokens,
        target_max_context_tokens=config.target_max_context_tokens,
        input_budget_utilization_ratio=config.input_budget_utilization_ratio,
        context_budget_utilization_ratio=config.context_budget_utilization_ratio,
    )

    bundle_factory_provider = providers.Factory(
        BundleFactory,
        builder=faiss_index_builder,
        store=faiss_index_store,
        node_provider=node_provider,
        profile_builder=document_profile_builder,
        profile_store=document_profile_store,
        cache_capacity=config.bundle_cache_capacity,
    )

    image_transcriber = providers.Singleton(ConfiguredImageTranscriber, provider=llm_provider)

    document_loader_factory = providers.Singleton(
        DocumentLoaderFactory,
        vision_transcriber=image_transcriber,
    )

    common_heading_normalization_plugin = providers.Singleton(
        CommonHeadingTypographyNormalizationPlugin,
    )
    chinese_chapter_ocr_normalization_plugin = providers.Singleton(
        ChineseChapterOcrNormalizationPlugin,
    )
    heading_normalization_plugin_factory = providers.Singleton(
        HeadingNormalizationPluginFactory,
        common_plugin=common_heading_normalization_plugin,
        chinese_chapter_ocr_plugin=chinese_chapter_ocr_normalization_plugin,
    )
    heading_normalization_executor = providers.Singleton(
        HeadingNormalizationExecutor,
    )
    heading_normalizer = providers.Singleton(
        HeadingNormalizer,
        plugin_factory=heading_normalization_plugin_factory,
        executor=heading_normalization_executor,
    )

    common_section_splitter = providers.Singleton(
        CommonSectionSplitter,
        heading_normalizer=heading_normalizer,
        language_registry=document_structure_language_registry,
    )
    llm_section_splitter = providers.Singleton(
        LLMSectionSplitter,
        llm_provider=llm_provider,
        common_splitter=common_section_splitter,
        prompt_text_normalization=config.prompt_text_normalization,
        preview_policy=config.llm_section_preview_policy,
    )
    section_splitter_selector = providers.Singleton(
        SectionSplitterSelector,
        common_splitter=common_section_splitter,
        llm_splitter=llm_section_splitter,
    )

    structured_document_builder = providers.Singleton(
        StructuredDocumentBuilder,
        section_splitter=common_section_splitter,
        section_splitter_selector=section_splitter_selector,
    )

    file_structured_document_store = providers.Singleton(
        StructuredDocumentStore,
    )
    postgres_structured_document_store = providers.Singleton(
        PostgresStructuredDocumentStore,
        dsn=config.postgres_dsn,
        namespace=config.postgres_namespace,
    )
    structured_document_store = providers.Selector(
        config.structured_storage_backend,
        file=file_structured_document_store,
        postgres=postgres_structured_document_store,
    )
    file_structured_document_artifact_repository = providers.Singleton(
        StructuredDocumentArtifactRepository,
        store=structured_document_store,
    )
    postgres_structured_document_artifact_repository = providers.Singleton(
        PostgresStructuredDocumentArtifactRepository,
        store=postgres_structured_document_store,
    )
    raw_structured_document_artifact_repository = providers.Selector(
        config.structured_storage_backend,
        file=file_structured_document_artifact_repository,
        postgres=postgres_structured_document_artifact_repository,
    )
    learning_admission = providers.Singleton(AllowValidGeneration)
    learning_storage = providers.Singleton(
        build_learning_storage,
        backend=config.structured_storage_backend,
        documents=raw_structured_document_artifact_repository,
        policy=config.learning_runtime,
        dsn=config.postgres_dsn,
        namespace=config.postgres_namespace,
        admission=learning_admission,
    )
    structured_document_artifact_repository = learning_storage.provided.documents
    reading_preferences_repository = learning_storage.provided.preferences
    learning_repository = learning_storage.provided.learning
    document_profile_store.add_kwargs(repository=structured_document_artifact_repository)
    storage_config_factory.add_kwargs(
        identity_resolver=structured_document_artifact_repository.provided.resolve_document_name)
    learning_runtime = providers.Resource(
        open_learning_runtime,
        storage=learning_storage,
        documents=structured_document_artifact_repository,
        profile_store=document_profile_store,
        config_factory=storage_config_factory.provider,
        provider=llm_provider,
        policy=config.learning_runtime,
    )
    reading_preferences_service = learning_runtime.provided.preferences
    learning_service = learning_runtime.provided.service

    bundle_provider = providers.Singleton(
        BundleProvider,
        storage_config_factory=storage_config_factory.provider,
        fingerprint_handler_factory=fingerprint_handler_factory.provider,
        bundle_factory_provider=bundle_factory_provider.provider,
        loader_factory=document_loader_factory,
    )

    document_preparation_pipeline = providers.Singleton(
        DocumentPreparationPipeline,
        loader_factory=document_loader_factory,
        language_detector=document_language_detector,
        structured_document_builder=structured_document_builder,
        structured_document_store=structured_document_store,
        node_provider=node_provider,
        faiss_index_builder=faiss_index_builder,
        faiss_index_store=faiss_index_store,
        fingerprint_handler=fingerprint_handler_factory,
        profile_builder=document_profile_builder,
        profile_store=document_profile_store,
        bundle_provider=bundle_provider,
        post_structure_enricher=post_structure_metadata_enricher,
        cleanup_provider=llm_provider,
        identity_resolver=structured_document_artifact_repository.provided.resolve_document_name,
    )

    session_manager = providers.Singleton(
        SessionManager,
        session_recent_limit=config.session_recent_limit,
    )

    question_scope_keywords_provider = providers.Singleton(
        QuestionScopeKeywordsProvider,
    )

    question_scope_resolver = providers.Singleton(
        QuestionScopeResolver,
        keywords_provider=question_scope_keywords_provider,
        embedder=embedder,
        similarity_service=similarity_service,
        llm_provider=llm_provider,
        global_similarity_threshold=config.question_scope_global_similarity_threshold,
        llm_gray_zone_min_similarity=config.question_scope_llm_gray_zone_min_similarity,
        llm_gray_zone_max_similarity=config.question_scope_llm_gray_zone_max_similarity,
        llm_fallback_enabled=config.question_scope_llm_fallback_enabled,
        llm_summary_char_limit=config.question_scope_llm_summary_char_limit,
        local_anchor_similarity_threshold=config.question_scope_local_anchor_similarity_threshold,
    )

    global_coverage_context_builder = providers.Singleton(
        CoverageOrientedContextBuilder,
        nearby_chunk_distance=config.global_coverage_chunk_gap,
    )

    context_orchestrator = providers.Singleton(
        ContextOrchestrator,
        question_standardizer=question_standardizer,
        relevance_evaluator=relevance_evaluator,
        question_scope_resolver=question_scope_resolver,
        global_coverage_context_builder=global_coverage_context_builder,
        token_budget_manager=token_budget_manager,
        document_context_builder=document_context_builder,
        base_near_chunk_threshold=config.base_near_chunk_threshold,
        min_near_chunk_threshold=config.min_near_chunk_threshold,
        max_near_chunk_threshold=config.max_near_chunk_threshold,
        global_scope_min_top_k=config.global_scope_min_top_k,
        full_text_input_budget_utilization_ratio=config.full_text_input_budget_utilization_ratio,
        full_text_context_budget_utilization_ratio=config.full_text_context_budget_utilization_ratio,
    )
    section_task_context_builder = providers.Singleton(
        SectionTaskContextBuilder,
    )
    topic_guidance_registry = providers.Singleton(
        TopicGuidanceRegistry,
        embedder=embedder,
        similarity_service=similarity_service,
        semantic_match_enabled=config.section_task_topic_semantic_match_enabled,
        semantic_similarity_threshold=config.section_task_topic_semantic_similarity_threshold,
    )
    section_task_prompt_common = providers.Singleton(
        SectionTaskPromptCommon,
        topic_guidance_registry=topic_guidance_registry,
    )
    summary_task_prompt_builder = providers.Singleton(
        SummaryTaskPromptBuilder,
        common=section_task_prompt_common,
    )
    section_quiz_task_prompt_builder = providers.Singleton(
        SectionQuizTaskPromptBuilder,
        common=section_task_prompt_common,
    )
    chapter_quiz_task_prompt_builder = providers.Singleton(
        ChapterQuizTaskPromptBuilder,
        common=section_task_prompt_common,
    )
    section_task_prompt_builder_factory = providers.Singleton(
        SectionTaskPromptBuilderFactory,
        summary_builder=summary_task_prompt_builder,
        section_quiz_builder=section_quiz_task_prompt_builder,
        chapter_quiz_builder=chapter_quiz_task_prompt_builder,
    )
    embedding_semantic_boundary_scorer = providers.Singleton(
        EmbeddingSemanticBoundaryScorer,
        embedder_factory=embedder.provider,
        similarity_service=similarity_service,
        boundary_window_chars=config.task_unit_semantic_boundary_window_chars,
        context_window_chars=config.task_unit_semantic_context_window_chars,
        score_weight=config.task_unit_semantic_score_weight,
        embedding_batch_size=config.task_unit_semantic_embedding_batch_size,
        embedding_cache_size=config.task_unit_semantic_embedding_cache_size,
    )
    semantic_safe_task_unit_split_resolver = providers.Singleton(
        HeuristicTaskUnitSplitResolver,
        split_mode=TaskUnitSplitMode.SEMANTIC_SAFE,
        semantic_boundary_scorer=embedding_semantic_boundary_scorer,
        semantic_top_k_candidates=config.task_unit_semantic_top_k_candidates,
        semantic_max_scoring_per_window=config.task_unit_semantic_max_scoring_per_window,
        semantic_max_scoring_per_section=config.task_unit_semantic_max_scoring_per_section,
        semantic_scoring_debug_log=config.task_unit_semantic_scoring_debug_log,
    )
    progressive_task_unit_split_resolver = providers.Singleton(
        HeuristicTaskUnitSplitResolver,
        split_mode=TaskUnitSplitMode.PROGRESSIVE,
        semantic_boundary_scorer=embedding_semantic_boundary_scorer,
        semantic_top_k_candidates=config.task_unit_semantic_top_k_candidates,
        semantic_max_scoring_per_window=config.task_unit_semantic_max_scoring_per_window,
        semantic_max_scoring_per_section=config.task_unit_semantic_max_scoring_per_section,
        semantic_scoring_debug_log=config.task_unit_semantic_scoring_debug_log,
    )
    llm_task_unit_split_resolver = providers.Singleton(
        LLMTaskUnitSplitResolver,
        llm_provider=llm_provider,
        heuristic_fallback_resolver=semantic_safe_task_unit_split_resolver,
    )
    task_unit_split_resolver_selector = providers.Singleton(
        TaskUnitSplitResolverSelector,
        semantic_safe_resolver=semantic_safe_task_unit_split_resolver,
        progressive_resolver=progressive_task_unit_split_resolver,
        llm_resolver=llm_task_unit_split_resolver,
    )
    task_unit_resolver = providers.Singleton(
        TaskUnitResolver,
        task_unit_min_chars=config.task_unit_min_chars,
        task_unit_max_chars=config.task_unit_max_chars,
        split_resolver_selector=task_unit_split_resolver_selector,
        split_mode=config.task_unit_split_mode,
    )

    chapter_summary_service = providers.Singleton(
        ChapterSummaryService,
        llm_provider=llm_provider,
        context_builder=section_task_context_builder,
        prompt_builder_factory=section_task_prompt_builder_factory,
        task_unit_resolver=task_unit_resolver,
    )
    chapter_quiz_service = providers.Singleton(
        ChapterQuizService,
        llm_provider=llm_provider,
        context_builder=section_task_context_builder,
        prompt_builder_factory=section_task_prompt_builder_factory,
        task_unit_resolver=task_unit_resolver,
        quiz_min_section_chars=config.quiz_min_section_chars,
    )
    analysis_interaction_generator = providers.Singleton(
        AnalysisInteractionLLMGenerator,
        llm_provider=llm_provider,
    )
    summary_interaction_service = providers.Singleton(
        SummaryInteractionService,
        repository=structured_document_artifact_repository,
        llm_provider=llm_provider,
    )
    translation_service = providers.Singleton(TranslationService, llm_provider=llm_provider)
    translation_action = providers.Singleton(
        TranslationAction,
        repository=structured_document_artifact_repository,
        profile_store=document_profile_store,
        shared_translation_factory=learning_service.provider,
    )
    reading_interaction_artifact_store = providers.Singleton(
        DocumentReadingInteractionArtifactStore,
        document_artifact_repository=structured_document_artifact_repository,
    )
    analysis_interaction_service = providers.Singleton(
        AnalysisInteractionService,
        generator=analysis_interaction_generator,
    )
    analysis_interaction_orchestrator = providers.Singleton(
        AnalysisInteractionOrchestrator,
        service=analysis_interaction_service,
        artifact_store=reading_interaction_artifact_store,
    )
    quiz_interaction_generator = providers.Singleton(
        QuizInteractionLLMGenerator,
        llm_provider=llm_provider,
    )
    quiz_interaction_service = providers.Singleton(
        QuizInteractionService,
        generator=quiz_interaction_generator,
    )
    quiz_interaction_orchestrator = providers.Singleton(
        QuizInteractionOrchestrator,
        service=quiz_interaction_service,
        artifact_store=reading_interaction_artifact_store,
    )
    critical_thinking_interaction_generator = providers.Singleton(
        CriticalThinkingLLMGenerator,
        llm_provider=llm_provider,
    )
    critical_thinking_session_service = providers.Singleton(
        CriticalThinkingSessionService,
        question_generator=critical_thinking_interaction_generator.provided.generate_question,
        evaluation_generator=critical_thinking_interaction_generator.provided.evaluate_answer,
    )
    enhanced_parse_trigger_evaluator = providers.Singleton(
        EnhancedParseTriggerEvaluator,
        min_section_count=config.enhanced_parse_min_section_count,
        max_section_count=config.enhanced_parse_max_section_count,
        min_title_coverage=config.enhanced_parse_min_title_coverage,
        min_sections_for_ratio_signal=config.enhanced_parse_min_sections_for_ratio_signal,
        min_units_for_ratio_signal=config.enhanced_parse_min_units_for_ratio_signal,
        max_affected_section_ratio=config.enhanced_parse_max_affected_section_ratio,
        max_fallback_task_unit_ratio=config.enhanced_parse_max_fallback_task_unit_ratio,
        min_avg_chars_per_section=config.enhanced_parse_min_avg_chars_per_section,
        max_avg_chars_per_section=config.enhanced_parse_max_avg_chars_per_section,
        min_raw_chars_for_structure_density_signal=(
            config.enhanced_parse_min_raw_chars_for_structure_density_signal
        ),
        recommend_score_threshold=config.enhanced_parse_recommend_score_threshold,
    )
    section_task_coordinator = providers.Singleton(
        SectionTaskCoordinator,
        document_preparation_pipeline=document_preparation_pipeline,
        document_artifact_repository=structured_document_artifact_repository,
        document_profile_store=document_profile_store,
        chapter_summary_service=chapter_summary_service,
        chapter_quiz_service=chapter_quiz_service,
        task_unit_resolver=task_unit_resolver,
        enhanced_parse_trigger_evaluator=enhanced_parse_trigger_evaluator,
        semantic_top_k_candidates_max=config.task_unit_semantic_top_k_candidates_max,
        analysis_interaction_orchestrator=analysis_interaction_orchestrator,
        quiz_interaction_orchestrator=quiz_interaction_orchestrator,
        critical_thinking_session_service=critical_thinking_session_service,
        critical_thinking_session_store=reading_interaction_artifact_store,
        summary_interaction_service=summary_interaction_service,
    )

    smart_cleanup_service = providers.Singleton(
        build_cleanup_service,
        namespace=config.postgres_namespace,
        coordinator=section_task_coordinator,
        provider=llm_provider,
    )

    @classmethod
    def build(cls, app_config: AppDIConfig) -> "ApplicationLookupContainer":
        """Build and configure application DI container.

Args:
    app_config: App config.

Returns:
    Container instance wired with values from ``app_config``."""
        container = cls()
        container.config.from_dict(app_config.to_container_config_dict())
        container.llm_settings()  # Capture required two-field snapshot without creating SDKs.
        return container
