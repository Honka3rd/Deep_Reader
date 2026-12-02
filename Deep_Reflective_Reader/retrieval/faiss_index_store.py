from functools import cached_property
import json
from typing import Dict
import os

import faiss

from embeddings.embedder import Embedder
from retrieval.faiss_index_bundle import FaissIndexBundle
from retrieval.node_record import NodeRecord
from config.faiss_storage_config import FaissStorageConfig
from llm.llm_provider import LLMProvider
from llm.llm_model_capabilities import LLMModelCapabilities
from config.token_budget_resolver import EffectiveTokenBudgets, resolve_effective_token_budgets

class FaissIndexStore:
    """Save/load FAISS index artifacts and serialized node records."""
    embedder: Embedder
    llm_provider: LLMProvider
    model_capabilities: LLMModelCapabilities | None
    token_budgets: EffectiveTokenBudgets

    def __init__(
            self,
            embedder: Embedder,
            llm_provider: LLMProvider,
            *,
            target_max_input_tokens: int,
            target_max_output_tokens: int,
            target_max_context_tokens: int,
            input_budget_utilization_ratio: float,
            context_budget_utilization_ratio: float,
    ) -> None:
        """Initialize object state and injected dependencies.

Args:
    embedder: Embedder.
    llm_provider: Llm provider.
    target_max_input_tokens: App input-token target before model-capability clamp.
    target_max_output_tokens: App output-token target before model-capability clamp.
    target_max_context_tokens: App context-token target for retrieval context size.
    input_budget_utilization_ratio: Safe utilization ratio for model input capacity.
    context_budget_utilization_ratio: Safe utilization ratio for effective input -> context."""
        self.embedder = embedder
        self.llm_provider = llm_provider
        self._budget_options = {
            "target_max_input_tokens": target_max_input_tokens,
            "target_max_output_tokens": target_max_output_tokens,
            "target_max_context_tokens": target_max_context_tokens,
            "input_budget_utilization_ratio": input_budget_utilization_ratio,
            "context_budget_utilization_ratio": context_budget_utilization_ratio,
        }

    @cached_property
    def _budget_snapshot(self):
        capabilities: LLMModelCapabilities | None
        try:
            capabilities = self.llm_provider.get_model_capabilities()
        except Exception as e:
            print(
                "Warn:TokenBudget#store: failed to read model capabilities, "
                f"using fallback policy. error={e}"
            )
            capabilities = None

        budgets = resolve_effective_token_budgets(
            capabilities=capabilities,
            target_max_input_tokens=self._budget_options["target_max_input_tokens"],
            target_max_output_tokens=self._budget_options["target_max_output_tokens"],
            target_max_context_tokens=self._budget_options["target_max_context_tokens"],
            input_budget_utilization_ratio=self._budget_options["input_budget_utilization_ratio"],
            context_budget_utilization_ratio=self._budget_options["context_budget_utilization_ratio"],
            declared_output_tokens=getattr(self.llm_provider, "get_default_output_budget", lambda: None)(),
        )
        print(
            "TokenBudget#store:",
            f"model_capability=model={budgets.capability_model_name},"
            f"endpoint={budgets.capability_endpoint_kind},"
            f"max_input={budgets.capability_max_input_tokens},"
            f"context_window={budgets.capability_context_window_tokens},"
            f"max_output={budgets.capability_max_output_tokens}",
            f"utilization_ratios=input={budgets.input_budget_utilization_ratio},"
            f"context={budgets.context_budget_utilization_ratio}",
            f"effective_input_budget={budgets.effective_input_budget}",
            f"effective_output_budget={budgets.effective_output_budget}",
            f"effective_context_budget={budgets.effective_context_budget}",
            f"fallback_used={budgets.fallback_used}",
        )
        return capabilities, budgets

    @property
    def model_capabilities(self):
        return self._budget_snapshot[0]

    @property
    def token_budgets(self):
        return self._budget_snapshot[1]

    @staticmethod
    def save(
            bundle: FaissIndexBundle,
            config: FaissStorageConfig
    ) -> None:
        """Persist artifact/data to storage.

Args:
    bundle: Active FaissIndexBundle used for lookup and metadata access.
    config: FaissStorageConfig describing filesystem artifact paths."""
        config.base_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(bundle.faiss_index, config.get_raw_index_path())

        payload: dict = {
            "dimension": bundle.dimension,
            "document_language": bundle.document_language,
            "records": {
                str(node_id): {
                    "node_id": record.node_id(),
                    "node_key": record.node_key(),
                    "text": record.text(),
                    "source": record.source(),
                    "chapter": record.chapter(),
                    "position": record.position(),
                    "chunk_index": record.chunk_index(),
                    "char_start": record.char_start(),
                    "char_end": record.char_end(),
                    "prev_node_id": record.prev_node_id(),
                    "next_node_id": record.next_node_id(),
                }
                for node_id, record in bundle.id_to_record.items()
            }
        }

        with open(config.get_raw_records_path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load(
        self,
        config: FaissStorageConfig
    ) -> FaissIndexBundle:
        """Load persisted artifact and return parsed object/data.

Args:
    config: FaissStorageConfig describing filesystem artifact paths.

Returns:
    Reconstructed ``FaissIndexBundle`` loaded from persisted files."""
        from retrieval.index_publication import readable
        with readable(config) as active:
            return self._load_files(active)

    def load_validated(self, config, text, fingerprint):
        """Read all three committed artifacts under one lock; never rebuild."""
        from retrieval.index_publication import readable
        with readable(config) as active:
            if (not active.exists() or not self.has_position_metadata(active)
                    or not fingerprint.matches(text, active.get_raw_meta_path())):
                raise ValueError("index_not_ready:explicit_prepare_required")
            bundle = self._load_files(active)
            for record in bundle.id_to_record.values():
                start, end = record.char_start(), record.char_end()
                if (type(start) is not int or type(end) is not int
                        or not 0 <= start < end <= len(text)
                        or type(record.chunk_index()) is not int
                        or record.chunk_index() < 0
                        or not record.text()
                        or text[start:end].strip() != record.text()):
                    raise ValueError("index_not_ready:explicit_prepare_required")
            return bundle

    def publish(self, bundle, config, *, text, fingerprint, verify_source):
        from retrieval.index_publication import publish
        publish(self, bundle, config, text=text, fingerprint=fingerprint,
                verify_source=verify_source)

    def recover(self, config):
        from retrieval.index_publication import recover
        recover(config)

    @staticmethod
    def _unique_json_object(pairs):
        """Do not let JSON decoding silently collapse duplicate record keys."""
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("index_not_ready:explicit_prepare_required:index_records_mismatch")
            result[key] = value
        return result

    @staticmethod
    def _validate_record_ids(index, records):
        """Validate physical-to-record identity before constructing the ID map.

        The builder persists IndexIDMap IDs, not implicit row ordinals. These
        may be non-contiguous, but each physical ID must own exactly one row.
        """
        error = "index_not_ready:explicit_prepare_required:index_records_mismatch"
        if not isinstance(index, faiss.IndexIDMap) or not isinstance(records, dict):
            raise ValueError(error)
        physical_ids = faiss.vector_to_array(index.id_map).tolist()
        if len(physical_ids) != index.ntotal or len(set(physical_ids)) != len(physical_ids):
            raise ValueError(error)
        record_ids = set()
        for key, record in records.items():
            if not isinstance(record, dict) or type(record.get("node_id")) is not int:
                raise ValueError(error)
            node_id = record["node_id"]
            # Canonical decimal keys prevent aliases such as '01' or '+1'
            # from collapsing when converted to the runtime integer map.
            if key != str(node_id) or node_id in record_ids:
                raise ValueError(error)
            record_ids.add(node_id)
        if set(physical_ids) != record_ids:
            raise ValueError(error)

    def _load_files(self, config):
        loaded_index = faiss.read_index(config.get_raw_index_path())

        with open(config.get_raw_records_path(), "r", encoding="utf-8") as f:
            payload: dict = json.load(f, object_pairs_hook=self._unique_json_object)

        self._validate_record_ids(loaded_index, payload["records"])
        id_to_record: Dict[int, NodeRecord] = {
            int(node_id): NodeRecord.from_persisted_dict(record_dict)
            for node_id, record_dict in payload["records"].items()
        }
        if loaded_index.ntotal != len(id_to_record) or loaded_index.d != payload["dimension"]:
            raise ValueError("index_records_mismatch")
        return FaissIndexBundle(
            faiss_index=loaded_index,
            embedder=self.embedder,
            model_capabilities=self.model_capabilities,
            id_to_record=id_to_record,
            dimension=payload["dimension"],
            document_language=payload["document_language"],
            max_context_tokens=self.token_budgets.effective_context_budget,
            max_prompt_tokens=self.token_budgets.effective_input_budget,
            reserved_output_tokens=self.token_budgets.effective_output_budget,
        )

    @staticmethod
    def clear(
            config: FaissStorageConfig
    ) -> None:
        """Remove persisted artifacts for clean rebuild.

Args:
    config: FaissStorageConfig describing filesystem artifact paths."""
        index_path = config.get_raw_index_path()
        if os.path.exists(index_path):
            os.remove(index_path)
        records_path = config.get_raw_records_path()
        if os.path.exists(records_path):
            os.remove(records_path)

        print("FaissIndexStore#clear: index and records removed.")

    @staticmethod
    def has_position_metadata(config: FaissStorageConfig) -> bool:
        """Check whether persisted records include required positional fields.

Args:
    config: FaissStorageConfig describing filesystem artifact paths.

Returns:
    ``True`` when required positional fields exist in stored records."""
        records_path = config.get_raw_records_path()
        if not os.path.exists(records_path):
            return False

        try:
            with open(records_path, "r", encoding="utf-8") as f:
                payload: dict = json.load(f)

            records = payload.get("records")
            if not isinstance(records, dict) or not records:
                return False

            required_fields = {
                "chunk_index",
                "char_start",
                "char_end",
                "prev_node_id",
                "next_node_id",
            }
            return all(isinstance(record, dict) and required_fields.issubset(record)
                       for record in records.values())
        except Exception as e:
            print(f"FaissIndexStore#has_position_metadata failed: {e}")
            return False
