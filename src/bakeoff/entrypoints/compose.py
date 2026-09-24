"""The composition root: the one place that knows which concrete class fills which port.

Configuration resolves in exactly one order, stated once and implemented only here:
defaults, then config/protocol.toml, then the run configuration file, then the environment, then
command line flags. Components receive a finished, frozen object and never discover their own
settings.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from bakeoff import __version__
from bakeoff.adapters.ait_lds_corpus_loader import AitLdsCorpusLoader
from bakeoff.adapters.bm25s_lexical_index import Bm25sLexicalIndex, Bm25sOptions
from bakeoff.adapters.cached_embedding_model import CachedEmbeddingModel
from bakeoff.adapters.corpora_file import (
    CORPORA_FILE_NAME,
    CorpusManifestEntry,
    load_corpus_manifest,
    primary_corpus,
)
from bakeoff.adapters.drain3_template_miner import Drain3Options, Drain3TemplateMiner
from bakeoff.adapters.environment import hardware_profile, short_file_digest
from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.adapters.huggingface_tokeniser import HuggingFaceTokenCounter
from bakeoff.adapters.local_server_agent_model import LocalServerAgentModel
from bakeoff.adapters.local_server_generator import LocalServerGenerator
from bakeoff.adapters.malicious_probability import TOP_LOGPROBS_ASKED_FOR
from bakeoff.adapters.manual_transcript_generator import ManualTranscriptGenerator
from bakeoff.adapters.no_op_template_miner import NoOpTemplateMiner
from bakeoff.adapters.notes_then_verdict_generator import (
    NOTES_THEN_VERDICT_STAGES,
    NotesThenVerdictGenerator,
)
from bakeoff.adapters.numpy_vector_index import NumpyVectorIndex
from bakeoff.adapters.openai_compatible_chat import LocalServerOptions
from bakeoff.adapters.protocol_file import load_protocol_constants
from bakeoff.adapters.qwen3_reranker import Qwen3Reranker
from bakeoff.adapters.sentence_transformers_models import (
    ENCODE_BATCH_PADDED_TOKENS,
    CrossEncoderReranker,
    SentenceTransformerEmbeddingModel,
)
from bakeoff.adapters.sklearn_classifier import RandomForestClassifier
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.application.arm_registry import ArmDependencies
from bakeoff.application.control_registry import ControlDependencies
from bakeoff.application.ports import (
    AgentModel,
    Classifier,
    Clock,
    CorpusLoader,
    EmbeddingModel,
    EventStore,
    Generator,
    LexicalIndex,
    Reranker,
    TemplateMiner,
    TokenCounter,
    VectorIndex,
)
from bakeoff.domain.errors import CorpusNotAvailableError, InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_configuration import UNRESOLVED, RunConfiguration

CONFIG_DIRECTORY_VARIABLE = "BAKEOFF_CONFIG_DIR"
LOCKFILE_NAME = "uv.lock"
REFERENCE_ARM_ID = "reference"
FIXTURE_CORPUS_ID = "fixture"
TEMPLATE_MINING_CHOICES = ("drain3", "none")
LOCAL_SERVER = "local-server"
MANUAL_TRANSCRIPT = "manual-transcript"
GENERATOR_CHOICES = (LOCAL_SERVER, MANUAL_TRANSCRIPT)
ONE_VERDICT_STAGE = 1
VERDICT_STAGE_CHOICES = (ONE_VERDICT_STAGE, NOTES_THEN_VERDICT_STAGES)
LOCAL_SERVER_URL_VARIABLE = "BAKEOFF_LOCAL_SERVER_URL"
ENCODE_BATCH_PADDED_TOKENS_VARIABLE = "BAKEOFF_ENCODE_BATCH_PADDED_TOKENS"
DEFAULT_LOCAL_SERVER_URL = "http://127.0.0.1:8080"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
QWEN3_RERANKER_FAMILY = "Qwen3-Reranker"
AGENT_REASONING_EFFORT_OPTION = "agent_reasoning_effort"


@dataclass(frozen=True, slots=True)
class Composition:
    """Everything a command needs, already wired."""

    project_root: Path
    config_directory: Path
    protocol: ProtocolConstants
    corpora: tuple[CorpusManifestEntry, ...]
    clock: Clock
    reference_run: RunConfiguration


def register_every_arm() -> None:
    """Imports each arm so its `@register_arm` runs. One line per arm, and nothing else
    anywhere refers to an arm by name (ARCHITECTURE section 6.4)."""
    from bakeoff.adapters import (  # noqa: F401, PLC0415
        agent_bm25_arm,
        bm25_arm,
        dense_arm,
        hybrid_arms,
        long_context_arm,
        oracle_arm,
        shortcut_arms,
        template_signature_arm,
        text_to_query_arm,
    )


def register_every_control() -> None:
    """Imports each control so its `@register_control` runs, as `register_every_arm` does."""
    from bakeoff.adapters import (  # noqa: F401, PLC0415
        classical_detector,
        rules_floor_detector,
    )


def compose(config_directory: Path | None = None) -> Composition:
    register_every_arm()
    register_every_control()
    resolved = resolve_config_directory(config_directory)
    protocol = load_protocol_constants(resolved)
    corpora = load_corpus_manifest(resolved)
    project_root = resolved.parent
    return Composition(
        project_root=project_root,
        config_directory=resolved,
        protocol=protocol,
        corpora=corpora,
        clock=SystemClock(),
        reference_run=reference_run_configuration(protocol, corpora, resolved, project_root),
    )


def resolve_config_directory(from_command_line: Path | None) -> Path:
    if from_command_line is not None:
        return from_command_line
    from_environment = os.environ.get(CONFIG_DIRECTORY_VARIABLE)
    if from_environment:
        return Path(from_environment)
    return Path(__file__).resolve().parents[3] / "config"


def reference_run_configuration(
    protocol: ProtocolConstants,
    corpora: tuple[CorpusManifestEntry, ...],
    config_directory: Path,
    project_root: Path,
) -> RunConfiguration:
    """A run configuration built from what is decided today.

    Fields a later phase must fill carry the unresolved placeholder rather than a plausible guess,
    so that `is_fully_resolved` can refuse to record a run that is not actually reproducible.
    """
    primary = primary_corpus(corpora)
    lockfile = project_root / LOCKFILE_NAME
    return RunConfiguration(
        corpus_id=primary.key,
        rung_size=min(protocol.require_integers("corpus.rung_sizes")),
        query_class=QueryClass.POINT_LOOKUP,
        arm_id=REFERENCE_ARM_ID,
        arm_options=MappingProxyType({}),
        generator_model_version=UNRESOLVED,
        prompt_template_id=UNRESOLVED,
        evidence_block_format=UNRESOLVED,
        generator_temperature=protocol.require_decimal("generator.temperature"),
        generator_max_output_tokens=protocol.require_integer("generator.max_output_tokens"),
        corpus_record_id=primary.record_id,
        corpus_manifest_hash=short_file_digest(config_directory / CORPORA_FILE_NAME),
        rung_manifest_hash=UNRESOLVED,
        subsample_seed=protocol.require_integer("corpus.subsample_seed"),
        normalisation_revision=__version__,
        template_miner_config_hash=protocol.template_miner_fingerprint(),
        evidence_ordering_rule=protocol.require_text("evidence.ordering"),
        per_event_token_cap=protocol.require_integer("evidence.per_event_token_cap"),
        hardware_profile=hardware_profile(),
        lockfile_hash=short_file_digest(lockfile) if lockfile.is_file() else UNRESOLVED,
    )


def encode_batch_padded_tokens() -> int:
    """How many padded tokens one batch through the embedding model or the Qwen3 reranker may
    hold on this machine.

    A fact about the card, not about the run: batching changes memory, never the vectors or the
    scores, so it stays out of the config hash. Mode E sets it lower
    (`BAKEOFF_ENCODE_BATCH_PADDED_TOKENS`) because the served generator already holds most of the
    card, and A4 reranks on that card between one case's generation and the next.
    """
    from_environment = os.environ.get(ENCODE_BATCH_PADDED_TOKENS_VARIABLE, "").strip()
    if not from_environment:
        return ENCODE_BATCH_PADDED_TOKENS
    if not from_environment.isdigit() or int(from_environment) < 1:
        raise InvalidConfigurationError(
            f"{ENCODE_BATCH_PADDED_TOKENS_VARIABLE} is {from_environment!r}; it takes a positive "
            "whole number of padded tokens"
        )
    return int(from_environment)


def arm_dependencies(composition: Composition, event_store: EventStore) -> ArmDependencies:
    """What every arm is handed, wired here so no arm discovers its own collaborators."""

    def new_lexical_index(options: Mapping[str, ProtocolValue]) -> LexicalIndex:
        """A fresh index per corpus slice, configured by the sweep's own lexical options."""
        return Bm25sLexicalIndex(
            Bm25sOptions.from_arm_options(composition.protocol, options), composition.clock
        )

    def new_vector_index(_options: Mapping[str, ProtocolValue]) -> VectorIndex:
        """Exact and flat, so nothing here is configurable: `dense.search_type` is frozen."""
        return NumpyVectorIndex()

    embedding_model_by_id: dict[str, EmbeddingModel] = {}

    def new_embedding_model(options: Mapping[str, ProtocolValue]) -> EmbeddingModel:
        """One per model for everything these dependencies build: the weights load once, and
        each distinct document text is embedded once (`cached_embedding_model`)."""
        protocol = composition.protocol
        chosen = str(
            options.get("embedding_model") or protocol.require_text("dense.embedding_model")
        )
        if chosen not in embedding_model_by_id:
            embedding_model_by_id[chosen] = CachedEmbeddingModel(
                SentenceTransformerEmbeddingModel(
                    model_id=chosen,
                    dimensions=protocol.require_integer("dense.vector_dimensions"),
                    clock=composition.clock,
                    encode_batch_padded_tokens=encode_batch_padded_tokens(),
                )
            )
        return embedding_model_by_id[chosen]

    def new_reranker(options: Mapping[str, ProtocolValue]) -> Reranker:
        """Qwen3-Reranker scores with a causal model's yes/no logits and has its own adapter,
        batched under the embedding model's budget; every other reranker the sweep names is a
        sentence-transformers cross-encoder."""
        chosen = str(options.get("rerank_model", composition.protocol.require_text("rerank.model")))
        if QWEN3_RERANKER_FAMILY in chosen:
            return Qwen3Reranker(
                model_id=chosen, encode_batch_padded_tokens=encode_batch_padded_tokens()
            )
        return CrossEncoderReranker(model_id=chosen)

    def new_token_counter(options: Mapping[str, ProtocolValue]) -> TokenCounter:
        """The generator's own tokeniser, named by the run rather than by a constant.

        No protocol value can supply it: a count from another model's tokeniser is a count about
        another run. The reference run cannot supply it either — it carries the unresolved
        placeholder until phase 6 names a generator, and a placeholder that reached this far would
        surface as an opaque failure inside the tokeniser loader, after a whole rung had been read
        and rendered, rather than as the missing setting it is.
        """
        chosen = options.get("generator_model")
        if chosen is None or str(chosen) in (UNRESOLVED, ""):
            raise InvalidConfigurationError(
                "a token counter needs generator_model in the arm's options: the count belongs to "
                "the model the case will be put to, and no constant knows which that is"
            )
        return HuggingFaceTokenCounter(model_id=str(chosen))

    def new_agent_model(options: Mapping[str, ProtocolValue]) -> AgentModel:
        """The model inside A5 and A6, served on the box like the generator.

        Named by the arm's `agent_model` option, so it enters the config hash; where it is served
        is the environment's (`BAKEOFF_LOCAL_SERVER_URL`), resolved here as section 7 orders.
        """
        chosen = options.get("agent_model")
        if chosen is None or not str(chosen).strip():
            raise InvalidConfigurationError(
                "A5 and A6 need agent_model in their options: the model their loop runs on"
            )
        protocol = composition.protocol
        return LocalServerAgentModel(
            LocalServerOptions(
                base_url=os.environ.get(LOCAL_SERVER_URL_VARIABLE, DEFAULT_LOCAL_SERVER_URL),
                model=str(chosen),
                temperature=protocol.require_decimal("generator.temperature"),
                max_output_tokens=protocol.require_integer("generator.max_output_tokens"),
                timeout_seconds=DEFAULT_REQUEST_TIMEOUT_SECONDS,
                reasoning_effort=(
                    None
                    if options.get(AGENT_REASONING_EFFORT_OPTION) is None
                    else str(options.get(AGENT_REASONING_EFFORT_OPTION))
                ),
            ),
            composition.clock,
        )

    return ArmDependencies(
        protocol=composition.protocol,
        event_store=event_store,
        clock=composition.clock,
        new_lexical_index=new_lexical_index,
        new_vector_index=new_vector_index,
        new_embedding_model=new_embedding_model,
        new_reranker=new_reranker,
        new_token_counter=new_token_counter,
        new_agent_model=new_agent_model,
    )


def control_dependencies(composition: Composition, event_store: EventStore) -> ControlDependencies:
    """The mirror of `arm_dependencies`, for the two controls that reach a verdict directly."""

    def new_classifier(options: Mapping[str, ProtocolValue]) -> Classifier:
        protocol = composition.protocol
        settings = protocol.require_mapping("controls.c1_classical")
        return RandomForestClassifier(
            tree_count=_number(options, "tree_count") or _number(settings, "tree_count"),
            max_features=str(options.get("max_features") or settings["max_features"]),
            random_seed=protocol.require_integer("corpus.subsample_seed"),
        )

    return ControlDependencies(
        protocol=composition.protocol,
        event_store=event_store,
        clock=composition.clock,
        new_classifier=new_classifier,
    )


def _number(settings: Mapping[str, ProtocolValue], name: str) -> int:
    """Zero when the mapping does not name it, so a caller can fall through to the protocol."""
    value = settings.get(name)
    if value is None:
        return 0
    if isinstance(value, tuple | Mapping | str):
        raise InvalidConfigurationError(f"{name} is not a number")
    return int(value)


@dataclass(frozen=True, slots=True)
class CorpusSource:
    """A loader and where, under the data root, the files it reads are kept."""

    corpus_id: str
    loader: CorpusLoader
    subdirectory: str


_CORPUS_SOURCES: dict[str, Callable[[], CorpusSource]] = {
    FIXTURE_CORPUS_ID: lambda: CorpusSource(FIXTURE_CORPUS_ID, FixtureCorpusLoader(), "corpus"),
    AitLdsCorpusLoader.corpus_id: lambda: CorpusSource(
        AitLdsCorpusLoader.corpus_id, AitLdsCorpusLoader(), AitLdsCorpusLoader.corpus_id
    ),
}


def corpus_source(corpus_id: str) -> CorpusSource:
    """Real corpora gain an entry here when their loader is written against real files."""
    try:
        return _CORPUS_SOURCES[corpus_id]()
    except KeyError as absent:
        raise CorpusNotAvailableError(
            f"no loader is implemented for corpus {corpus_id!r}; implemented: "
            f"{sorted(_CORPUS_SOURCES)}"
        ) from absent


def template_miner(choice: str, protocol: ProtocolConstants) -> TemplateMiner:
    if choice == "drain3":
        return Drain3TemplateMiner(Drain3Options.from_protocol(protocol), protocol.template_masks)
    if choice == "none":
        return NoOpTemplateMiner()
    raise InvalidConfigurationError(
        f"template mining must be one of {list(TEMPLATE_MINING_CHOICES)}, got {choice!r}"
    )


@dataclass(frozen=True, slots=True)
class GeneratorChoice:
    """What the command line says about the generator; `new_generator` turns it into one."""

    kind: str
    model: str
    """The name the local server serves, or the hosted model and date for a manual transcript."""
    server_url: str
    request_timeout_seconds: float
    transcript_directory: Path | None
    cases_per_batch: int
    reasoning_effort: str | None = None
    """Sent to a served model and recorded in its identity; None leaves the server's default."""
    verdict_stages: int = ONE_VERDICT_STAGE
    """One call a case, or notes on the events first and the verdict second
    (`NotesThenVerdictGenerator`)."""
    asks_for_malicious_probability: bool = False
    """Whether a served model is asked for its token log probabilities, from which each case's
    `malicious_probability` is read. Off unless asked for, so a run that does not ask sends what
    every run sent before."""


def new_token_counter(model_id: str) -> TokenCounter:
    """The generator's own tokeniser, named by the run (`HuggingFaceTokenCounter`)."""
    return HuggingFaceTokenCounter(model_id=model_id)


def new_generator(
    composition: Composition, choice: GeneratorChoice, token_counter: TokenCounter
) -> Generator:
    """The one place that knows which class answers for each generator choice."""
    protocol = composition.protocol
    if choice.verdict_stages not in VERDICT_STAGE_CHOICES:
        raise InvalidConfigurationError(
            f"a verdict takes one of {VERDICT_STAGE_CHOICES} stages, not {choice.verdict_stages}"
        )
    if choice.kind == LOCAL_SERVER:
        options = LocalServerOptions(
            base_url=choice.server_url,
            model=choice.model,
            temperature=protocol.require_decimal("generator.temperature"),
            max_output_tokens=protocol.require_integer("generator.max_output_tokens"),
            timeout_seconds=choice.request_timeout_seconds,
            reasoning_effort=choice.reasoning_effort,
            top_logprobs=TOP_LOGPROBS_ASKED_FOR if choice.asks_for_malicious_probability else None,
        )
        if choice.verdict_stages == NOTES_THEN_VERDICT_STAGES:
            return NotesThenVerdictGenerator(options, composition.clock)
        return LocalServerGenerator(options, composition.clock)
    if choice.kind == MANUAL_TRANSCRIPT:
        if choice.asks_for_malicious_probability:
            raise InvalidConfigurationError(
                "a pasted reply carries no token log probabilities, so a manual transcript has no "
                "malicious_probability to record"
            )
        if choice.verdict_stages != ONE_VERDICT_STAGE:
            raise InvalidConfigurationError(
                "a manual transcript pastes one reply a case, so its verdicts take one stage: "
                "the notes of a first call would have to be pasted into the second by hand"
            )
        if choice.transcript_directory is None:
            raise InvalidConfigurationError(
                "a manual transcript needs --transcript-directory: the prompts are written there "
                "and the replies are read from there"
            )
        return ManualTranscriptGenerator(
            choice.transcript_directory, choice.cases_per_batch, choice.model, token_counter
        )
    raise InvalidConfigurationError(
        f"no generator {choice.kind!r}; choose from {GENERATOR_CHOICES}"
    )
