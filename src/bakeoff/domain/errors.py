"""Every error this project raises descends from BakeoffError.

An except clause either names a type from this module or re-raises. A bare `except Exception: pass`
in a data path loses runs without anyone finding out why.
"""


class BakeoffError(Exception):
    """Root of the project's exception hierarchy."""


class InvalidConfigurationError(BakeoffError):
    """A configuration or protocol value is absent, malformed, or of the wrong type."""


class UnknownProtocolParameterError(InvalidConfigurationError):
    """A protocol path was requested that config/protocol.toml does not define."""


class UnknownArmError(InvalidConfigurationError):
    """An arm identifier was requested that no module has registered."""


class CorpusNotAvailableError(BakeoffError):
    """A corpus was requested that is not present under the data root."""


class ChecksumMismatchError(BakeoffError):
    """A downloaded corpus does not match the digest pinned in config/corpora.toml."""


class UnparseableRecordError(BakeoffError):
    """A raw line does not match its loader's format. A labelled line is always refused, since
    skipping it would lose a label; a loader may drop an unlabelled one only if it says why."""


class DanglingLabelError(BakeoffError):
    """A label points at a file or line the corpus does not contain."""


class UnknownAttackStepError(BakeoffError):
    """A corpus label names no attack step the loader declares, so its step would be a guess."""


class RungUnreachableError(BakeoffError):
    """A rung cannot be filled at the native anomaly ratio from the units the corpus holds."""


class SliceAlreadyWrittenError(BakeoffError):
    """A corpus slice is immutable once written; rewriting it would invalidate every run on it."""


class IndexBuildError(BakeoffError):
    """An index could not be built from the events it was given."""


class EmptyGoldSetError(BakeoffError):
    """A query's gold set is empty at a rung where the query is expected to be answerable."""


class RungNestingViolationError(BakeoffError):
    """A smaller rung contains an event that the larger rung does not."""


class BedrockMissingAtMinimumRungError(BakeoffError):
    """A query's seed events or hard negatives are absent at its minimum rung."""


class VerdictSchemaViolationError(BakeoffError):
    """A generator returned output that is not a valid verdict.

    A generator that asks its model more than once for a case says what the calls before the
    refused reply cost: the case paid for them whatever the reply was, and cost is additive
    (ARCHITECTURE 20). A generator that asks once has nothing to add.
    """

    def __init__(
        self,
        message: str,
        *,
        earlier_input_token_count: int = 0,
        earlier_output_token_count: int = 0,
    ) -> None:
        super().__init__(message)
        self.earlier_input_token_count = earlier_input_token_count
        self.earlier_output_token_count = earlier_output_token_count


class ConfigHashMismatchError(BakeoffError):
    """Results computed under different config hashes were about to be pooled."""


class SelectionSplitViolationError(BakeoffError):
    """A configuration was about to be selected using the reporting split."""


class MalformedQueryRecordError(BakeoffError):
    """A ground-truth line does not match the authored query schema; it is refused, not skipped."""


class SplitAlreadyDrawnError(BakeoffError):
    """The tuning and reporting split is drawn once; drawing it again is selection on the
    reporting split by another route."""


class MalformedSplitFileError(BakeoffError):
    """A split file does not match the versioned split schema."""


class MalformedSweepPlanError(BakeoffError):
    """A sweep plan file does not match the plan schema; it is refused, not partly run."""


class MalformedShortcutCheckFileError(BakeoffError):
    """A shortcut check file does not match the versioned schema; it is refused, not partly read."""


class AwaitingManualResponseError(BakeoffError):
    """The manual transcript path wrote prompts and has no replies to them yet. Not a failure of
    the run: paste the replies where the message says and run it again."""


class GeneratorUnavailableError(BakeoffError):
    """The generator could not be reached, or replied with something other than a completion."""


class MalformedTranscriptError(BakeoffError):
    """A pasted responses file is not a JSON object of reply texts. A fault of the paste, not of
    the model: scored as the model's unreadable reply, it would mark each case of a batch a miss."""
