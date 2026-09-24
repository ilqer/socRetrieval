"""A scripted stand-in for the agent model of A5 and A6: it makes the calls it was told to, in
order, and keeps every transcript it was shown. It never reads the question; once the script runs
out it keeps calling `finish` with nothing. Every call costs the same, `COST_PER_CALL`, so a test
can count what a loop cost by counting its calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bakeoff.domain.agents import FINISH_TOOL, AgentReply, AgentTranscript, ModelCost, ToolCall
from bakeoff.domain.protocol import ProtocolValue

COST_PER_CALL = ModelCost(input_token_count=300, output_token_count=20, gpu_seconds=0.25)


class FakeAgentModel:
    def __init__(self, script: Sequence[ToolCall] = ()) -> None:
        self._script = list(script)
        self.transcripts: list[AgentTranscript] = []

    def __call__(self, _options: Mapping[str, ProtocolValue]) -> FakeAgentModel:
        """Stands in for the factory an arm is handed, returning this same scripted model."""
        return self

    @property
    def model_id(self) -> str:
        return "fake-agent"

    def next_call(self, transcript: AgentTranscript) -> AgentReply:
        self.transcripts.append(transcript)
        if self._script:
            return AgentReply(self._script.pop(0), COST_PER_CALL)
        return AgentReply(ToolCall(tool_name=FINISH_TOOL, arguments={}), COST_PER_CALL)
