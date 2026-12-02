"""Stage 4: LLM descriptions of the public views, validated, with one bounded repair."""

from traceforge.describe.describer import describe_episode
from traceforge.describe.llm import (
    ClaudeClient,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    LocalServerClient,
    OllamaCloudClient,
    OpenAIClient,
    TemplateWriter,
)
from traceforge.describe.models import (
    Attempt,
    DescribeOptions,
    DescriptionOutput,
    DescriptionSet,
    EpisodeDescription,
    Focus,
    Projection,
)
from traceforge.describe.projection import build_projection, choose_focus, projection_digest
from traceforge.describe.prompt import PROMPT_VERSION, instructions, record_text, response_schema
from traceforge.describe.validate import check


def make_client(options: DescribeOptions) -> LLMClient:
    if options.provider == "claude":
        return ClaudeClient(options.model, effort=options.effort, refusal_fallbacks=options.refusal_fallbacks)
    if options.provider == "openai":
        return OpenAIClient(options.model, effort=options.effort, timeout_s=options.timeout_s)
    if options.provider == "ollama":
        think = options.effort if options.effort is not None else options.thinking
        return OllamaCloudClient(options.model, think=think, timeout_s=options.timeout_s)
    if options.provider == "local":
        return LocalServerClient(
            options.model,
            base_url=options.base_url or "http://localhost:8000",
            timeout_s=options.timeout_s,
            thinking=options.thinking,
        )
    return TemplateWriter(sentence_limit=options.sentence_limit, summary_limit=options.summary_limit)


__all__ = [
    "PROMPT_VERSION",
    "Attempt",
    "ClaudeClient",
    "DescribeOptions",
    "DescriptionOutput",
    "DescriptionSet",
    "EpisodeDescription",
    "Focus",
    "LLMClient",
    "LLMError",
    "LLMRequest",
    "LLMResponse",
    "LocalServerClient",
    "OllamaCloudClient",
    "OpenAIClient",
    "Projection",
    "TemplateWriter",
    "build_projection",
    "check",
    "choose_focus",
    "describe_episode",
    "instructions",
    "make_client",
    "projection_digest",
    "record_text",
    "response_schema",
]
