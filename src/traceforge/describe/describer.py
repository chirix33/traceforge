"""Describe one episode: request, validate, at most one repair, keep every attempt."""

from __future__ import annotations

import time

from traceforge.describe.llm import LLMClient, LLMRequest
from traceforge.describe.models import Attempt, DescribeOptions, EpisodeDescription, Projection
from traceforge.describe.projection import projection_digest
from traceforge.describe.prompt import FINDING_LIMIT, instructions, record_text, request_sha256, response_schema
from traceforge.describe.validate import check

MAX_ATTEMPTS = 2  # the first request and one repair, as in SimPhysQA Stage 3


def describe_episode(projection: Projection, client: LLMClient, options: DescribeOptions) -> EpisodeDescription:
    """Raises LLMError when the provider cannot be reached; the caller keeps earlier results."""
    if not projection.units:
        return EpisodeDescription(
            episode_id=projection.episode_id,
            status="skipped",
            repaired=False,
            output=None,
            projection_digest=projection_digest(projection),
            attempts=[],
        )
    user = record_text(projection)
    attempts: list[Attempt] = []
    finding = None
    for number in range(1, MAX_ATTEMPTS + 1):
        system = instructions(options, repair_finding=finding)
        started = time.perf_counter()
        response = client.complete(LLMRequest(system=system, user=user, schema=response_schema(), max_tokens=options.max_tokens))
        latency = round(time.perf_counter() - started, 3)
        if response.text is None:
            output, problems = None, [f"the model declined ({response.stop_reason})"]
        elif response.stop_reason in ("max_tokens", "length"):
            output, problems = None, ["the output was cut off at the token limit"]
        else:
            output, problems = check(projection, response.text, options.summary_limit, options.sentence_limit)
        finding = "; ".join(problems)[:FINDING_LIMIT] if problems else None
        attempts.append(
            Attempt(
                number=number,
                request_sha256=request_sha256(system, user),
                response_text=response.text,
                served_model=response.served_model,
                stop_reason=response.stop_reason,
                usage=response.usage,
                request_id=response.request_id,
                latency_s=latency,
                finding=finding,
            )
        )
        if not problems:
            return EpisodeDescription(
                episode_id=projection.episode_id,
                status="accepted",
                repaired=number > 1,
                output=output,
                projection_digest=projection_digest(projection),
                attempts=attempts,
            )
        if response.text is None:
            break  # a declined request is not repaired: the same input would be declined again
    return EpisodeDescription(
        episode_id=projection.episode_id,
        status="rejected",
        repaired=len(attempts) > 1,
        output=None,
        projection_digest=projection_digest(projection),
        attempts=attempts,
    )
