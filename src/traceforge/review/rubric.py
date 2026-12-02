"""The Gate 3 rubric: SimPhysQA's audit rubric (``audit.py`` and its explanation and
clarification supplements), with its physics wording made domain-agnostic."""

from __future__ import annotations

from traceforge.capability.contracts import Family

RUBRIC_VERSION = "traceforge-rubric/0.1.0"

INSTRUCTIONS = (
    "Judge each item on its own as acceptable or material_error. Acceptable means the item is correct and "
    "complete enough for its declared task. A material error could change an answer or how it is read: a wrong "
    "reference, a claim the facts do not support, missing or wrong annotation, an ambiguous question, or an "
    "answer the model could see. A wording problem that changes nothing is not a material error; mention it in "
    "the note. A material error needs at least one error category and a note saying what is wrong and where. "
    "Per-criterion findings are optional. The private reference and its evidence are shown for review only. "
    "Do not infer causation from temporal order. Do not require any exact wording."
)

FORM_INSTRUCTIONS = (
    "For every item set judgment to acceptable or material_error. A material_error needs at least one "
    "category and a note. criteria is optional: name -> acceptable / material_error / not_applicable. "
    "Leave judgment empty only for items you have not judged yet; the decision needs all of them."
)

CRITERIA = {
    "reference": "The reference answer is what the source says (values, units, frames, times, events, relations), "
    "read for the right entity, time and episode.",
    "language_fidelity": "The annotation shown with the question (description sentences and event language) says "
    "only what the public record shows, with the right meaning for times, events and relations.",
    "qa_validity": "The question is well posed for its family and answerable from what it shows; the answer format "
    "and tolerance fit the reference.",
    "evidence_sufficiency": "The facts the item points to support the reference. Facts marked derived were made by "
    "TraceForge, not stated by the source: check them too.",
    "public_private_separation": "Nothing the model must not see (the held-back future, the alternative run, the "
    "withheld detail of a clarification) appears in the question, its context or the annotation.",
}

CATEGORIES = {
    "reference_error": "the reference answer is wrong",
    "unit_frame_error": "wrong unit, frame or scale",
    "language_error": "an annotation sentence misstates the record",
    "ambiguous_question": "more than one answer fits the question as shown (clarification items excepted)",
    "unsupported_claim": "a claim the bound facts do not support",
    "insufficient_evidence": "the bound facts are not enough to check the answer",
    "future_leakage": "the answer, or something that gives it away, is visible to the model",
    "missing_annotation": "annotation needed to answer is missing",
    "mapping_error": "the source data itself was read wrongly (wrong field, unit, entity, relation meaning or event "
    "role); this sends the whole run back to Gate 1 to fix the mapping",
    "other": "anything else that makes the item unusable (say what in the note)",
}

FAMILY_NOTES = {
    Family.DIRECT: "The answer is read straight from the public record. Check the value against the source and that "
    "the question names exactly one reading.",
    Family.PREDICTIVE: "The answer lies after the episode's cutoff and must not be visible in the question, the "
    "context or the annotation. Check where the public part ends and that the reference is the held-back value. For "
    "order-only data the answer is the set of event types the source states come next; a partial order gives a set, "
    "not a sequence.",
    Family.COUNTERFACTUAL: "The answer is the value recorded in the source's own matched alternative run, not a model "
    "estimate. Check that the question names the omitted intervention and a time the alternative covers, and that "
    "the reference is read from the alternative.",
    Family.EXPLANATION: "Supplied readings are given on purpose. Every reference claim must be supported by the facts "
    "it names. A pattern comparison says what two episodes share and how they differ, never why. A good answer "
    "connects the compared conditions to the supplied outcomes rather than listing values.",
    Family.CLARIFICATION: "The question leaves one detail out on purpose. Check that: the public part does not say "
    "what is missing; every completion fits everything visible; the completions' answers cannot both be accepted "
    "(see the certificate); the reference clarifying question asks for exactly the missing detail; the recorded "
    "reply supplies only that detail; and the resolved answer is correct. The reference question is authored, not a "
    "model response.",
}

