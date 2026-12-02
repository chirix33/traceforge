"""Evidence linking (decision G2): tie facts to the sentences of the text that show them, as derived evidence."""

from traceforge.link.apply import LinkMismatch, apply_links
from traceforge.link.linker import PROMPT_VERSION, link_episode, schema_sha256, split_sentences, targets, units_of, windows
from traceforge.link.models import LINK_VERSION, WORD_MATCH, EpisodeLinks, Link, LinkOptions, LinkRequest, LinkSet

__all__ = [
    "LINK_VERSION",
    "PROMPT_VERSION",
    "WORD_MATCH",
    "EpisodeLinks",
    "Link",
    "LinkMismatch",
    "LinkOptions",
    "LinkRequest",
    "LinkSet",
    "apply_links",
    "link_episode",
    "schema_sha256",
    "split_sentences",
    "targets",
    "units_of",
    "windows",
]
