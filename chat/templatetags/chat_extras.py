import re

from django import template
from django.utils.html import escape
from django.utils.safestring import mark_safe

register = template.Library()

_MARKER_RE = re.compile(r"\[(\d+)\]")


@register.filter(name="citation_markers")
def citation_markers(value):
    """Renders the LLM's [n] citation markers (see rag_core/prompts.py)
    as inline 'stamp' badges instead of plain bracketed numbers - the
    citation viewer's core visual, tying the answer text directly to the
    evidence cards below it."""
    escaped = escape(value or "")

    def repl(match):
        return f'<span class="citation-stamp">{match.group(1)}</span>'

    return mark_safe(_MARKER_RE.sub(repl, escaped))
