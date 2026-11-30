"""MkDocs hook: structured data (JSON-LD) for search engines and AI agents.

- Home page: ``SoftwareApplication``
- FAQ page: ``FAQPage`` built from its ``### Q: ...`` headings
- Any page with a ``howto:`` list in front matter: ``HowTo``

The result is stored in ``page.meta["jsonld"]`` and printed by
``docs/overrides/main.html``. Facts here must match the repo (license, price
of the free core, platforms); nothing is invented.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any

SITE = "https://neuralmemory.theio.vn/"
REPO = "https://github.com/nhadaututtheky/neural-memory"

_BLOCK_TAG = re.compile(
    r"</?(?:p|li|ul|ol|br|div|tr|td|th|table|pre|h[1-6]|blockquote)\b[^>]*>", re.I
)
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_HEADING = re.compile(r"<h([23])[^>]*>(.*?)</h\1>", re.S)
_MAX_ANSWER = 900

# Pages that are generated or copied (scripts/gen_*_docs.py, CHANGELOG.md) get
# their meta description here, so the generators' --check stays byte-exact.
FALLBACK_DESCRIPTIONS = {
    "api/mcp-tools.md": (
        "Reference for every NeuralMemory MCP tool: parameters, types and defaults, "
        "generated from the server's tool schemas."
    ),
    "getting-started/cli-reference.md": (
        "Reference for every nmem CLI command and option, generated from the CLI itself."
    ),
    "changelog.md": "Release notes for every NeuralMemory version.",
}


def _text(fragment: str) -> str:
    """Strip tags and permalink markers, collapse whitespace."""
    fragment = re.sub(r'<a class="headerlink"[^>]*>.*?</a>', "", fragment, flags=re.S)
    fragment = _BLOCK_TAG.sub(" ", fragment)
    return _WS.sub(" ", html.unescape(_TAG.sub("", fragment))).strip()


def _software_application(description: str) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "SoftwareApplication",
        "name": "NeuralMemory",
        "alternateName": ["Neural Memory", "neural-memory", "nmem"],
        "description": description,
        "url": SITE,
        "applicationCategory": "DeveloperApplication",
        "applicationSubCategory": "AI agent memory (MCP server)",
        "operatingSystem": "Windows, macOS, Linux",
        "softwareRequirements": "Python 3.11+",
        "license": "https://opensource.org/licenses/MIT",
        "isAccessibleForFree": True,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "downloadUrl": "https://pypi.org/project/neural-memory/",
        "installUrl": SITE + "guides/quickstart-guide/",
        "codeRepository": REPO,
        "sameAs": [REPO, "https://pypi.org/project/neural-memory/"],
    }


def _faq_page(content: str) -> dict[str, Any] | None:
    headings = list(_HEADING.finditer(content))
    entities: list[dict[str, Any]] = []
    for i, match in enumerate(headings):
        if match.group(1) != "3":
            continue
        question = _text(match.group(2))
        question = re.sub(r"^Q:\s*", "", question)
        if not question.endswith("?"):
            continue
        end = headings[i + 1].start() if i + 1 < len(headings) else len(content)
        answer = _text(content[match.end() : end])
        if not answer:
            continue
        if len(answer) > _MAX_ANSWER:
            answer = answer[:_MAX_ANSWER].rsplit(" ", 1)[0] + " …"
        entities.append(
            {
                "@type": "Question",
                "name": question,
                "acceptedAnswer": {"@type": "Answer", "text": answer},
            }
        )
    if not entities:
        return None
    return {"@context": "https://schema.org", "@type": "FAQPage", "mainEntity": entities}


def _how_to(page: Any, steps: list[Any], description: str) -> dict[str, Any]:
    items = []
    for n, step in enumerate(steps, start=1):
        if isinstance(step, dict):
            name, text = str(step.get("name", "")), str(step.get("text", ""))
        else:
            name, text = str(step), str(step)
        items.append({"@type": "HowToStep", "position": n, "name": name, "text": text})
    return {
        "@context": "https://schema.org",
        "@type": "HowTo",
        "name": page.meta.get("title") or page.title,
        "description": description,
        "totalTime": page.meta.get("howto_time", "PT2M"),
        "tool": [{"@type": "HowToTool", "name": "Python 3.11+"}],
        "step": items,
    }


def _dump(data: dict[str, Any] | list[dict[str, Any]]) -> str:
    # "</" must not appear inside a <script> element.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def on_page_markdown(markdown: str, page: Any, config: Any, files: Any) -> str:
    if not page.meta.get("description"):
        fallback = FALLBACK_DESCRIPTIONS.get(page.file.src_uri)
        if fallback:
            page.meta["description"] = fallback
    return markdown


def on_page_content(html_content: str, page: Any, config: Any, files: Any) -> str:
    description = page.meta.get("description") or config.get("site_description", "")
    blocks: list[dict[str, Any]] = []

    if page.is_homepage:
        blocks.append(_software_application(description))
    if page.file.src_uri == "FAQ.md":
        faq = _faq_page(html_content)
        if faq:
            blocks.append(faq)
    steps = page.meta.get("howto")
    if isinstance(steps, list) and steps:
        blocks.append(_how_to(page, steps, description))

    if blocks:
        page.meta["jsonld"] = _dump(blocks[0] if len(blocks) == 1 else blocks)
    return html_content
