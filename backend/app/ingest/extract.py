"""Main-content extraction from raw HTML."""

from __future__ import annotations

from dataclasses import dataclass

import trafilatura

# Below this the "content" is usually a stray nav label or cookie notice, not an article.
MIN_CONTENT_CHARS = 50


class ExtractionError(ValueError):
    """The page had no extractable main content."""


@dataclass(frozen=True)
class Extracted:
    title: str | None
    text: str  # Markdown: headings start with '#', paragraphs separated by blank lines


def extract(html: str, url: str | None = None) -> Extracted:
    """Strip navigation, ads and boilerplate, keeping headings, paragraphs, lists and tables.

    The extension sends the page's HTML rather than a URL for the backend to fetch,
    so pages behind the user's own logins work and the backend makes no outbound requests.
    """
    text = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        include_links=False,
        include_images=False,
        favor_recall=True,
    )
    if not text or len(text.strip()) < MIN_CONTENT_CHARS:
        raise ExtractionError("no main content found on the page")

    metadata = trafilatura.extract_metadata(html, default_url=url)
    title = metadata.title.strip() if metadata and metadata.title else None
    return Extracted(title=title or None, text=text.strip())
