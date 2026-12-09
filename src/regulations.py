"""Published FIA technical rulebooks and the season scope of a question."""

from dataclasses import dataclass
from pathlib import Path
import re


PROJECT_DIR = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = PROJECT_DIR / "data" / "downloads"
INDEX_DIR = PROJECT_DIR / "vector_db" / "technical"
APP_NAME = "F1 Regulations RAG Agent"
DEFAULT_SEASON = 2026
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_VERSION = 2
SEASON_PATTERN = re.compile(r"(?<!\w)(?:19|20)\d{2}(?!\w)")
ARTICLE_PATTERN = re.compile(r"\bC\d+(?:\.\d+)+\b", re.IGNORECASE)


@dataclass(frozen=True)
class Rulebook:
    season: int
    issue: int
    publication_date: str
    first_rule_page: int
    sha256: str

    @property
    def title(self) -> str:
        return f"{self.season} FIA Technical Regulations, Issue {self.issue:02d}"

    @property
    def url(self) -> str:
        return (
            "https://www.fia.com/system/files/documents/"
            f"fia_{self.season}_f1_regulations_-_section_c_technical_-_"
            f"iss_{self.issue:02d}_-_{self.publication_date}.pdf"
        )

    @property
    def filename(self) -> str:
        return f"fia-{self.season}-section-c-issue-{self.issue:02d}.pdf"

    @property
    def collection_name(self) -> str:
        return f"fia-{self.season}-c-{self.issue:02d}-v{INDEX_VERSION}"


RULEBOOKS = {
    2026: Rulebook(
        2026, 21, "2026-10-19", 7,
        "698d14b6c3b340c3a2890096c5ae1e276d90f07f92e3558d625b41ff6dbef2ff",
    ),
    2027: Rulebook(
        2027, 4, "2026-10-19", 8,
        "8256e361231fa34358a31cc0d0fe59a76f3382bcf794dcbae193ec193de07d11",
    ),
}


def resolve_seasons(question: str, default_season: int = DEFAULT_SEASON) -> tuple[int, ...]:
    if default_season not in RULEBOOKS:
        raise ValueError(f"Unsupported default season: {default_season}")
    mentioned_seasons = dict.fromkeys(int(match) for match in SEASON_PATTERN.findall(question))
    return tuple(mentioned_seasons) or (default_season,)


def source_title(metadata: dict) -> str:
    return f"{RULEBOOKS[metadata['season']].title}, PDF page {metadata['page'] + 1}"


def source_url(metadata: dict) -> str:
    return f"{metadata['source']}#page={metadata['page'] + 1}"
