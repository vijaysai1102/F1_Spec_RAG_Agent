"""Download, extract, and index the published FIA technical rulebooks."""

import argparse
from collections import defaultdict
from datetime import date
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import chromadb
from chromadb.errors import NotFoundError
from filelock import FileLock
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf
import requests

from regulations import DOWNLOAD_DIR, EMBEDDING_MODEL, INDEX_DIR, RULEBOOKS, Rulebook


FIRST_ARTICLE = re.compile(r"(?m)^ARTICLE C1:\s*GENERAL PRINCIPLES[ \t]*$")
ARTICLE_HEADING = re.compile(r"(?m)^(?:ARTICLE (C\d+):|(C\d+(?:\.\d+)+)\b|APPENDIX\b)")
PAGE_DECORATION = re.compile(
    r"^(?:C\d*|SECTION C: TECHNICAL REGULATIONS|"
    r"20\d{2} Formula 1 Regulations - Section C \[Technical\]|"
    r"©.*|Issue \d+)$",
    re.IGNORECASE,
)
FUTURE_YEARS = "APPROVED CHANGES FOR FUTURE YEARS"
STRIKEOUT = 1
MAX_STRIKE_LINE_HEIGHT = 1.0
MIN_STRIKE_LINE_GAP = 0.7
MAX_STRIKE_LINE_GAP = 2.0
STRIKE_HEIGHT_RANGE = (0.15, 0.55)
DOWNLOAD_TIMEOUT = (10, 60)
BATCH_SIZE = 128
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)


def download_rulebook(rulebook: Rulebook, directory: Path = DOWNLOAD_DIR) -> Path:
    target = directory / rulebook.filename
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == rulebook.sha256:
        return target

    directory.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with requests.get(rulebook.url, timeout=DOWNLOAD_TIMEOUT, stream=True) as response:
            response.raise_for_status()
            digest = sha256()
            with NamedTemporaryFile(dir=directory, suffix=".download", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                for block in response.iter_content(chunk_size=65536):
                    digest.update(block)
                    temporary.write(block)
        if digest.hexdigest() != rulebook.sha256:
            raise ValueError(f"Checksum mismatch for {rulebook.title}. Verify the FIA source: {rulebook.url}")
        temporary_path.replace(target)
        return target
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not download {rulebook.title}. Save the official PDF from "
            f"{rulebook.url} to {target} and retry."
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def is_binding_span(span: dict) -> bool:
    red = (span["color"] >> 16) & 255
    green = (span["color"] >> 8) & 255
    blue = span["color"] & 255
    # Section C reserves green text for non-binding commentary.
    is_green = green > max(red, blue)
    return not is_green and not span["char_flags"] & STRIKEOUT


def strikeout_rectangles(page: pymupdf.Page) -> dict[int, list[pymupdf.Rect]]:
    rectangles = defaultdict(list)
    for drawing in page.get_drawings():
        items = drawing["items"]
        if drawing["type"] != "f" or len(items) != 1 or items[0][0] != "re":
            continue
        rectangle = drawing["rect"]
        if not 0 < rectangle.height <= MAX_STRIKE_LINE_HEIGHT or rectangle.width <= 2:
            continue
        color = int.from_bytes(bytes(round(channel * 255) for channel in drawing["fill"]), "big")
        rectangles[color, rectangle.x0, rectangle.x1].append(rectangle)

    strikeouts = defaultdict(list)
    for (color, _, _), candidates in rectangles.items():
        candidates.sort(key=lambda rectangle: rectangle.y0)
        for upper, lower in zip(candidates, candidates[1:]):
            # FIA PDFs draw deleted text with two thin rectangles through the glyphs.
            if MIN_STRIKE_LINE_GAP <= lower.y0 - upper.y0 <= MAX_STRIKE_LINE_GAP:
                strikeouts[color].append(upper | lower)
    return strikeouts


def binding_text(span: dict, strikeouts: dict[int, list[pymupdf.Rect]]) -> str:
    if not is_binding_span(span):
        return ""
    baseline = span["origin"][1]
    minimum_height, maximum_height = STRIKE_HEIGHT_RANGE
    marks = [
        rectangle for rectangle in strikeouts.get(span["color"], ())
        if minimum_height * span["size"] <= baseline - (rectangle.y0 + rectangle.y1) / 2
        <= maximum_height * span["size"]
    ]
    return "".join(
        character["c"]
        for character in span["chars"]
        if not any(
            mark.x0 <= (character["bbox"][0] + character["bbox"][2]) / 2 <= mark.x1
            for mark in marks
        )
    )


def extract_page_text(page: pymupdf.Page, publication_date: str) -> str:
    published = date.fromisoformat(publication_date)
    footer_date = f"{published.day} {published:%B %Y}"
    strikeouts = strikeout_rectangles(page)
    lines = []
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            text = "".join(binding_text(span, strikeouts) for span in line["spans"]).strip()
            if text and text != footer_date and not PAGE_DECORATION.fullmatch(text):
                lines.append(text)
    return "\n".join(lines)


def extract_chunks(path: Path, rulebook: Rulebook) -> list[Document]:
    chunks = []
    article = ""
    started = False
    future_years = False
    with pymupdf.open(path) as pdf:
        for page in pdf.pages(start=rulebook.first_rule_page - 1):
            text = extract_page_text(page, rulebook.publication_date)
            if not started:
                first_article = FIRST_ARTICLE.search(text)
                if first_article is None:
                    continue
                started = True
                text = text[first_article.start():]

            headings = list(ARTICLE_HEADING.finditer(text))
            boundaries = [0, *(heading.start() for heading in headings if heading.start()), len(text)]
            for start, end in zip(boundaries, boundaries[1:]):
                section = text[start:end].strip()
                if not section:
                    continue
                heading = ARTICLE_HEADING.match(section)
                if heading:
                    article = heading[1] or heading[2] or ""
                    if section.startswith("APPENDIX"):
                        future_years = FUTURE_YEARS in " ".join(section.splitlines()[:2]).upper()
                metadata = {
                    "season": rulebook.season,
                    "issue": rulebook.issue,
                    "source": rulebook.url,
                    "page": page.number,
                    "article": article,
                    "future_years": future_years,
                }
                chunks.extend(
                    Document(page_content=chunk, metadata=metadata)
                    for chunk in SPLITTER.split_text(section)
                )
    if not chunks:
        raise ValueError(f"No regulation text extracted from {path}.")
    return chunks


@lru_cache(maxsize=1)
def load_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def open_rulebook_index(
    rulebook: Rulebook,
    *,
    index_directory: Path = INDEX_DIR,
    download_directory: Path = DOWNLOAD_DIR,
    embeddings: Embeddings | None = None,
) -> Chroma:
    index_directory.mkdir(parents=True, exist_ok=True)
    with FileLock(index_directory / "index.lock"):
        client = chromadb.PersistentClient(path=str(index_directory))
        try:
            collection = client.get_collection(rulebook.collection_name)
        except NotFoundError:
            collection = None

        expected = (collection.metadata or {}).get("expected_chunks", 0) if collection is not None else 0
        is_ready = expected > 0 and collection.count() == expected
        if is_ready:
            return Chroma(
                client=client,
                collection_name=rulebook.collection_name,
                embedding_function=embeddings or load_embeddings(),
                create_collection_if_not_exists=False,
            )

        chunks = extract_chunks(download_rulebook(rulebook, download_directory), rulebook)
        store = Chroma(
            client=client,
            collection_name=rulebook.collection_name,
            embedding_function=embeddings or load_embeddings(),
            collection_metadata={"expected_chunks": len(chunks)},
        )
        # Stable IDs let a retry finish a partial upsert without duplicating evidence.
        for offset in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[offset:offset + BATCH_SIZE]
            store.add_documents(batch, ids=[str(offset + index) for index in range(len(batch))])

        if client.get_collection(rulebook.collection_name).count() != len(chunks):
            raise RuntimeError(f"The index for {rulebook.title} did not finish building.")
        return store


def ingest_data(seasons: tuple[int, ...] = tuple(RULEBOOKS)) -> None:
    for season in seasons:
        rulebook = RULEBOOKS[season]
        print(f"Preparing {rulebook.title}...", flush=True)
        open_rulebook_index(rulebook)
        print(f"{rulebook.title} is ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, choices=RULEBOOKS, help="Build just one season's index.")
    args = parser.parse_args()
    ingest_data((args.season,) if args.season else tuple(RULEBOOKS))
