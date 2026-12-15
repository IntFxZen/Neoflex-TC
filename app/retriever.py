import math
import re
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
_CHUNK_SIZE = 1200


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    source: str


@dataclass(frozen=True)
class SearchResult:
    document: DocumentChunk
    score: float


class BM25Retriever:
    def __init__(
        self,
        documents: Iterable[DocumentChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")

        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._tokens = [_tokenize(document.text) for document in self.documents]
        self._term_frequencies = [Counter(tokens) for tokens in self._tokens]
        self._document_frequencies = Counter(
            term for frequencies in self._term_frequencies for term in frequencies
        )
        self._average_length = (
            sum(map(len, self._tokens)) / len(self._tokens) if self._tokens else 0
        )

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_terms = set(_tokenize(query))
        if not query_terms or not self.documents:
            return []

        total_documents = len(self.documents)
        results: list[SearchResult] = []
        for index, frequencies in enumerate(self._term_frequencies):
            document_length = len(self._tokens[index])
            score = 0.0
            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                document_frequency = self._document_frequencies[term]
                inverse_document_frequency = math.log(
                    1
                    + (total_documents - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalization = (
                    1 - self.b
                    + self.b * document_length / self._average_length
                )
                score += (
                    inverse_document_frequency
                    * term_frequency
                    * (self.k1 + 1)
                    / (term_frequency + self.k1 * length_normalization)
                )
            if score > 0:
                results.append(SearchResult(self.documents[index], score))

        results.sort(key=lambda result: result.score, reverse=True)
        return results[:top_k]


def load_knowledge_chunks(directory: Path) -> list[DocumentChunk]:
    try:
        directory_mode = directory.stat().st_mode
    except FileNotFoundError:
        return []
    if not stat.S_ISDIR(directory_mode):
        raise NotADirectoryError(f"Knowledge path is not a directory: {directory}")

    chunks: list[DocumentChunk] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            for chunk in _split_into_chunks(text):
                chunks.append(
                    DocumentChunk(
                        text=chunk,
                        source=path.relative_to(directory).as_posix(),
                    )
                )
    return chunks


def _tokenize(text: str) -> list[str]:
    return [match.casefold() for match in _TOKEN_PATTERN.findall(text)]


def _split_into_chunks(text: str) -> list[str]:
    chunks: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        while len(paragraph) > _CHUNK_SIZE:
            boundary = paragraph.rfind(" ", 0, _CHUNK_SIZE + 1)
            if boundary <= 0:
                boundary = _CHUNK_SIZE
            piece, paragraph = paragraph[:boundary].strip(), paragraph[boundary:].strip()
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece)
        if current and len(current) + len(paragraph) + 2 > _CHUNK_SIZE:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks
