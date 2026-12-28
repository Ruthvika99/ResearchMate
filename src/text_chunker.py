"""Split pages into overlapping chunks, keeping the file name and page number."""
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from src.document_loader import Page


@dataclass
class Chunk:
    source: str
    page: int
    text: str


def chunk_pages(pages: list[Page], size: int = config.CHUNK_SIZE,
                overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    # Splitting one page at a time means every chunk has exactly one page number.
    return [Chunk(p.source, p.page, piece) for p in pages for piece in splitter.split_text(p.text)]
