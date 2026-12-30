"""
Text chunking for TTS models with per-call character limits.

chunk_text() splits a long input into a list of strings each ≤ max_chars,
preferring sentence boundaries, falling back to clause boundaries, then words.

split_sections() is for streaming synthesis of long documents. It splits first
at paragraph boundaries (\n\n), then at sentence boundaries for oversized paragraphs.
Each section is suitable for one synthesize() call.
"""

import re

# Split after sentence-ending punctuation followed by whitespace
_SENTENCE_SEP = re.compile(r'(?<=[.?!।])\s+')

# Paragraph boundary: one or more blank lines
_PARAGRAPH_SEP = re.compile(r'\n\s*\n')

# Secondary split: clause boundaries
_CLAUSE_SEP = re.compile(r'(?<=[,;])\s+|(?<=—)\s*')


def chunk_text(text: str, max_chars: int) -> list[str]:
    """
    Split text into chunks of at most max_chars characters.

    Strategy (in order of preference):
    1. Pack whole sentences into a chunk until max_chars is reached.
    2. If a single sentence exceeds max_chars, split on clause boundaries.
    3. If a clause still exceeds max_chars, split at word boundaries.
    """
    sentences = _SENTENCE_SEP.split(text.strip())
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            # Flush current buffer first
            if current:
                chunks.append(current)
                current = ""
            # Break the long sentence into sub-chunks
            chunks.extend(_split_long(sentence, max_chars))
        elif current and len(current) + 1 + len(sentence) <= max_chars:
            current = current + " " + sentence
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return [c for c in chunks if c]


def split_sections(text: str, max_chars: int) -> list[str]:
    """
    Split a long document into sections for streaming synthesis.

    Splits at paragraph boundaries (blank lines) first. Paragraphs that exceed
    max_chars are further split at sentence boundaries via chunk_text().
    Each returned section is at most max_chars characters.
    """
    paragraphs = _PARAGRAPH_SEP.split(text.strip())
    sections: list[str] = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            sections.append(para)
        else:
            sections.extend(chunk_text(para, max_chars))
    return [s for s in sections if s]


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split a single sentence that exceeds max_chars on clause boundaries."""
    clauses = _CLAUSE_SEP.split(text)
    chunks: list[str] = []
    current = ""

    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue

        if len(clause) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_at_words(clause, max_chars))
        elif current and len(current) + 1 + len(clause) <= max_chars:
            current = current + " " + clause
        else:
            if current:
                chunks.append(current)
            current = clause

    if current:
        chunks.append(current)

    return chunks


def _split_at_words(text: str, max_chars: int) -> list[str]:
    """Last resort: split on word boundaries."""
    words = text.split()
    chunks: list[str] = []
    current = ""

    for word in words:
        if current and len(current) + 1 + len(word) <= max_chars:
            current = current + " " + word
        else:
            if current:
                chunks.append(current)
            current = word

    if current:
        chunks.append(current)

    return chunks
