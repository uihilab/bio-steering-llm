"""Cutting a baseline reply to a given length for the length-matched control.
Original spacing and line breaks are kept."""
import re

WORD = re.compile(r'\S+')
SENT_END = re.compile(r'(?<=[.!?])\s+')


def cut_words(text, n):
    """The first n whitespace-separated words of text."""
    words = list(WORD.finditer(text))
    if n >= len(words):
        return text
    return text[:words[n - 1].end()] if n > 0 else ''


def cut_sentences(text, n):
    """Whole leading sentences totalling at most n words (at least one sentence)."""
    starts = [0] + [m.end() for m in SENT_END.finditer(text)]
    ends = [m.start() for m in SENT_END.finditer(text)] + [len(text)]
    end, count = None, 0
    for a, b in zip(starts, ends):
        k = len(text[a:b].split())
        if end is not None and count + k > n:
            break
        end, count = b, count + k
    return text[:end]
