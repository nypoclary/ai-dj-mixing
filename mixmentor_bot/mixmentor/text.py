"""Tokenising and sentence splitting (no external libraries)."""
import re

STOP = set("""a an the and or but if of to in on at for from by with as is are was were be been being it its this
that these those i you he she we they me my your our their do does did doing how what when where which who why
can could should would will shall may might must have has had not no so than then there here into out up down
over under about also just very more most some any each other such only own same too s t don now get got make
like want need use using one two please tell give show""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+")

def tokens(text):
    return TOKEN_RE.findall(text.lower())

def stem(w):
    for suf in ("ing", "ers", "er", "es", "ed", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w

def terms(text):
    """Content terms: lowercase, stopwords removed, light stemming."""
    return [stem(t) for t in tokens(text) if t not in STOP and len(t) > 1]

def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]
