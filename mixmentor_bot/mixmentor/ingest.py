"""Build the search index from library/*.md.

Each markdown section (## heading) becomes one chunk. The index is a
BM25 inverted index saved as JSON, so the bot runs with no internet and
no third-party packages.

Usage:  python -m mixmentor.ingest
"""
import json, math, re, os
from collections import Counter
from .text import terms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "library")
INDEX = os.path.join(ROOT, "index", "index.json")

def chunk_doc(path):
    raw = open(path, encoding="utf-8").read()
    title = re.search(r"^# (.+)$", raw, re.M).group(1).strip()
    chunks = []
    for m in re.finditer(r"^## (.+?)\n(.*?)(?=^## |\Z)", raw, re.M | re.S):
        body = " ".join(m.group(2).split())
        if body:
            chunks.append({"doc": os.path.basename(path), "title": title,
                           "section": m.group(1).strip(), "text": body})
    return chunks

def build():
    chunks = []
    for fn in sorted(os.listdir(LIB)):
        if fn.endswith(".md"):
            chunks.extend(chunk_doc(os.path.join(LIB, fn)))
    df = Counter()
    for i, c in enumerate(chunks):
        c["id"] = i
        tf = Counter(terms(c["title"] + " " + c["section"] + " " + c["text"]))
        c["tf"] = dict(tf)
        c["len"] = sum(tf.values())
        df.update(tf.keys())
    n = len(chunks)
    idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
    avg = sum(c["len"] for c in chunks) / n
    docs = sorted({c["doc"] for c in chunks})
    os.makedirs(os.path.dirname(INDEX), exist_ok=True)
    json.dump({"chunks": chunks, "idf": idf, "avglen": avg, "docs": docs},
              open(INDEX, "w", encoding="utf-8"))
    print(f"Indexed {n} chunks from {len(docs)} documents -> {INDEX}")

if __name__ == "__main__":
    build()
