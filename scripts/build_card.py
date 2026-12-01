"""Build the RAG-trace profile card.

Pipeline:
  1. Load the hand-written corpus (data/documents.yaml).
  2. Embed the query and every chunk with all-MiniLM-L6-v2, rank by cosine similarity.
  3. Fetch live GitHub stats through the GraphQL API.
  4. Render assets/card-dark.svg and assets/card-light.svg.

Usage:
  GITHUB_TOKEN=... python scripts/build_card.py            # full run
  python scripts/build_card.py --offline                   # skip GitHub stats (local testing)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS_PATH = ROOT / "data" / "documents.yaml"
ASSETS = ROOT / "assets"

USERNAME = "priyanthan11"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TAG, MAX_TEXT = 18, 64

# ---------------------------------------------------------------- data


@dataclass
class Chunk:
    id: str
    tag: str
    text: str
    url: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


def load_corpus(path: Path = DOCS_PATH) -> tuple[dict, list[Chunk]]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    chunks = [Chunk(**d) for d in cfg["documents"]]
    for c in chunks:
        if len(c.tag) > MAX_TAG or len(c.text) > MAX_TEXT:
            sys.exit(f"'{c.id}' is too long for one card line "
                     f"(tag {len(c.tag)}/{MAX_TAG}, text {len(c.text)}/{MAX_TEXT})")
    return cfg, chunks


# ----------------------------------------------------------- retrieval


def embed(texts: list[str]):
    """Return L2-normalised embeddings, so a dot product equals cosine similarity."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def retrieve(query: str, chunks: list[Chunk], top_k: int, embed_fn=embed) -> list[Hit]:
    vectors = embed_fn([query] + [f"{c.tag} {c.text}" for c in chunks])
    q, docs = vectors[0], vectors[1:]
    scores = docs @ q
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), chunks[i].id))
    return [Hit(chunks[i], round(float(scores[i]), 2)) for i in order[:top_k]]


# --------------------------------------------------------------- stats

STATS_QUERY = """
query($login: String!) {
  user(login: $login) {
    followers { totalCount }
    repositories(first: 100, ownerAffiliations: OWNER, privacy: PUBLIC, isFork: false) {
      totalCount
      nodes { stargazerCount }
    }
    contributionsCollection { contributionCalendar { totalContributions } }
  }
}
"""


def fetch_stats(token: str, login: str = USERNAME) -> dict:
    body = json.dumps({"query": STATS_QUERY, "variables": {"login": login}}).encode()
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    if "errors" in payload:
        sys.exit(f"GitHub API error: {payload['errors']}")
    u = payload["data"]["user"]
    repos = u["repositories"]
    return {
        "repos": repos["totalCount"],
        "stars": sum(n["stargazerCount"] for n in repos["nodes"]),
        "followers": u["followers"]["totalCount"],
        "contributions": u["contributionsCollection"]["contributionCalendar"]["totalContributions"],
    }


# ---------------------------------------------------------------- render

THEMES = {
    "dark": dict(bg="#0d1117", border="#30363d", text="#e6edf3", muted="#8b949e",
                 accent="#58a6ff", score="#3fb950", bar="#238636", track="#21262d", tag="#d2a8ff"),
    "light": dict(bg="#ffffff", border="#d0d7de", text="#1f2328", muted="#59636e",
                  accent="#0969da", score="#1a7f37", bar="#2da44e", track="#eaeef2", tag="#8250df"),
}

WIDTH = 880
PAD = 28
LINE = 24
FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"

# column x-positions for a retrieved row
X_SCORE, X_BAR, X_TAG, X_TEXT = PAD, PAD + 48, PAD + 140, PAD + 296
BAR_MAX = 80


def render_svg(theme: str, cfg: dict, hits: list[Hit], n_chunks: int,
               stats: dict | None, today: str) -> str:
    t = THEMES[theme]
    rows: list[str] = []
    y = PAD + 18
    i = 0  # line index, drives the reveal animation delay

    def line(parts: str):
        nonlocal y, i
        rows.append(f'<g class="l" style="animation-delay:{i * 0.12:.2f}s">{parts}</g>')
        y += LINE
        i += 1

    def label(key: str, value: str, color: str = t["text"]):
        line(f'<text x="{PAD}" y="{y}" fill="{t["accent"]}">{escape(key.ljust(9))} ›</text>'
             f'<text x="{PAD + 112}" y="{y}" fill="{color}">{escape(value)}</text>')

    line(f'<text x="{PAD}" y="{y}" fill="{t["muted"]}">'
         f'{USERNAME}@github:~$ python build_card.py</text>')
    y += 6
    label("query", f'"{cfg["query"]}"')
    label("retriever", f'all-MiniLM-L6-v2 · cosine · top_k={len(hits)} of {n_chunks} chunks',
          t["muted"])
    y += 6

    for h in hits:
        w = max(2, round(BAR_MAX * max(h.score, 0)))
        line(f'<text x="{X_SCORE}" y="{y}" fill="{t["score"]}">{h.score:.2f}</text>'
             f'<rect x="{X_BAR}" y="{y - 11}" width="{BAR_MAX}" height="10" rx="2" fill="{t["track"]}"/>'
             f'<rect class="bar" x="{X_BAR}" y="{y - 11}" width="{w}" height="10" rx="2" fill="{t["bar"]}"/>'
             f'<text x="{X_TAG}" y="{y}" fill="{t["tag"]}">{escape(h.chunk.tag)}</text>'
             f'<text x="{X_TEXT}" y="{y}" fill="{t["text"]}">{escape(h.chunk.text)}</text>')
    y += 6

    label("summary", cfg["summary"])
    if stats:
        label("github", f'repos {stats["repos"]} · stars {stats["stars"]} · '
                        f'followers {stats["followers"]} · contributions (1y) {stats["contributions"]}')
    label("updated", f"{today} · rebuilt daily by GitHub Actions", t["muted"])

    height = y + PAD - 10
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title">
<title id="title">Priyanthan Theverasa, AI Engineer: retrieval trace of his work</title>
<style>
  text {{ font-family: {FONT}; font-size: 14px; white-space: pre; }}
  .l {{ opacity: 0; animation: reveal .45s ease-out forwards; }}
  .bar {{ transform-box: fill-box; transform-origin: left; animation: grow .8s ease-out .6s both; }}
  @keyframes reveal {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: none; }} }}
  @keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
  @media (prefers-reduced-motion: reduce) {{ .l, .bar {{ animation: none; opacity: 1; }} }}
</style>
<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="10" fill="{t["bg"]}" stroke="{t["border"]}"/>
{chr(10).join(rows)}
</svg>
"""


# ------------------------------------------------------------------ main


def build(offline: bool = False, embed_fn=embed, stats: dict | None = None) -> list[Path]:
    cfg, chunks = load_corpus()
    hits = retrieve(cfg["query"], chunks, int(cfg.get("top_k", 4)), embed_fn)

    if stats is None and not offline:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            sys.exit("GITHUB_TOKEN is not set (use --offline for a local test)")
        stats = fetch_stats(token)

    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    ASSETS.mkdir(exist_ok=True)
    written = []
    for theme in THEMES:
        out = ASSETS / f"card-{theme}.svg"
        out.write_text(render_svg(theme, cfg, hits, len(chunks), stats, today), encoding="utf-8")
        written.append(out)

    for h in hits:
        print(f"{h.score:.2f}  {h.chunk.tag:<20} {h.chunk.text}")
    if stats:
        print(stats)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="skip the GitHub stats call")
    build(offline=parser.parse_args().offline)
