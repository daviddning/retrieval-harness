"""Turn the pinned Kubernetes docs snapshot into section-aware chunks.

Inputs:  data/raw/kubernetes-website   (content/en/docs + includes + examples)
Outputs: data/processed/chunks.jsonl   (one JSON chunk per line)
         data/manifests/k8s-docs-v1.38.json  (doc list + snapshot hashes)

Chunking rules (v1):
  - a page is split into sections at markdown headings; every section block
    starts with its breadcrumb ("Page Title > Heading > Subheading")
  - consecutive sections are packed into one chunk until MAX_WORDS is reached
  - sections longer than MAX_WORDS are cut into overlapping windows
  - every chunk gets a stable id: "<doc>#<n>"
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from ..paths import CHUNKS_PATH, MANIFEST_DIR, PROCESSED_DIR
from . import (
    DOCS_BASE_URL,
    DOCS_SUBDIR,
    EXAMPLES_SUBDIR,
    INCLUDES_SUBDIR,
    SNAPSHOT_COMMIT,
    SNAPSHOT_CONTENT_HASH,
    SNAPSHOT_DIR,
    SNAPSHOT_TAG,
    SNAPSHOT_VERSION,
    SOURCE_REPO,
)

MAX_WORDS = 600  # ~800 tokens at ~1.3 tokens/word
OVERLAP = 0.15

MANIFEST_PATH = MANIFEST_DIR / f"k8s-docs-{SNAPSHOT_VERSION}.json"

# {{% heading "whatsnext" %}} -> the English string Hugo renders (i18n/en/en.toml)
HEADING_TEXTS = {
    "whatsnext": "What's next",
    "prerequisites": "Before you begin",
    "synopsis": "Synopsis",
    "options": "Options",
    "seealso": "See Also",
    "parentoptions": "Parent Options Inherited",
    "examples": "Examples",
    "objectives": "Objectives",
    "cleanup": "Cleaning up",
    "envvars": "Environment variables",
}

# ---------------------------------------------------------------------------
# markdown / shortcode cleaning
# ---------------------------------------------------------------------------

_FM_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_FENCE_RE = re.compile(r"^```[^\n]*\n.*?^```\s*$", re.MULTILINE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG_RE = re.compile(
    r"</?(?:a|b|br|caption|code|col|colgroup|details|div|em|figcaption|figure|h[1-6]|hr|i|img|"
    r"kbd|label|li|ol|p|pre|span|strong|sub|summary|sup|table|tbody|td|th|thead|tr|tt|u|ul)\b[^>]*>",
    re.IGNORECASE,
)
_TAG_RE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)


def _block_re(tag: str) -> str:
    """Regex for a paired shortcode block like {{< tag >}}...{{< /tag >}}."""
    open_ = r"\{\{[<%]\s*" + tag + r"\s*[>%]\}\}"
    close_ = r"\{\{[<%]\s*/" + tag + r"\s*[>%]\}\}"
    return open_ + r".*?" + close_


def _attr(attrs: str, name: str) -> str:
    m = re.search(rf'{name}\s*=\s*"([^"]*)"', attrs)
    return m.group(1) if m else ""


def _minor_version(delta: int) -> str:
    major, minor = SNAPSHOT_VERSION.lstrip("v").split(".")
    return f"v{major}.{int(minor) + delta}"


def _expand_shortcodes(text: str, page_path: Path, depth: int = 0) -> str:
    """Replace Hugo shortcodes with the plain text they would render to."""
    # shortcode blocks whose content is not prose
    text = re.sub(_block_re("comment"), "", text, flags=re.DOTALL)
    text = re.sub(_block_re("mermaid"), "", text, flags=re.DOTALL)

    # glossary_tooltip -> its visible text; glossary_definition -> the term
    text = re.sub(
        r"\{\{[<%]\s*glossary_tooltip\b(.*?)[>%]\}\}",
        lambda m: _attr(m.group(1), "text") or _attr(m.group(1), "term_id").replace("-", " "),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\{\{[<%]\s*glossary_definition\b(.*?)[>%]\}\}",
        lambda m: _attr(m.group(1), "term_id").replace("-", " "),
        text,
        flags=re.DOTALL,
    )

    # feature-state -> "FEATURE STATE: Kubernetes v1.25 [stable]"
    def _feature_state(m: re.Match) -> str:
        ver = _attr(m.group(1), "for_k8s_version")
        state = _attr(m.group(1), "state")
        if ver and state:
            return f"FEATURE STATE: Kubernetes {ver} [{state}]"
        return ""

    text = re.sub(r"\{\{[<%]\s*feature-state\b(.*?)[>%]\}\}", _feature_state, text, flags=re.DOTALL)

    # {{% heading "whatsnext" %}} -> "What's next"
    text = re.sub(
        r'\{\{[<%]\s*heading\s+"([^"]+)"\s*[>%]\}\}',
        lambda m: HEADING_TEXTS.get(
            m.group(1).strip().lower(), m.group(1).replace("-", " ").title()
        ),
        text,
    )

    # version variables
    text = re.sub(r'\{\{[<%]\s*param\s+"version"\s*[>%]\}\}', SNAPSHOT_VERSION, text)

    def _skew(m: re.Match) -> str:
        tokens = m.group(1).split()
        if not tokens:
            return ""
        if tokens[0] == "prevMinorVersion":
            return _minor_version(-1)
        if tokens[0] == "currentVersionAddMinor" and len(tokens) > 1:
            try:
                return _minor_version(int(tokens[1]))
            except ValueError:
                pass
        if tokens[0] == "currentPatchVersion":
            return f"{SNAPSHOT_VERSION}.x"
        return SNAPSHOT_VERSION

    text = re.sub(r"\{\{[<%]\s*skew\s+([^>%]*?)\s*[>%]\}\}", _skew, text)

    # figure -> caption/alt text
    text = re.sub(
        r"\{\{[<%]\s*figure\b(.*?)[>%]\}\}",
        lambda m: _attr(m.group(1), "caption") or _attr(m.group(1), "alt"),
        text,
        flags=re.DOTALL,
    )

    # code_sample -> the sample file as a fenced code block
    def _code_sample(m: re.Match) -> str:
        fname = _attr(m.group(1), "file").lstrip("/")
        if not fname:
            return ""
        lang = _attr(m.group(1), "language") or Path(fname).suffix.lstrip(".") or "text"
        p = SNAPSHOT_DIR / EXAMPLES_SUBDIR / fname
        if not p.is_file():
            return ""
        body = p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").rstrip()
        return f"```{lang}\n{body}\n```"

    text = re.sub(r"\{\{[<%]\s*code_sample\b(.*?)[>%]\}\}", _code_sample, text, flags=re.DOTALL)

    # include -> inline the included markdown (one level of recursion is enough)
    if depth < 2:

        def _include(m: re.Match) -> str:
            name = m.group(1).strip()
            for cand in (
                page_path.parent / name,
                SNAPSHOT_DIR / INCLUDES_SUBDIR / name,
                SNAPSHOT_DIR / DOCS_SUBDIR / name,
            ):
                if cand.is_file():
                    inc = cand.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
                    return _expand_shortcodes(inc, page_path, depth + 1)
            return ""

        text = re.sub(r'\{\{[<%]\s*include\s+"([^"]+)"\s*[>%]\}\}', _include, text)

    # anything left over (note/caution/tab/ref/... tags) is dropped; inner text stays
    return _TAG_RE.sub("", text)


def clean_prose(text: str) -> str:
    """Strip markdown syntax noise; fenced code blocks are left untouched."""
    blocks: list[str] = []

    def _stash(m: re.Match) -> str:
        blocks.append(m.group(0))
        return f"\x00CODE{len(blocks) - 1}\x00"

    text = _FENCE_RE.sub(_stash, text)
    text = _COMMENT_RE.sub(" ", text)
    # keep some structure from HTML tables (the generated api-reference pages)
    text = re.sub(r"(?i)<br\s*/?>", " ", text)
    text = re.sub(r"(?i)</t[dh]>\s*<t[dh][^>]*>", " | ", text)
    text = re.sub(r"(?i)</tr>", "\n", text)
    text = _IMG_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\x00CODE(\d+)\x00", lambda m: blocks[int(m.group(1))], text)
    return text.strip()


def split_frontmatter(text: str) -> tuple[dict, str]:
    m = _FM_RE.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[m.end() :]


# ---------------------------------------------------------------------------
# sections -> chunks
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _clean_heading(text: str) -> str:
    """Drop explicit anchors ({#Foo}) and inline-code backticks from a heading."""
    text = re.sub(r"\s*\{#[^}]*\}\s*$", "", text)
    return text.replace("`", "").strip()


def split_sections(body: str) -> list[tuple[list[str], str]]:
    """Split a markdown body into (heading_path, section_text) pairs, in order."""
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            sections.append(([t for _, t in stack], text))

    for line in body.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            buf = []
            level, title = len(m.group(1)), _clean_heading(m.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            buf.append(line)
    flush()
    return sections


def window_text(text: str, max_words: int = MAX_WORDS, overlap: float = OVERLAP) -> list[str]:
    """Split a long section into overlapping, paragraph-aware windows."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    windows: list[str] = []
    cur: list[str] = []
    cur_words = 0
    carry_limit = max(1, int(max_words * overlap))

    def emit() -> None:
        nonlocal cur, cur_words
        windows.append("\n\n".join(cur))
        tail: list[str] = []
        tail_words = 0
        for tp in reversed(cur):
            tw = len(tp.split())
            if tail_words + tw > carry_limit:
                break
            tail.insert(0, tp)
            tail_words += tw
        cur, cur_words = tail, tail_words

    for para in paras:
        pw = len(para.split())
        if pw > max_words:
            if cur:
                windows.append("\n\n".join(cur))
                cur, cur_words = [], 0
            words = para.split()
            step = max(1, int(max_words * (1 - overlap)))
            i = 0
            while i < len(words):
                windows.append(" ".join(words[i : i + max_words]))
                if i + max_words >= len(words):
                    break
                i += step
            continue
        if cur and cur_words + pw > max_words:
            emit()
        cur.append(para)
        cur_words += pw
    if cur:
        windows.append("\n\n".join(cur))
    return windows


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    heading: str
    url: str
    words: int
    text: str


def process_doc(path: Path, docs_root: Path) -> tuple[list[Chunk], dict]:
    norm = path.read_bytes().replace(b"\r\n", b"\n")
    file_hash = hashlib.sha256(norm).hexdigest()
    meta, body = split_frontmatter(norm.decode("utf-8"))

    rel = path.relative_to(docs_root).as_posix()
    doc_id = rel[:-3]
    if doc_id.endswith("/_index"):
        doc_id = doc_id[: -len("/_index")]
    elif doc_id == "_index":
        doc_id = ""
    url = f"{DOCS_BASE_URL}{doc_id}/" if doc_id else DOCS_BASE_URL

    body = clean_prose(_expand_shortcodes(body, path))

    title = str(meta.get("title") or "").strip()
    if not title:
        m = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
        title = (
            m.group(1).strip() if m else (doc_id.split("/")[-1].replace("-", " ").title() or "docs")
        )

    chunks: list[Chunk] = []
    cur_blocks: list[tuple[str, str]] = []  # (heading, rendered section block)
    cur_words = 0

    def emit() -> None:
        nonlocal cur_blocks, cur_words
        if not cur_blocks:
            return
        text = "\n\n".join(block for _, block in cur_blocks)
        chunks.append(
            Chunk(
                id=f"{doc_id}#{len(chunks)}",
                doc=doc_id,
                title=title,
                heading=cur_blocks[0][0],
                url=url,
                words=len(text.split()),
                text=text,
            )
        )
        cur_blocks, cur_words = [], 0

    for heading_path, section_text in split_sections(body):
        parts = [t for t in heading_path if t and t != title]
        heading = " > ".join(parts)
        breadcrumb = f"{title} > {heading}" if heading else title
        sw = len(section_text.split())

        if sw > MAX_WORDS:  # long section: window it on its own
            emit()
            for w in window_text(section_text):
                text = f"{breadcrumb}\n\n{w}"
                chunks.append(
                    Chunk(
                        id=f"{doc_id}#{len(chunks)}",
                        doc=doc_id,
                        title=title,
                        heading=heading,
                        url=url,
                        words=len(text.split()),
                        text=text,
                    )
                )
            continue

        block = f"{breadcrumb}\n\n{section_text}"
        bw = len(block.split())
        if cur_blocks and cur_words + bw > MAX_WORDS:
            emit()
        cur_blocks.append((heading, block))
        cur_words += bw
    emit()

    doc_meta = {
        "path": rel,
        "title": title,
        "content_type": str(meta.get("content_type") or ""),
        "words": len(body.split()),
        "sha256": file_hash,
        "url": url,
    }
    return chunks, doc_meta


def main() -> int:
    docs_root = SNAPSHOT_DIR / DOCS_SUBDIR
    if not docs_root.is_dir():
        print(f"snapshot not found: {docs_root}", file=sys.stderr)
        print("run: uv run python -m retrieval_harness.ingest.fetch", file=sys.stderr)
        return 1

    md_files = sorted(docs_root.rglob("*.md"), key=lambda p: p.relative_to(docs_root).as_posix())
    docs_meta: list[dict] = []
    chunks: list[Chunk] = []
    content_hash = hashlib.sha256()

    for p in md_files:
        doc_chunks, doc_meta = process_doc(p, docs_root)
        chunks.extend(doc_chunks)
        docs_meta.append(doc_meta)
        content_hash.update(f"{doc_meta['path']}:{doc_meta['sha256']}\n".encode())

    digest = content_hash.hexdigest()
    if digest != SNAPSHOT_CONTENT_HASH:
        print(
            f"ERROR: content hash mismatch\n  got      {digest}\n  expected {SNAPSHOT_CONTENT_HASH}",
            file=sys.stderr,
        )
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    manifest = {
        "corpus": "k8s-docs",
        "source_repo": SOURCE_REPO,
        "tag": SNAPSHOT_TAG,
        "commit": SNAPSHOT_COMMIT,
        "docs_path": DOCS_SUBDIR,
        "md_files": len(docs_meta),
        "content_hash": digest,
        "chunking": {"max_words": MAX_WORDS, "overlap": OVERLAP},
        "chunks": len(chunks),
        "docs": docs_meta,
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False)
        fh.write("\n")

    words = sorted(c.words for c in chunks)
    n = len(words)
    print(f"docs: {len(docs_meta)}   chunks: {n}")
    if n:
        print(
            f"chunk words: min={words[0]} p50={words[n // 2]} p90={words[int(n * 0.9)]} max={words[-1]}"
        )
        tiny = sum(1 for w in words if w < 40)
        print(f"chunks under 40 words: {tiny} ({tiny / n:.0%})")
    print(f"wrote {CHUNKS_PATH}")
    print(f"wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
