# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Text stored in the symbol index.

Each indexed node contributes one document: its kind, name, signature,
docstring or leading comment, a short body excerpt, file path, and the names
of a few callers and callees. Identifier splitting is applied to that same
text so lexical search can match ``loadEmbedder`` from the words "load
embedder".
"""

from __future__ import annotations

import re
from pathlib import Path

EXCERPT_LINES = 20
EXCERPT_CHARS = 600
DOC_CHARS = 500
SIGNATURE_CHARS = 240
NEIGHBOR_LIMIT = 5
_SKIP_FILE_TYPES = frozenset({"rationale"})
# Only real definitions end the previous symbol. A doc_ref is an ADR/RFC
# mention inside a function, not the next definition.
_BOUNDARY_TYPES = frozenset({"code", "document"})
_PARENT_RELS = {"method": 0, "defines": 1, "contains": 2}
_CALL_RELS = frozenset({"calls", "indirect_call", "call"})
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_LINE = re.compile(r"(\d+)")

# Ordinary English function words. Domain words (name, file, call, return)
# stay, because they are real query terms in this corpus.
STOPWORDS = frozenset({
    "a", "an", "the", "of", "to", "and", "or", "for", "in", "on", "with", "by",
    "from", "that", "this", "is", "are", "be", "as", "at", "it", "its", "into",
    "over", "when", "than", "then", "not", "no", "so", "if", "but", "we", "you",
    "they", "their", "our", "was", "were", "been", "being", "which", "who",
    "what", "where", "how", "does", "do", "did", "can", "could", "should",
    "would", "about", "after", "before", "between", "during", "without",
    "within", "each", "every", "all", "any", "some", "such", "only", "just",
    "also", "more", "most", "other", "same", "these", "those", "there", "here",
    "via", "per", "both", "own",
})


def split_identifier(token: str) -> list[str]:
    """Split ``snake_case``, ``kebab-case``, and ``camelCase`` into words."""
    parts: list[str] = []
    for piece in re.split(r"[_\-\s]+", (token or "").strip()):
        if not piece:
            continue
        found = _CAMEL.findall(piece)
        parts.extend(found or [piece])
    return [part.lower() for part in parts if part]


def query_tokens(text: str, *, limit: int = 32) -> list[str]:
    """Tokens for a lexical query: split identifiers, drop function words."""
    seen: list[str] = []
    have: set[str] = set()
    for raw in _WORD.findall(text or ""):
        pieces = split_identifier(raw)
        use = pieces if len(pieces) > 1 else [raw.lower()]
        for token in use:
            if len(token) < 2 or token in STOPWORDS or token in have:
                continue
            if not token.isalnum():
                continue
            have.add(token)
            seen.append(token)
            if len(seen) >= limit:
                return seen
    return seen


def expand_identifiers(text: str) -> str:
    """Append a ``terms:`` line of split identifiers found in ``text``."""
    extras: list[str] = []
    have: set[str] = set()
    for raw in _WORD.findall(text or ""):
        parts = split_identifier(raw)
        if len(parts) < 2:
            continue
        phrase = " ".join(parts)
        if phrase in have:
            continue
        have.add(phrase)
        extras.append(phrase)
        if len(extras) >= 48:
            break
    if not extras:
        return text
    return text + "\nterms: " + " ".join(extras)


def bare_label(label: str) -> str:
    text = str(label or "").strip()
    if text.endswith("()"):
        text = text[:-2]
    return text.lstrip(".")


def is_file_node(data: dict) -> bool:
    if str(data.get("source_location") or "") != "L1":
        return False
    source = str(data.get("source_file") or "")
    label = str(data.get("label") or "")
    if not source or not label:
        return False
    base = Path(source).name
    return label in {base, source} or label.endswith("/" + base)


def _line_no(loc: object) -> int | None:
    if loc is None:
        return None
    match = _LINE.search(str(loc))
    return int(match.group(1)) if match else None


def _indexable(data: dict) -> bool:
    if not str(data.get("label") or "").strip():
        return False
    if str(data.get("file_type") or "") in _SKIP_FILE_TYPES:
        return False
    if is_file_node(data):
        return False
    return True


def _resolve_source(root: Path | None, source: str, cache: dict[str, Path | None]) -> Path | None:
    if source in cache:
        return cache[source]
    found = _resolve_uncached(root, source)
    cache[source] = found
    return found


def _resolve_uncached(root: Path | None, source: str) -> Path | None:
    if not source:
        return None
    root_resolved = None
    if root is not None:
        try:
            root_resolved = root.resolve()
        except OSError:
            root_resolved = root
    candidates: list[Path] = []
    raw = Path(source)
    if raw.is_absolute():
        candidates.append(raw)
    if root is not None:
        candidates.append(root / source)
        text = source.replace("\\", "/")
        marker = "/" + root.name + "/"
        if marker in text:
            candidates.append(root / text.split(marker, 1)[1])
        parts = Path(text).parts
        # Longest suffix first, so ``graphify/foo.py`` wins over a bare ``foo.py``.
        for index in range(1, min(len(parts), 8)):
            candidates.append(root.joinpath(*parts[index:]))
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        try:
            if not cand.is_file():
                continue
            resolved = cand.resolve()
            if resolved.stat().st_size > 1_000_000:
                return None
        except OSError:
            continue
        if root_resolved is not None:
            try:
                resolved.relative_to(root_resolved)
            except ValueError:
                continue
        return resolved
    return None


def _display_path(root: Path | None, source: str, resolved: Path | None) -> str:
    if resolved is not None and root is not None:
        try:
            return str(resolved.relative_to(root.resolve())).replace("\\", "/")
        except (OSError, ValueError):
            pass
    text = source.replace("\\", "/")
    if root is not None:
        marker = "/" + root.name + "/"
        if marker in text:
            return text.split(marker, 1)[1]
    return text


def _read_lines(path: Path, cache: dict[str, list[str]]) -> list[str]:
    key = str(path)
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    cache[key] = lines
    return lines


def _leading_comments(lines: list[str], index: int) -> list[str]:
    picked: list[str] = []
    cursor = index - 1
    blanks = 0
    while cursor >= 0 and len(picked) < 8 and blanks < 2:
        stripped = lines[cursor].strip()
        if not stripped:
            blanks += 1
            cursor -= 1
            continue
        if stripped.startswith(("#", "//", "/*", "*", "*/")):
            picked.append(stripped.lstrip("/*").rstrip("*/").strip())
            blanks = 0
            cursor -= 1
            continue
        break
    picked.reverse()
    return [line for line in picked if line]


def _signature(lines: list[str], index: int) -> str:
    if index < 0 or index >= len(lines):
        return ""
    acc = lines[index].strip()
    if not acc:
        return ""
    if acc.endswith((":", "{", ";")) or len(acc) > 160:
        return acc[:SIGNATURE_CHARS]
    for extra in lines[index + 1:index + 4]:
        piece = extra.strip()
        if not piece:
            break
        acc = f"{acc} {piece}"
        if acc.endswith((":", "{", ";")) or len(acc) > 200:
            break
    return acc[:SIGNATURE_CHARS]


def _docstring(lines: list[str]) -> tuple[str, int]:
    """Return the docstring starting at ``lines[0]`` and how many lines it used."""
    cursor = 0
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        return "", 0
    stripped = lines[cursor].strip()
    if not stripped.startswith(('"""', "'''")):
        return "", 0
    quote = stripped[:3]
    if stripped.count(quote) >= 2 and len(stripped) > 3:
        text = stripped.strip(quote).strip()
        return text[:DOC_CHARS], cursor + 1
    buf = [stripped.strip(quote)]
    cursor += 1
    while cursor < len(lines):
        row = lines[cursor].strip()
        if quote in row:
            buf.append(row.replace(quote, ""))
            cursor += 1
            break
        buf.append(row)
        cursor += 1
    text = " ".join(part for part in buf if part).strip()
    return text[:DOC_CHARS], cursor


def _slice_source(lines: list[str], start: int | None, end: int | None = None) -> tuple[str, str, str]:
    if not lines or start is None or start < 1 or start > len(lines):
        return "", "", ""
    index = start - 1
    signature = _signature(lines, index)
    comments = _leading_comments(lines, index)
    # `end` is the last line of this definition (the line before the next one).
    last = index + EXCERPT_LINES
    if end is not None and end >= start:
        last = min(last, end)
    window = lines[index:last]
    doc, consumed = _docstring(window[1:])
    body_lines = window[1 + consumed:]
    excerpt = "\n".join(line.rstrip() for line in body_lines).strip()
    if len(excerpt) > EXCERPT_CHARS:
        excerpt = excerpt[:EXCERPT_CHARS].rstrip()
    doc_parts = []
    if comments:
        doc_parts.append(" ".join(comments))
    if doc:
        doc_parts.append(doc)
    return signature, " ".join(doc_parts)[:DOC_CHARS], excerpt


def _kind(data: dict, parent_rel: str | None) -> str:
    if is_file_node(data):
        return "file"
    label = str(data.get("label") or "")
    if parent_rel == "method" or (label.startswith(".") and label.endswith("()")):
        return "method"
    if label.endswith("()"):
        return "function"
    file_type = str(data.get("file_type") or "")
    if file_type and file_type not in {"code", ""}:
        return file_type
    return "symbol"


def _neighbor_names(graph, nids: list, *, limit: int = NEIGHBOR_LIMIT) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for nid in nids:
        if nid not in graph:
            continue
        label = bare_label(graph.nodes[nid].get("label"))
        if not label or label in seen:
            continue
        seen.add(label)
        names.append(label)
    names.sort()
    return names[:limit]


def _qualified(graph, nid, parents: dict, file_nodes: set) -> str:
    parts: list[str] = []
    seen: set = set()
    current = nid
    while current is not None and current not in seen and len(parts) < 4:
        seen.add(current)
        if current not in file_nodes and current in graph:
            label = bare_label(graph.nodes[current].get("label"))
            if label:
                parts.append(label)
        parent = parents.get(current)
        if parent is None or parent[1] in file_nodes:
            break
        current = parent[1]
    parts.reverse()
    return ".".join(parts)


def _is_boundary(data: dict) -> bool:
    if is_file_node(data):
        return False
    return str(data.get("file_type") or "") in _BOUNDARY_TYPES


def _definition_ends(graph) -> dict:
    """Last source line of each definition, so a short symbol does not absorb the next one."""
    grouped: dict[str, list[tuple[int, object]]] = {}
    for nid, data in graph.nodes(data=True):
        if not _is_boundary(data):
            continue
        source = str(data.get("source_file") or "")
        line = _line_no(data.get("source_location"))
        if not source or line is None:
            continue
        grouped.setdefault(source, []).append((line, nid))
    ends: dict = {}
    for rows in grouped.values():
        rows.sort()
        for index, (line, nid) in enumerate(rows):
            if index + 1 < len(rows):
                end = rows[index + 1][0] - 1
                if end < line:
                    end = line
            else:
                end = line + EXCERPT_LINES - 1
            ends[nid] = end
    return ends


def build_documents(graph, root: Path | None = None) -> dict[str, str]:
    """One index document per symbol, keyed by node id.

    Rationale nodes are not indexed on their own. Their text is attached to
    the symbol the ``rationale_for`` edge points at. File nodes are omitted
    because the same path is stored on every symbol in the file.
    """
    parents: dict = {}
    parent_rel: dict = {}
    callers: dict = {}
    callees: dict = {}
    rationales: dict = {}
    file_nodes: set = set()
    for nid, data in graph.nodes(data=True):
        if is_file_node(data):
            file_nodes.add(nid)

    for src, dst, data in graph.edges(data=True):
        rel = str(data.get("relation") or "")
        if rel in _CALL_RELS:
            callees.setdefault(src, [])
            callers.setdefault(dst, [])
            if len(callees[src]) < 24:
                callees[src].append(dst)
            if len(callers[dst]) < 24:
                callers[dst].append(src)
            continue
        if rel == "rationale_for":
            rationales.setdefault(dst, [])
            if len(rationales[dst]) < 4:
                rationales[dst].append(src)
            continue
        if rel in _PARENT_RELS:
            priority = _PARENT_RELS[rel]
            current = parents.get(dst)
            if current is None or priority < current[0]:
                parents[dst] = (priority, src)
                parent_rel[dst] = rel

    source_cache: dict[str, Path | None] = {}
    line_cache: dict[str, list[str]] = {}
    ends = _definition_ends(graph)
    documents: dict[str, str] = {}
    for nid, data in graph.nodes(data=True):
        if not _indexable(data):
            continue
        source = str(data.get("source_file") or "")
        resolved = _resolve_source(root, source, source_cache) if source else None
        lines = _read_lines(resolved, line_cache) if resolved is not None else []
        signature, doc, excerpt = _slice_source(lines, _line_no(data.get("source_location")), ends.get(nid))
        extra_doc = str(data.get("doc") or data.get("signature") or "")
        if not signature and extra_doc and not doc:
            signature = extra_doc[:SIGNATURE_CHARS]
        for other in rationales.get(nid, []):
            if other not in graph:
                continue
            label = str(graph.nodes[other].get("label") or "").strip()
            if label and label not in doc:
                doc = f"{doc} {label}".strip()
        doc = doc[:DOC_CHARS]
        name = bare_label(data.get("label"))
        qualified = _qualified(graph, nid, parents, file_nodes)
        kind = _kind(data, parent_rel.get(nid))
        path = _display_path(root, source, resolved)
        caller_names = _neighbor_names(graph, callers.get(nid, []))
        callee_names = _neighbor_names(graph, callees.get(nid, []))
        rows = [f"kind: {kind}", f"name: {name}"]
        if qualified and qualified != name:
            rows.append(f"qualified: {qualified}")
        if path:
            rows.append(f"file: {path}")
        if signature:
            rows.append(f"signature: {signature}")
        if doc:
            rows.append(f"doc: {doc}")
        if caller_names:
            rows.append("callers: " + ", ".join(caller_names))
        if callee_names:
            rows.append("callees: " + ", ".join(callee_names))
        if excerpt:
            rows.append("code:")
            rows.append(excerpt)
        documents[str(nid)] = expand_identifiers("\n".join(rows))
    return documents
