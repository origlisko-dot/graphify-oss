# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""SQLite FTS5 lexical index over the same documents the ANN index embeds."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from graphify.cartograph_text import query_tokens


def _create_table(con: sqlite3.Connection) -> None:
    con.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5("
        "nid UNINDEXED, body, tokenize = 'porter unicode61')"
    )


class LexicalIndex:
    """BM25 over symbol documents. A missing file means an empty index."""

    def __init__(self, path: Path | None):
        self.path = path
        self._memory: sqlite3.Connection | None = None
        if path is None:
            self._memory = sqlite3.connect(":memory:")
            _create_table(self._memory)

    def _connect(self, *, readonly: bool = False) -> sqlite3.Connection | None:
        if self._memory is not None:
            return self._memory
        if self.path is None:
            return None
        if readonly and not self.path.is_file():
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path)
        con.execute("PRAGMA busy_timeout=3000")
        if not readonly:
            con.execute("PRAGMA journal_mode=WAL")
        _create_table(con)
        return con

    def _close(self, con: sqlite3.Connection | None) -> None:
        if con is not None and con is not self._memory:
            con.close()

    def count(self) -> int:
        con = self._connect(readonly=True)
        if con is None:
            return 0
        try:
            row = con.execute("SELECT count(*) FROM docs").fetchone()
            return int(row[0]) if row else 0
        except sqlite3.OperationalError:
            return 0
        finally:
            self._close(con)

    def rebuild(self, docs: dict[str, str]) -> None:
        if self.path is None:
            assert self._memory is not None
            self._fill(self._memory, docs, replace=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".db.tmp")
        if temporary.exists():
            temporary.unlink()
        con = sqlite3.connect(temporary)
        try:
            _create_table(con)
            self._fill(con, docs, replace=False)
        finally:
            con.close()
        temporary.replace(self.path)
        # A WAL beside the replaced file would hide the new rows from readers.
        for side in (
            self.path.with_name(self.path.name + "-wal"),
            self.path.with_name(self.path.name + "-shm"),
        ):
            if side.exists():
                side.unlink()

    def _fill(self, con: sqlite3.Connection, docs: dict[str, str], *, replace: bool) -> None:
        if replace:
            con.execute("DELETE FROM docs")
        con.executemany(
            "INSERT INTO docs(nid, body) VALUES (?, ?)",
            [(nid, body) for nid, body in docs.items() if body],
        )
        con.commit()

    def upsert_many(self, rows: list[tuple[str, str]]) -> None:
        if not rows:
            return
        con = self._connect()
        if con is None:
            return
        try:
            for nid, body in rows:
                con.execute("DELETE FROM docs WHERE nid = ?", (nid,))
                if body:
                    con.execute("INSERT INTO docs(nid, body) VALUES (?, ?)", (nid, body))
            con.commit()
        finally:
            self._close(con)

    def delete_many(self, nids: list[str]) -> None:
        if not nids:
            return
        con = self._connect()
        if con is None:
            return
        try:
            con.executemany("DELETE FROM docs WHERE nid = ?", [(nid,) for nid in nids])
            con.commit()
        finally:
            self._close(con)

    def search(self, query: str, limit: int = 50) -> list[str]:
        tokens = query_tokens(query)
        if not tokens or limit <= 0:
            return []
        match = " OR ".join(f'"{token}"' for token in tokens)
        con = self._connect(readonly=True)
        if con is None:
            return []
        try:
            rows = con.execute(
                "SELECT nid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs) LIMIT ?",
                (match, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            self._close(con)
        return [str(row[0]) for row in rows]

    def fetch(self, nids: list[str]) -> dict[str, str]:
        if not nids:
            return {}
        con = self._connect(readonly=True)
        if con is None:
            return {}
        try:
            marks = ",".join("?" for _ in nids)
            rows = con.execute(
                f"SELECT nid, body FROM docs WHERE nid IN ({marks})",
                list(nids),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        finally:
            self._close(con)
        return {str(row[0]): str(row[1] or "") for row in rows}
