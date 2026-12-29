"""The papers in a Zotero library, read from a copy of its database: Zotero's own files are never opened for writing."""

import functools
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from zotero_rag.ingest.pdf_utils import compute_file_hash
from zotero_rag.models import PathSource, PDFIngestItem, Reference

logger = logging.getLogger(__name__)

SNAPSHOT_TRIES = 5  # copies of the database, 0.1 s apart, before giving up on a busy Zotero


def _field(cursor: sqlite3.Cursor, item_id: int, name: str) -> str | None:
    """One field of a Zotero item (title, date, ...), or None if it has none."""
    cursor.execute(
        "SELECT v.value FROM itemData d "
        "JOIN itemDataValues v ON d.valueID = v.valueID "
        "JOIN fields f ON d.fieldID = f.fieldID "
        "WHERE d.itemID = ? AND f.fieldName = ?",
        (item_id, name))
    row = cursor.fetchone()
    return str(row[0]).strip() if row and row[0] else None


def _reference(cursor: sqlite3.Cursor, item_id: int, attachment_key: str,
               library_id: int) -> Reference:
    """The item's authors and year as Zotero holds them, curated by the user.

    Zotero stores a date as "2020-05-00 May 2020": the year leads, "0000" if unknown. An
    attachment in a group library is linked through its group, not "library".
    """
    cursor.execute("SELECT groupID FROM groups WHERE libraryID = ?", (library_id,))
    group = cursor.fetchone()
    cursor.execute(
        "SELECT c.lastName FROM itemCreators ic "
        "JOIN creators c ON ic.creatorID = c.creatorID "
        "JOIN creatorTypes t ON ic.creatorTypeID = t.creatorTypeID "
        "WHERE ic.itemID = ? AND t.creatorType = 'author' ORDER BY ic.orderIndex",
        (item_id,))
    authors = [name for (name,) in cursor.fetchall() if name]
    date = _field(cursor, item_id, "date") or ""
    year = date[:4] if date[:4].isdigit() and date[:4] != "0000" else None
    return Reference(authors, year, zotero_key=attachment_key,
                     zotero_library=f"groups/{group[0]}" if group else "library")


class ZoteroDatabase:
    """Handles interaction with the Zotero SQLite database."""
    
    @staticmethod
    def find_zotero_dir(custom_dir: str | None = None) -> str:
        """The Zotero data directory: the one given, right or wrong, else the first found in the usual places."""
        if custom_dir:
            return custom_dir
        possible_paths = [
            os.path.expanduser(p) 
            for p in ["~/Zotero", "~/Documents/Zotero", "~/.zotero"]
        ]
        for path in possible_paths:
            if os.path.exists(path) and os.path.exists(os.path.join(path, 'zotero.sqlite')):
                return path
        raise ValueError("Zotero directory not found. Please specify zotero_data_dir")
    
    def __init__(self, zotero_data_dir: str | None = None):
        """Initialize Zotero database connection.
        
        Args:
            zotero_data_dir: Path to Zotero data directory. If None, auto-detect.
        """
        self.zotero_dir = self.find_zotero_dir(zotero_data_dir)
        self.storage_dir = os.path.join(self.zotero_dir, 'storage')
        self.db_path = os.path.join(self.zotero_dir, 'zotero.sqlite')
        
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Zotero database not found at {self.db_path}")

    def _stats(self) -> dict[str, tuple[int, int]]:
        """Time and size of the database and of the files with its latest changes, by suffix."""
        found = {}
        for suffix in ("", "-wal", "-journal"):
            try:
                stat = os.stat(self.db_path + suffix)
            except FileNotFoundError:
                continue
            found[suffix] = stat.st_mtime_ns, stat.st_size
        return found

    def _copy(self, copy: str) -> None:
        """Copy the database to ``copy``, again if Zotero wrote to it meanwhile: such a copy may be broken."""
        for _ in range(SNAPSHOT_TRIES):
            before = self._stats()
            for suffix in ("", "-wal", "-journal"):
                Path(copy + suffix).unlink(missing_ok=True)
            try:
                for suffix in before:
                    shutil.copyfile(self.db_path + suffix, copy + suffix)
            except FileNotFoundError:  # one that Zotero has just removed
                continue
            if self._stats() == before:
                return
            time.sleep(0.1)
        raise sqlite3.OperationalError("Zotero is busy: try again.")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection to a copy of the database, deleted when the ``with`` block exits.

        Zotero locks its database while it is open. Reading past the lock would miss
        the latest changes, which are in the ``-wal`` file.
        """
        with tempfile.TemporaryDirectory() as folder:
            copy = os.path.join(folder, "zotero.sqlite")
            self._copy(copy)
            with closing(sqlite3.connect(copy)) as conn:
                yield conn

    def _attachment_path(self, key: str, path: str) -> str:
        """An attachment's file: ``storage:name`` lives in the attachment's storage folder."""
        if path.startswith('storage:'):
            return os.path.join(self.storage_dir, key, path.replace('storage:', ''))
        return path

    def _papers(self, conn: sqlite3.Connection) -> tuple[list[tuple[PDFIngestItem, set[int]]], int]:
        """The PDFs on this computer and not in Zotero's trash, each with the ids of its collections, oldest first.

        Then how many more Zotero could download here.
        """
        cursor = conn.cursor()
        collections: dict[int, set[int]] = {}
        for collection_id, item_id in cursor.execute("SELECT collectionID, itemID FROM collectionItems"):
            collections.setdefault(item_id, set()).add(collection_id)
        cursor.execute("""
            SELECT key, path, sourceItemID, libraryID FROM (
                SELECT i.itemID, i.key, ia.path, COALESCE(ia.parentItemID, i.itemID) AS sourceItemID, i.libraryID
                FROM items i
                JOIN itemAttachments ia ON i.itemID = ia.itemID
                WHERE ia.contentType = 'application/pdf'
                AND ia.path IS NOT NULL)
            WHERE itemID NOT IN (SELECT itemID FROM deletedItems)
            AND sourceItemID NOT IN (SELECT itemID FROM deletedItems)
            ORDER BY itemID
            """)
        papers, absent = [], 0
        for key, path, src_id, library_id in cursor.fetchall():
            pdf_path = self._attachment_path(key, path)
            if os.path.exists(pdf_path):
                papers.append((PDFIngestItem(
                    title=_field(cursor, src_id, "title") or Path(pdf_path).stem,
                    source=PathSource(pdf_path),
                    reference=_reference(cursor, src_id, key, library_id)), collections.get(src_id, set())))
            elif path.startswith("storage:"):
                absent += 1
        return papers, absent

    def read(self) -> tuple[list[dict], list[tuple[PDFIngestItem, set[int]]], int]:
        """The collections ('id', 'name', 'parent_id'), then what ``_papers`` gives."""
        with self._connect() as conn:
            rows = conn.execute("SELECT collectionID, collectionName, parentCollectionID FROM collections").fetchall()
            return [{'id': r[0], 'name': r[1], 'parent_id': r[2]} for r in rows], *self._papers(conn)

    def get_items(self, collection_name: str | None = None) -> list[PDFIngestItem]:
        """Get PDF items from Zotero library or a specific collection.

        Args:
            collection_name: Name of the collection to filter by. If None, get all items.

        Returns:
            List of PDFIngestItem objects with title and source.
        """
        with self._connect() as conn:
            papers, _ = self._papers(conn)
            if not collection_name:
                return [item for item, _ in papers]
            row = conn.execute("SELECT collectionID FROM collections WHERE collectionName = ?",
                               (collection_name,)).fetchone()
            if not row:
                raise ValueError(f"Collection '{collection_name}' not found.")
            return [item for item, collections in papers if row[0] in collections]


def file_state(path: str) -> tuple[str, int, int]:
    """The file as it is now: its path, time and size, both 0 if it is gone."""
    try:
        stat = os.stat(path)
    except OSError:
        return path, 0, 0
    return path, stat.st_mtime_ns, stat.st_size


@functools.cache
def _file_hash(path: str, mtime_ns: int, size: int) -> str:
    """The file's hash, computed again only if the file changes."""
    return compute_file_hash(path)


def not_indexed(items: list[PDFIngestItem], indexed: list[dict]) -> list[PDFIngestItem]:
    """The papers new both by title and by file to ``indexed`` (see ``list_indexed_pdfs``) and to each other.

    The index refuses a second paper with a title or a file it has: offered here, it
    would be offered for ever.
    """
    titles = {paper["title"] for paper in indexed}
    hashes = {paper["pdf_hash"] for paper in indexed}
    new = []
    for item in items:
        if item.title in titles:
            continue
        try:
            pdf_hash = _file_hash(*file_state(item.source.path))
        except OSError:
            pdf_hash = None  # new: indexing it tells the user why it cannot be read
        if pdf_hash in hashes:
            continue
        new.append(item)
        titles.add(item.title)
        if pdf_hash:
            hashes.add(pdf_hash)
    return new
