"""Unit tests for zotero_rag/ingest/zotero_db.py."""

import hashlib
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing

import pytest

from zotero_rag.ingest import zotero_db
from zotero_rag.ingest.zotero_db import ZoteroDatabase, not_indexed
from zotero_rag.models import PathSource, PDFIngestItem, Reference


def test_find_zotero_dir_uses_valid_custom_dir(tmp_path):
    (tmp_path / "zotero.sqlite").touch()
    assert ZoteroDatabase.find_zotero_dir(str(tmp_path)) == str(tmp_path)


def test_find_zotero_dir_raises_when_nothing_found(tmp_path, monkeypatch):
    monkeypatch.setattr("os.path.expanduser", lambda p: str(tmp_path / "nonexistent"))
    with pytest.raises(ValueError, match="Zotero directory not found"):
        ZoteroDatabase.find_zotero_dir(None)


@pytest.mark.parametrize("given", ["mistyped", "empty"])
def test_the_folder_given_is_never_replaced_by_another_zotero(tmp_path, monkeypatch, given):
    (tmp_path / "Zotero").mkdir()
    (tmp_path / "Zotero" / "zotero.sqlite").touch()
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr("os.path.expanduser", lambda p: p.replace("~", str(tmp_path)))
    assert ZoteroDatabase().zotero_dir == str(tmp_path / "Zotero")
    with pytest.raises(FileNotFoundError):
        ZoteroDatabase(str(tmp_path / given))


def test_init_raises_when_database_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        ZoteroDatabase(str(tmp_path))


def _build_zotero_db(db_path, pdf_path):
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE collections (collectionID INTEGER PRIMARY KEY, collectionName TEXT, parentCollectionID INTEGER);
        CREATE TABLE items (itemID INTEGER PRIMARY KEY, key TEXT, libraryID INTEGER DEFAULT 1);
        CREATE TABLE groups (groupID INTEGER PRIMARY KEY, libraryID INTEGER);
        INSERT INTO groups VALUES (7, 2);
        CREATE TABLE itemAttachments (itemID INTEGER PRIMARY KEY, parentItemID INTEGER, path TEXT, contentType TEXT);
        CREATE TABLE itemData (itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT);
        CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY, dateDeleted TEXT);
        CREATE TABLE collectionItems (collectionID INTEGER, itemID INTEGER);
        CREATE TABLE creators (creatorID INTEGER PRIMARY KEY, firstName TEXT, lastName TEXT, fieldMode INTEGER);
        CREATE TABLE creatorTypes (creatorTypeID INTEGER PRIMARY KEY, creatorType TEXT);
        CREATE TABLE itemCreators (itemID INTEGER, creatorID INTEGER, creatorTypeID INTEGER, orderIndex INTEGER);

        INSERT INTO collections VALUES (1, 'My Collection', NULL);

        -- parent item (the paper, holds the title) and its PDF attachment
        INSERT INTO items (itemID, key) VALUES (10, 'PARENTKEY');
        INSERT INTO items (itemID, key) VALUES (11, 'ATTACHKEY');

        INSERT INTO fields VALUES (1, 'title');
        INSERT INTO itemDataValues VALUES (1, 'My Paper Title');
        INSERT INTO itemData VALUES (10, 1, 1);
        INSERT INTO fields VALUES (2, 'date');
        INSERT INTO itemDataValues VALUES (2, '2020-05-00 May 2020');
        INSERT INTO itemData VALUES (10, 2, 2);

        -- two authors, stored out of order, and an editor the citation leaves out
        INSERT INTO creatorTypes VALUES (1, 'author'), (2, 'editor');
        INSERT INTO creators VALUES (1, 'Ethan', 'Perez', 0), (2, 'Patrick', 'Lewis', 0), (3, 'E', 'Editor', 0);
        INSERT INTO itemCreators VALUES (10, 1, 1, 1), (10, 2, 1, 0), (10, 3, 2, 2);

        INSERT INTO collectionItems VALUES (1, 10);
    """)
    conn.execute(
        "INSERT INTO itemAttachments VALUES (11, 10, ?, 'application/pdf')", (pdf_path,)
    )
    conn.commit()
    conn.close()


@pytest.fixture
def zotero_dir(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    _build_zotero_db(str(tmp_path / "zotero.sqlite"), str(pdf_path))
    return tmp_path


def change(folder, *statements):
    with closing(sqlite3.connect(folder / "zotero.sqlite")) as conn:
        for statement in statements:
            conn.execute(statement)
        conn.commit()


def titles(items):
    return [item.title for item in items]


def test_the_collections_are_read_with_their_papers(zotero_dir):
    change(zotero_dir, "INSERT INTO collections VALUES (2, 'Empty', 1)")
    collections, papers, absent = ZoteroDatabase(str(zotero_dir)).read()
    assert collections == [{"id": 1, "name": "My Collection", "parent_id": None}, {"id": 2, "name": "Empty", "parent_id": 1}]
    assert [(item.title, ids) for item, ids in papers] == [("My Paper Title", {1})]
    assert absent == 0


@pytest.fixture
def copies(tmp_path_factory, monkeypatch):
    """Where the copies of the database go."""
    folder = tmp_path_factory.mktemp("copies")
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def contents(folder):
    return {path.name: (path.stat().st_size, path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
            for path in folder.iterdir()}


# Zotero up to 9 keeps a rollback journal, from 10 a write-ahead log; both lock the database for as long as they run.
ZOTERO = """
import sqlite3, sys
zotero = sqlite3.connect(sys.argv[1], isolation_level=None)
zotero.execute("PRAGMA locking_mode = EXCLUSIVE")
zotero.execute(f"PRAGMA journal_mode = {sys.argv[2]}")
zotero.execute("UPDATE itemDataValues SET value = 'Changed just now' WHERE valueID = 1")
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize("journal", ["WAL", "DELETE"])
def test_an_open_zotero_is_read_with_its_latest_change_and_left_as_it_was(zotero_dir, copies, journal):
    with subprocess.Popen([sys.executable, "-c", ZOTERO, zotero_dir / "zotero.sqlite", journal],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as zotero:
        zotero.stdout.readline()
        with (closing(sqlite3.connect(zotero_dir / "zotero.sqlite", timeout=0)) as conn,
              pytest.raises(sqlite3.OperationalError, match="locked")):
            conn.execute("SELECT * FROM items").fetchall()
        before = contents(zotero_dir)
        assert ("zotero.sqlite-wal" in before) == (journal == "WAL")
        assert titles(ZoteroDatabase(str(zotero_dir)).get_items()) == ["Changed just now"]
        assert contents(zotero_dir) == before
        assert list(copies.iterdir()) == []
        zotero.stdin.close()


def test_a_closed_zotero_in_a_read_only_folder_is_read_and_left_as_it_was(zotero_dir, copies):
    change(zotero_dir, "PRAGMA journal_mode = WAL")
    before = contents(zotero_dir)
    (zotero_dir / "zotero.sqlite").chmod(0o444)
    zotero_dir.chmod(0o555)
    try:
        assert titles(ZoteroDatabase(str(zotero_dir)).get_items()) == ["My Paper Title"]
    finally:
        zotero_dir.chmod(0o755)
    assert contents(zotero_dir) == before


@pytest.mark.parametrize("times, outcome", [(1, "read"), (100, "busy")])
def test_a_copy_taken_while_zotero_writes_is_taken_again(zotero_dir, copies, monkeypatch, times, outcome):
    copyfile, taken = zotero_db.shutil.copyfile, []

    def meanwhile(source, copy):
        copyfile(source, copy)
        taken.append(source)
        if len(taken) <= times:
            change(zotero_dir, f"UPDATE itemDataValues SET value = 'Change {len(taken)}' WHERE valueID = 1")
    monkeypatch.setattr(zotero_db.shutil, "copyfile", meanwhile)
    monkeypatch.setattr(zotero_db.time, "sleep", lambda seconds: None)
    database = ZoteroDatabase(str(zotero_dir))
    if outcome == "read":
        assert titles(database.get_items()) == ["Change 1"]
    else:
        with pytest.raises(sqlite3.OperationalError, match="busy"):
            database.get_items()
        assert len(taken) == zotero_db.SNAPSHOT_TRIES
    assert list(copies.iterdir()) == []


def test_a_damaged_or_forbidden_database_is_an_error_and_leaves_no_copy(zotero_dir, copies):
    database = zotero_dir / "zotero.sqlite"
    database.chmod(0)
    with pytest.raises(PermissionError):
        ZoteroDatabase(str(zotero_dir)).read()
    database.chmod(0o644)
    database.write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        ZoteroDatabase(str(zotero_dir)).read()
    assert list(copies.iterdir()) == []


@pytest.mark.parametrize("trashed", [10, 11])  # the paper, or its PDF alone
def test_papers_in_the_trash_are_left_out(zotero_dir, trashed):
    change(zotero_dir, f"INSERT INTO deletedItems VALUES ({trashed}, '2026-01-01')")
    assert ZoteroDatabase(str(zotero_dir)).read()[1:] == ([], 0)


def test_papers_whose_file_is_not_on_this_computer_are_left_out(zotero_dir):
    """Those Zotero keeps, and could download again, are counted."""
    (zotero_dir / "paper.pdf").unlink()
    assert ZoteroDatabase(str(zotero_dir)).read()[1:] == ([], 0)
    change(zotero_dir, "UPDATE itemAttachments SET path = 'storage:paper.pdf'")
    assert ZoteroDatabase(str(zotero_dir)).read()[1:] == ([], 1)


def test_a_pdf_with_no_title_is_named_after_its_file(zotero_dir):
    change(zotero_dir, "DELETE FROM itemData WHERE fieldID = 1")
    assert titles(ZoteroDatabase(str(zotero_dir)).get_items()) == ["paper"]


@pytest.fixture
def paper(tmp_path):
    def make(title, content):
        path = tmp_path / f"{title} {content}.pdf"
        path.write_text(content)
        return PDFIngestItem(title, PathSource(str(path)))
    return make


def test_a_paper_is_new_only_if_neither_its_title_nor_its_file_is_indexed(paper):
    indexed = [{"title": "Known", "pdf_hash": hashlib.sha256(b"known").hexdigest()}]
    items = [paper("Known", "other bytes"), paper("Other title", "known"), paper("New", "new")]
    assert titles(not_indexed(items, indexed)) == ["New"]


def test_two_pdfs_of_one_paper_and_two_copies_of_one_pdf_are_offered_once(paper):
    items = [paper("Paper", "article"), paper("Paper", "supplement"), paper("Copy", "article"), paper("New", "new")]
    assert titles(not_indexed(items, [])) == ["Paper", "New"]


def test_a_file_that_cannot_be_read_is_offered_so_that_indexing_names_it(paper):
    items = [paper("A", "a"), paper("B", "b")]
    for item in items:
        zotero_db.Path(item.source.path).unlink()
    assert not_indexed(items, []) == items


def test_a_file_is_read_again_only_if_it_changes(paper, monkeypatch):
    read = []
    hash_file = zotero_db.compute_file_hash
    monkeypatch.setattr(zotero_db, "compute_file_hash", lambda path: read.append(path) or hash_file(path))
    item = paper("New", "new")
    not_indexed([item], [])
    not_indexed([item], [])
    assert len(read) == 1
    zotero_db.Path(item.source.path).write_text("changed")
    assert not_indexed([item], [{"title": "x", "pdf_hash": hashlib.sha256(b"changed").hexdigest()}]) == []


def test_get_items_from_library(zotero_dir):
    db = ZoteroDatabase(str(zotero_dir))
    items = db.get_items()
    assert len(items) == 1
    assert items[0].title == "My Paper Title"
    assert items[0].source.path == str(zotero_dir / "paper.pdf")
    assert items[0].reference == Reference(["Lewis", "Perez"], "2020", zotero_key="ATTACHKEY")


@pytest.mark.parametrize("date", ["0000-00-00 in press", "0000-05-00 May"])
def test_a_year_zotero_does_not_know_is_none(zotero_dir, date):
    conn = sqlite3.connect(zotero_dir / "zotero.sqlite")
    conn.execute("UPDATE itemDataValues SET value = ? WHERE valueID = 2", (date,))
    conn.commit()
    conn.close()
    [item] = ZoteroDatabase(str(zotero_dir)).get_items()
    assert item.reference.year is None


def test_a_group_library_item_links_into_its_group(zotero_dir):
    conn = sqlite3.connect(zotero_dir / "zotero.sqlite")
    conn.execute("UPDATE items SET libraryID = 2")
    conn.commit()
    conn.close()
    [item] = ZoteroDatabase(str(zotero_dir)).get_items()
    assert item.reference.zotero_link(page=1) == "zotero://open-pdf/groups/7/items/ATTACHKEY?page=1"


def test_get_items_from_collection(zotero_dir):
    change(zotero_dir, "INSERT INTO items (itemID, key) VALUES (20, 'OUTSIDE')",
           f"INSERT INTO itemAttachments VALUES (20, NULL, '{zotero_dir / 'paper.pdf'}', 'application/pdf')")
    assert len(ZoteroDatabase(str(zotero_dir)).get_items()) == 2
    db = ZoteroDatabase(str(zotero_dir))
    items = db.get_items(collection_name="My Collection")
    assert len(items) == 1
    assert items[0].title == "My Paper Title"


def test_get_items_raises_for_unknown_collection(zotero_dir):
    db = ZoteroDatabase(str(zotero_dir))
    with pytest.raises(ValueError, match="not found"):
        db.get_items(collection_name="Nonexistent")
