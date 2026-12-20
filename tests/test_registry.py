import json
import sqlite3
import sys
from contextlib import closing

import pytest

from src import registry


def test_queries_refresh_and_keep_sources_separate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "data/PRING/runs/a/wave01"
    run.mkdir(parents=True)
    (run / "result.json").write_text('{"wave":1,"submitted":2,"valid":1,"hits":1,"rows":["private"]}')
    library = tmp_path / "literature"
    library.mkdir()
    (library / "README.md").write_text("## Topic (`literature/ppi/`)\n| `x.pdf` | Study | 2026 | doi | Reviewed |")

    def query(*args):
        monkeypatch.setattr(sys, "argv", ["registry", *args])
        registry.main()
        return json.loads(capsys.readouterr().out)

    assert query("results", "search", "Reviewed") == []
    (record,) = query("results", "search", "PRING")
    assert query("results", "show", record["path"])["details"] == {"wave": 1, "submitted": 2, "valid": 1, "hits": 1}
    (paper,) = query("literature", "search", "reviewed")
    assert paper["path"] == "literature/ppi/x.pdf"
    assert not query("literature", "show", paper["path"])["details"]["available"]
    (run / "result.json").unlink()
    assert query("results", "build") == {}


def test_bad_source_preserves_previous_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "data/MUS22T/runs/b"
    run.mkdir(parents=True)
    summary = run / "summary.json"
    summary.write_text('{"pairs": 2}')
    with closing(sqlite3.connect(":memory:")) as db:
        registry.refresh(db, registry.results)
        summary.write_text("{")
        with pytest.raises(json.JSONDecodeError):
            registry.refresh(db, registry.results)
        assert db.execute("SELECT details FROM records").fetchone() == ('{"pairs": 2}',)
