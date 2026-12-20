"""Rebuild or query the local experiment and literature indexes from the repository root."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def results():
    for benchmark in ("PRING", "MUS22T"):
        root = Path("data", benchmark, "runs")
        for path in sorted(root.rglob("run.json")):
            run = json.loads(path.read_text())
            yield path, "run", run.get("model", ""), run
        for path in sorted(root.rglob("summary.json")):
            yield path, "summary", path.parent.name, json.loads(path.read_text())
        for prefix in ("round", "wave"):
            for path in sorted(root.glob(f"**/{prefix}*/result.json")):
                record = json.loads(path.read_text())
                if "hits" in record:
                    yield (
                        path,
                        "discovery",
                        path.parent.name,
                        {k: record[k] for k in (prefix, "submitted", "valid", "hits")},
                    )
    for path in sorted(Path("results").glob("*/summary.html")):
        yield path, "report", path.parent.name, {"text": path.read_text()}


def literature():
    library = Path("literature")
    folder = library
    index = library / "README.md"
    if index.exists():
        for line in index.read_text().splitlines():
            if line.startswith("## ") and "`literature/" in line:
                folder = Path(line.split("`")[1])
            if line.startswith("| `") and ".pdf" in line:
                file, title, venue, identifier, review = (v.strip(" `") for v in line.strip("|").split("|"))
                path = (library if "/" in file else folder) / file
                yield (
                    path,
                    "paper",
                    title,
                    {"venue": venue, "identifier": identifier, "review": review, "available": path.is_file()},
                )
    for path in [Path("docs/literature.md"), *sorted(Path("docs/research-reports").rglob("*.md"))]:
        if path.is_file() and "instruction-audit" not in path.parts:
            text = path.read_text()
            yield path, "review", text.partition("\n")[0].lstrip("# "), {"text": text}


SOURCES = {"results": results, "literature": literature}


def refresh(db, source):
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS records(path TEXT PRIMARY KEY, kind TEXT, title TEXT, details TEXT)")
        db.execute("DELETE FROM records")
        db.executemany(
            "INSERT INTO records VALUES (?, ?, ?, ?)",
            (
                (p.as_posix(), kind, title, json.dumps(details, ensure_ascii=False))
                for p, kind, title, details in source()
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", choices=SOURCES)
    parser.add_argument("action", choices=("build", "search", "show"))
    parser.add_argument("query", nargs="?")
    args = parser.parse_args()
    if (args.action == "build") != (args.query is None):
        parser.error("search needs a topic, show needs a path, and build takes no query")
    folder = Path(args.registry)
    folder.mkdir(exist_ok=True)
    with closing(sqlite3.connect(folder / "registry.sqlite")) as db:
        db.row_factory = sqlite3.Row
        refresh(db, SOURCES[args.registry])
        if args.action == "build":
            result = dict(db.execute("SELECT kind, count(*) FROM records GROUP BY kind"))
        elif args.action == "search":
            rows = db.execute(
                "SELECT path, kind, title FROM records WHERE instr(lower(path || ' ' || title || ' ' || details), "
                "lower(?)) ORDER BY kind, path",
                (args.query,),
            )
            result = [dict(row) for row in rows]
        else:
            row = db.execute("SELECT * FROM records WHERE path = ?", (args.query,)).fetchone()
            if row is None:
                parser.error(f"unknown path: {args.query}")
            result = dict(row) | {"details": json.loads(row["details"])}
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
