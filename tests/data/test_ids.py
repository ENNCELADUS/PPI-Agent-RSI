import gzip

from src.data import ids


def test_identity_keeps_every_gene_and_falls_back_to_string_then_accession(tmp_path, monkeypatch):
    monkeypatch.setattr(ids, "IDMAP", tmp_path / "ids.gz")
    monkeypatch.setattr(ids, "STRING_ALIAS", tmp_path / "aliases.gz")
    with gzip.open(ids.IDMAP, "wt") as f:
        f.write("A\tGeneID\t1\nA\tGeneID\t2\nA\tSTRING\tS1\nB\tSTRING\tS2\n")
    with gzip.open(ids.STRING_ALIAS, "wt") as f:
        f.write("S1\tentrez\t3\nS1\talias\tC\n")
    mapping = ids.IdMap()
    assert mapping.acc_nodes("A-2") == mapping.acc_nodes("C") == mapping.ensp_nodes("S1") == {"g1", "g2", "g3"}
    assert mapping.acc_nodes("B") == {"S2"}
    assert mapping.acc_nodes("D") == {"D"}
