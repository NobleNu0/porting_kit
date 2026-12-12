"""liftcore: tiers, the ledger helpers and the provenance report."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from liftcore import ledger, progress, tiers  # noqa: E402


def test_evidence_vocabulary():
    assert set(tiers.WIN64_EVIDENCE) <= set(tiers.EVIDENCE_KINDS)
    assert set(tiers.SYSV_EVIDENCE) <= set(tiers.EVIDENCE_KINDS)
    assert tiers.EVIDENCE_KINDS[-1] == "none" and len(set(tiers.EVIDENCE_KINDS)) == len(tiers.EVIDENCE_KINDS)
    assert set(tiers.EVIDENCE_RANK) == set(tiers.EVIDENCE_KINDS)
    assert tiers.rank("smt_bin_equiv") > tiers.rank("diff_win64_linked") > tiers.rank("diff_win64") > tiers.rank("none")


@pytest.mark.parametrize("kind, evidence, kill, msg", [
    ("lifted", "diff_sysv", 0.5, "kill_rate"),
    ("lifted", "none", 1.0, "without verified evidence"),
    ("lifted", "made_up", 1.0, "without verified evidence"),
    ("guessed", "diff_sysv", 1.0, "body_kind"),
])
def test_check_commit_refuses(kind, evidence, kill, msg):
    with pytest.raises(tiers.LedgerRefusal, match=msg):
        tiers.check_commit("f", kind, evidence, kill)
    # Callers written against either exception type still catch it.
    with pytest.raises(RuntimeError):
        tiers.check_commit("f", kind, evidence, kill)
    with pytest.raises(ValueError):
        tiers.check_commit("f", kind, evidence, kill)


def test_check_commit_accepts():
    tiers.check_commit("f", "deobfuscated", "obj_identical", 0.0)  # a proof needs no kill rate
    tiers.check_commit("f", "lifted", "diff_win64", None, allowed=tiers.WIN64_EVIDENCE)
    with pytest.raises(tiers.LedgerRefusal):
        tiers.check_commit("f", "lifted", "diff_sysv", None, allowed=tiers.WIN64_EVIDENCE)


def test_provenance_columns_migrate_an_old_ledger(tmp_path):
    conn = sqlite3.connect(tmp_path / "db.sqlite")
    conn.execute("CREATE TABLE functions (rva INTEGER PRIMARY KEY, size INTEGER)")
    conn.execute("CREATE TABLE verification_ledger (rva INTEGER PRIMARY KEY, tier TEXT)")
    conn.executemany("INSERT INTO functions VALUES (?, ?)", [(0x10, 8), (0x20, 4), (0x30, 2)])
    conn.executemany("INSERT INTO verification_ledger VALUES (?, ?)", [(0x10, "diff_win64"), (0x20, "smt_bin_equiv")])
    ledger.ensure_provenance_columns(conn)
    ledger.ensure_provenance_columns(conn)  # idempotent
    assert conn.execute("SELECT body_kind, evidence, reference, rewrite_group FROM verification_ledger WHERE rva = 16"
                        ).fetchone() == ("lifted", "diff_win64", "original", "")
    doc = progress.provenance(conn, addr="rva")
    assert doc["with_evidence"] == 2 and doc["with_evidence_bytes"] == 12 and doc["without_evidence"] == 1
    assert doc["by_body_kind"] == {"lifted": {"diff_win64": 1, "smt_bin_equiv": 1}}
    text = "\n".join(progress.format_provenance(doc))
    assert "with evidence: 2 (66.7%, 85.7% of bytes); without: 1" in text


def test_provenance_without_a_ledger(tmp_path):
    conn = sqlite3.connect(tmp_path / "db.sqlite")
    conn.execute("CREATE TABLE functions (va INTEGER PRIMARY KEY, size INTEGER)")
    ledger.ensure_provenance_columns(conn)  # no ledger table: nothing to do
    assert progress.provenance(conn)["without_evidence"] == 0


def test_json_ledger_round_trip(tmp_path, monkeypatch):
    path = tmp_path / "verified_ledger.json"
    assert ledger.load_json_ledger(path, "va") == {}
    path.write_text("not json")
    assert ledger.load_json_ledger(path, "va") == {}
    rows = [{"va": "0x00000020", "tier": "b"}, {"va": "0x0000000A", "tier": "a"}]
    ledger.write_json_ledger(path, rows, "va")
    assert [r["tier"] for r in json.loads(path.read_text())] == ["a", "b"]
    assert set(ledger.load_json_ledger(path, "va")) == {"0x00000020", "0x0000000a"}
    monkeypatch.setattr(ledger, "ROW_PER_LINE_OVER", 1)
    ledger.write_json_ledger(path, rows, "va")
    assert path.read_text().splitlines()[1] == '{"va":"0x0000000A","tier":"a"},'
    assert not path.with_name(path.name + ".tmp").exists()


def test_sha256_file(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert ledger.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
