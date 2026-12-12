"""Ledger provenance, the progress report, and override-manifest admission (roadmap 1.1 and 1.2)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

OLD_LEDGER = """
CREATE TABLE functions (va INTEGER PRIMARY KEY, end_va INTEGER, size INTEGER, name TEXT, status TEXT,
                        verified_method TEXT);
CREATE TABLE verification_ledger (
    va INTEGER PRIMARY KEY, func_name TEXT NOT NULL, tier TEXT NOT NULL, status TEXT NOT NULL,
    src_file TEXT NOT NULL, src_sha256 TEXT NOT NULL, bin_sha256 TEXT NOT NULL, compiler_flags TEXT NOT NULL,
    max_ulp INTEGER NOT NULL, kill_rate REAL NOT NULL, test_count INTEGER NOT NULL, verified_at TEXT NOT NULL
);
"""


def _body(va: int, extra: str = "") -> str:
    return (f'extern "C" SVM_SYSV_ABI uint64_t svm_va_{va:08x}(uint64_t rdi) {{\n'
            f"    return rdi + {va}ULL;{extra}\n}}\n")


@pytest.fixture
def work(tmp_path):
    db = tmp_path / "index.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(OLD_LEDGER)
    for va in (0x1000, 0x2000, 0x3000, 0x4000):
        conn.execute("INSERT INTO functions VALUES (?,?,?,?,?,?)", (va, va + 0x40, 0x40, f"sub_{va:08x}", "unverified", None))
    conn.execute(
        "INSERT INTO verification_ledger VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (0x1000, "sub_00001000", "diff_sysv", "pass", "old.cpp", "x", "y", "", 0, 0.9, 16, "t"),
    )
    conn.commit()
    conn.close()
    binf = tmp_path / "target.elf"
    binf.write_bytes(b"\x7fELF" + b"\0" * 60)
    (tmp_path / "shards" / "overrides").mkdir(parents=True)
    return tmp_path, db, binf


def _commit(work, results):
    from sysvmatch.ledger import commit_report

    root, db, binf = work
    return commit_report(str(db), {"suite": "t", "results": results}, str(binf), str(root))


def test_old_ledger_gains_provenance_columns(work):
    from sysvmatch.ledger import ensure_ledger_schema

    _root, db, _b = work
    conn = sqlite3.connect(db)
    ensure_ledger_schema(conn)
    row = conn.execute("SELECT body_kind, evidence, reference, rewrite_group FROM verification_ledger").fetchone()
    conn.close()
    assert row == ("lifted", "diff_sysv", "original", "")


def test_commit_records_body_kind_and_evidence(work):
    root, db, _b = work
    ov = root / "shards" / "overrides" / "camera.cpp"
    ov.write_text(_body(0x2000) + _body(0x3000), encoding="utf-8")
    n = _commit(work, [
        {"va": "0x2000", "func_name": "cam_a", "tier": "parity", "status": "pass", "kill_rate": 0.9,
         "src_file": "shards/overrides/camera.cpp", "body_kind": "rewritten", "rewrite_group": "camera",
         "reference": "original"},
        {"va": "0x3000", "func_name": "cam_b", "tier": "obj_identical", "status": "pass", "kill_rate": 0.0,
         "src_file": "shards/overrides/camera.cpp", "body_kind": "rewritten", "rewrite_group": "camera"},
    ])
    assert n == 2
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT va, body_kind, evidence, rewrite_group, src_sha256 FROM verification_ledger "
                        "WHERE va IN (8192, 12288) ORDER BY va").fetchall()
    conn.close()
    sha = hashlib.sha256(ov.read_bytes()).hexdigest()
    assert rows == [(0x2000, "rewritten", "parity", "camera", sha), (0x3000, "rewritten", "obj_identical", "camera", sha)]
    ledger_json = json.loads((root / "verified_ledger.json").read_text())
    assert {e["va"]: e["body_kind"] for e in ledger_json}["0x00002000"] == "rewritten"


def test_commit_rejects_weak_or_missing_evidence(work):
    root, _db, _b = work
    (root / "a.cpp").write_text(_body(0x2000), encoding="utf-8")
    base = {"va": "0x2000", "func_name": "f", "status": "pass", "src_file": "a.cpp"}
    with pytest.raises(RuntimeError, match="kill_rate"):
        _commit(work, [dict(base, tier="diff_sysv", kill_rate=0.5)])
    with pytest.raises(RuntimeError, match="without verified evidence"):
        _commit(work, [dict(base, tier="none", kill_rate=1.0)])
    with pytest.raises(RuntimeError, match="body_kind"):
        _commit(work, [dict(base, tier="diff_sysv", kill_rate=1.0, body_kind="handwritten")])


def test_progress_matrix(work):
    from sysvmatch.progress import format_progress, progress

    root, db, _b = work
    (root / "a.cpp").write_text(_body(0x2000), encoding="utf-8")
    _commit(work, [{"va": "0x2000", "func_name": "f", "tier": "parity", "status": "pass", "kill_rate": 1.0,
                    "src_file": "a.cpp", "body_kind": "rewritten", "rewrite_group": "g"}])
    doc = progress(db)
    assert doc["functions"] == 4 and doc["with_evidence"] == 2 and doc["without_evidence"] == 2
    assert doc["by_body_kind"] == {"lifted": {"diff_sysv": 1}, "rewritten": {"parity": 1}}
    assert doc["rewrite_groups"] == {"g": 1}
    text = format_progress(doc)
    assert "rewritten" in text and "parity" in text


def _manifest(root: Path, bodies: list[dict]) -> None:
    (root / "shards" / "overrides" / "overrides.json").write_text(json.dumps({"version": 1, "bodies": bodies}))


def test_manifest_validation(work):
    from sysvmatch.overrides import load_manifest

    root, _db, _b = work
    d = root / "shards" / "overrides"
    (d / "r.cpp").write_text(_body(0x2000), encoding="utf-8")
    assert load_manifest(root / "shards") == []
    _manifest(root, [{"va": "0x2000", "kind": "relift", "file": "r.cpp"}])
    [b] = load_manifest(root / "shards")
    assert (b.va, b.kind, b.group) == (0x2000, "relift", "")
    for bad, msg in (
        ([{"va": "0x3000", "kind": "relift", "file": "r.cpp"}], "does not define"),
        ([{"va": "0x2000", "kind": "patch", "file": "r.cpp"}], "kind"),
        ([{"va": "0x2000", "kind": "relift", "file": "missing.cpp"}], "not found"),
        ([{"va": "0x2000", "kind": "relift", "file": "r.cpp", "group": "g"}], "only rewrites"),
    ):
        _manifest(root, bad)
        with pytest.raises(ValueError, match=msg):
            load_manifest(root / "shards")


def test_admission_rules(work):
    from sysvmatch.overrides import admit, load_ledger, load_manifest

    root, db, _b = work
    d = root / "shards" / "overrides"
    (d / "relift.cpp").write_text(_body(0x1000, " // relifted"), encoding="utf-8")
    (d / "camera.cpp").write_text(_body(0x2000) + _body(0x3000), encoding="utf-8")
    (d / "solo.cpp").write_text(_body(0x4000), encoding="utf-8")
    _manifest(root, [
        {"va": "0x1000", "kind": "relift", "file": "relift.cpp"},
        {"va": "0x2000", "kind": "rewrite", "group": "camera", "file": "camera.cpp"},
        {"va": "0x3000", "kind": "rewrite", "group": "camera", "file": "camera.cpp"},
        {"va": "0x4000", "kind": "rewrite", "file": "solo.cpp"},
    ])
    bodies = load_manifest(root / "shards")
    # Only one camera member and the solo rewrite are proven; the old 0x1000 entry is for other source text.
    _commit(work, [
        {"va": "0x2000", "func_name": "a", "tier": "parity", "status": "pass", "kill_rate": 1.0,
         "src_file": "shards/overrides/camera.cpp", "body_kind": "rewritten", "rewrite_group": "camera"},
        {"va": "0x4000", "func_name": "s", "tier": "parity", "status": "pass", "kill_rate": 1.0,
         "src_file": "shards/overrides/solo.cpp", "body_kind": "rewritten"},
    ])
    ledger = load_ledger(db)
    hybrid = admit(bodies, ledger, complete=False)
    assert hybrid.vas == {0x4000}
    why = {b.va: w for b, w in hybrid.rejected}
    assert why[0x1000] == "ledger entry is for different source text"
    assert why[0x2000].startswith("group 'camera': 0x00003000") and why[0x3000].startswith("group 'camera'")
    dev = admit(bodies, ledger, complete=False, allow_unproven_groups=True)
    assert dev.vas == {0x2000, 0x3000, 0x4000} and {b.va for b in dev.unproven} == {0x3000}
    full = admit(bodies, ledger, complete=True)
    assert full.vas == {0x1000, 0x2000, 0x3000, 0x4000}
    assert {b.va for b in full.unproven} == {0x1000, 0x3000}
    assert [p.name for p in full.files] == ["relift.cpp", "camera.cpp", "solo.cpp"]
    # Proving the second member admits the whole group.
    _commit(work, [{"va": "0x3000", "func_name": "b", "tier": "parity", "status": "pass", "kill_rate": 1.0,
                    "src_file": "shards/overrides/camera.cpp", "body_kind": "rewritten", "rewrite_group": "camera"}])
    assert admit(bodies, load_ledger(db), complete=False).vas == {0x2000, 0x3000, 0x4000}


def test_superseded_bodies_are_stripped_without_deobfuscation(tmp_path):
    from sysvmatch.build_corpus import strip_superseded_into

    stage = tmp_path / "shards" / "stage"
    ovd = tmp_path / "shards" / "overrides"
    stage.mkdir(parents=True)
    ovd.mkdir(parents=True)
    a = stage / "shard_0000.cpp"
    a.write_text('#include "svm_runtime.hpp"\n\n' + _body(0x2000) + "\n" + _body(0x5000), encoding="utf-8")
    b = stage / "shard_0001.cpp"
    b.write_text(_body(0x6000), encoding="utf-8")
    ov = ovd / "camera.cpp"
    ov.write_text(_body(0x2000, " // rewritten"), encoding="utf-8")
    out = strip_superseded_into([ov, a, b], frozenset({0x2000}), tmp_path / "build" / "decomp_stripped")
    assert out[0] == ov and out[2] == b
    assert out[1] == tmp_path / "build" / "decomp_stripped" / "stage" / "shard_0000.cpp"
    txt = out[1].read_text()
    assert "svm_va_00002000" not in txt and "svm_va_00005000" in txt


def test_group_manifest_validation(work):
    from sysvmatch.overrides import load_groups, load_manifest

    root, _db, _b = work
    d = root / "shards" / "overrides"
    (d / "g.cpp").write_text(_body(0x2000) + _body(0x3000), encoding="utf-8")
    bodies = [{"va": "0x2000", "kind": "rewrite", "group": "g", "file": "g.cpp"},
              {"va": "0x3000", "kind": "rewrite", "group": "h", "file": "g.cpp"}]
    mp = d / "overrides.json"

    def write(groups):
        mp.write_text(json.dumps({"version": 1, "bodies": bodies, "groups": groups}))
        return load_groups(root / "shards", load_manifest(root / "shards"))

    g = write({"g": {"absorbed": ["0x1000"]}})
    assert g["g"].boundary == {0x2000} and g["g"].absorbed == {0x1000} and g["g"].members == {0x1000, 0x2000}
    assert g["h"].absorbed == frozenset()
    for groups, msg in (
        ({"nope": {"absorbed": ["0x1000"]}}, "has no rewrite bodies"),
        ({"g": {"absorbed": ["0x3000"]}}, "also has an override body"),
        ({"g": {"absorbed": ["0x1000"]}, "h": {"absorbed": ["0x1000"]}}, "absorbed into both"),
    ):
        with pytest.raises(ValueError, match=msg):
            write(groups)


def test_group_closure_check():
    from sysvmatch.overrides import RewriteGroup, check_group

    grp = RewriteGroup("cam", frozenset({0x2000}), frozenset({0x1000}), (Path("cam.cpp"),))
    inside = _body(0x2000, " __svm_va_00001000(rdi);")
    caller = _body(0x4000, " __svm_va_00001000(rdi);")
    taker = _body(0x5000, " (void)svm::va(0x1000ULL);")
    clean = _body(0x6000, " __svm_va_00002000(rdi);")
    assert check_group(grp, {Path("cam.cpp"): inside, Path("s.cpp"): clean}, frozenset({0x1000, 0x2000})) == []
    probs = check_group(grp, {Path("cam.cpp"): inside, Path("s.cpp"): caller + taker + clean},
                        frozenset({0x1000, 0x2000}), data_relocs=[(0x9000, 0x1000), (0x9008, 0x2000)])
    assert probs == sorted([
        "0x00004000 (s.cpp) calls 0x00001000, absorbed into 'cam'",
        "0x00005000 (s.cpp) takes the address of 0x00001000, absorbed into 'cam'",
        "data at 0x00009000 points at 0x00001000, absorbed into 'cam'",
    ])
    # A caller that is itself superseded (another override replaces it) no longer counts.
    assert check_group(grp, {Path("s.cpp"): caller}, frozenset({0x1000, 0x2000, 0x4000})) == []


def test_rewrite_adapters_are_expanded_for_the_builders():
    from sysvmatch.overrides import defined_vas, expand_rewrites, lifted_return_type

    src = "int f(int);\nSVM_REWRITE(00002000, f)\n  SVM_REWRITE_N(00003000, ns::g, 6);\n// SVM_REWRITE(00004000, h)\n"
    assert defined_vas(src) == {0x2000, 0x3000}
    out = expand_rewrites(src, {0x3000: "float(const V*)"})
    assert ('extern "C" SVM_SYSV_ABI uint64_t svm_va_00002000(uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t rcx, '
            'uint64_t r8, uint64_t r9, uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, __m128 x0') in out
    assert "SVM_RW_FORWARD(f, 4, uint64_t) }" in out
    assert "uint64_t s5, __m128 x0" in out and "SVM_RW_FORWARD(ns::g, 6, __m128) }" in out
    assert "// SVM_REWRITE(00004000, h)" in out
    assert [lifted_return_type(p) for p in ("void(X*)", "double(int)", "svm::Ret128(int)", "")] == [
        "uint64_t", "__m128", "svm::Ret128", "uint64_t"]
