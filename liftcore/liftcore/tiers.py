"""What a function body is and why it is trusted: the vocabulary every front end writes to its ledger.

A body is lifted from the original machine code, de-obfuscated from a lifted body, or rewritten by hand. Its
evidence names the check it passed. Checks that run test cases (differential execution, parity) count only when
mutation testing shows the cases can tell a wrong body from a right one.
"""
from __future__ import annotations

BODY_KINDS = ("lifted", "deobfuscated", "rewritten")

# Evidence each front end produces. `obj_identical`, `parity` and `parity_recorded` come from the shared
# de-obfuscation and rewriting layers; the PE front end produces only its own kinds so far.
SYSV_EVIDENCE = ("diff_sysv", "diff_sysv_linked", "smt_bin_equiv", "obj_identical", "parity", "parity_recorded")
WIN64_EVIDENCE = ("diff_win64", "diff_win64_linked", "smt_bin_equiv")
EVIDENCE_KINDS = (*dict.fromkeys(SYSV_EVIDENCE + WIN64_EVIDENCE), "none")

# Strength of each kind. A ledger keeps stronger evidence for unchanged bytes rather than replace it.
EVIDENCE_RANK = {
    "none": 0,
    "diff_sysv": 1, "diff_win64": 1, "parity": 1, "parity_recorded": 1,
    "diff_sysv_linked": 2, "diff_win64_linked": 2,
    "obj_identical": 3, "smt_bin_equiv": 3,
}
# Proofs that run no test cases, so no mutation kill rate applies.
PROOF_EVIDENCE = frozenset({"obj_identical"})
MIN_KILL_RATE = 0.85


class LedgerRefusal(RuntimeError, ValueError):
    """A result the ledger will not commit."""


def rank(evidence: str) -> int:
    return EVIDENCE_RANK.get(evidence, 0)


def check_commit(name: str, body_kind: str, evidence: str, kill_rate: float | None,
                 allowed: tuple[str, ...] = EVIDENCE_KINDS) -> None:
    """Raises LedgerRefusal unless a body of this kind with this evidence may be committed. `kill_rate` None
    skips the mutation check (a front end whose suites enforce it themselves)."""
    if body_kind not in BODY_KINDS:
        raise LedgerRefusal(f"Unknown body_kind {body_kind!r} for {name}")
    if evidence not in allowed or evidence == "none":
        raise LedgerRefusal(f"Refusing to commit {name} without verified evidence ({evidence!r})")
    if kill_rate is not None and evidence not in PROOF_EVIDENCE and kill_rate < MIN_KILL_RATE:
        raise LedgerRefusal(f"Refusing to commit {name}: kill_rate {kill_rate} < {MIN_KILL_RATE}")
