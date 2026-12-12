# liftcore

The part of the porting kit that does not depend on the executable format or the calling convention. Both
front ends use it: `x64match` (`decomp_kit/`, Win64 PE) and `sysvmatch` (`sysv_decomp_kit/`, SysV ELF).
`docs/ROADMAP.md` (phase 4) describes what moves here next.

| Module | Contents |
|---|---|
| `tiers` | Body kinds (lifted, de-obfuscated, rewritten), evidence kinds of both front ends and their rank, the mutation kill-rate floor for test-based evidence. |
| `ledger` | The provenance columns of the verification ledger and the `verified_ledger.json` writer. |
| `progress` | How much of a target has a body, by body kind and evidence. |

Run from a checkout, each kit finds this package next to it. To install the kits instead, install this
package first: `pip install -e liftcore`.
