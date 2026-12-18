# halt-r-public

Public face of `doishy-doish/halt-r` (private, keys/history never mirrored here).
Purpose: public GitHub Actions compute lane for the HALT-R tiny-LM arithmetic hr166 torch-f64 port.

- Code (branch `cpu-stack-tests`, `tiny-thinkact/`): hr166-model.py, hr166-train.py, hr166-parity.py, hr166-parity-fixture.json, hr166-warm-mega9201.bin
- Workflows (branch `main`, `.github/workflows/`): hr166-parity.yml, hr166-dose.yml, hr166-wave.yml (24-arm wave)
- Authoritative copies byte-identical (git blob sha) to `doishy-doish/duck-harness` cpu-stack-tests lane.
- Status 2026-12-18: parity run 50346273532 (duck-harness) completed FAILURE at Parity check (PARITY FAIL). Wave dispatch gated on parity pass + smoke. No parity pass is claimed.

Rule: compute lanes live in public repos only. Private repos are never used for compute staging/dispatch.
