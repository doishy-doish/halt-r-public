#!/bin/sh
# hr166-c-parity.sh — THE parity gate for the C trainer (doc169; v2 doc170: targeted + warm-cache).
# No pip installs: cc + python3 stdlib only. Named tests encode each historical bug class:
#   counts    f32/registration class (100,032 params, f64, contiguous offsets, hidden count)
#   fixture   per-item logits/loss/grad vs JS oracle (1e-9 gates; catches f32 ~1e-5)
#   accum     zero_grad accumulation class (fresh==fresh exactly; sensitivity >1e-9)
#   polar     truncated-vs-completion class (rank-13 spectrum 13x1+51x0, resid sqrt51; fixture maxdiff)
#   streams   RNG/order regression class (JS drawAllT exact strings, alpha schedule)
#   gradcheck backward correctness independent of oracle (FD, incl. qknorm config)
#   optstep   optimizer mirror end-to-end (1 JS trainC step, 111 sampled weights + checksum)
# Usage: sh hr166-c-parity.sh [test ...]   (no args = all 7; selection must come from hr166-diffaware.js)
# Warm cache (lossless class: tolerance-lossless, suite re-verifies): if HR166C_BIN points at an
# executable built from the identical c-train sha + flags (workflow cache key), compile is skipped.
set -u
FAIL=0
SEL="${*:-counts fixture accum polar streams gradcheck optstep}"
want() { case " $SEL " in *" $1 "*) return 0;; *) return 1;; esac; }
if [ -n "${HR166C_BIN:-}" ] && [ -x "$HR166C_BIN" ]; then
  cp "$HR166C_BIN" hr166c; echo "COMPILE-SKIP-WARMCACHE ($HR166C_BIN)"; CMODE=warmcache
else
  cc -O3 -march=native -ffast-math -std=c11 -Wall -fopenmp -o hr166c hr166-c-train.c -lm -llapack -lblas || { echo COMPILE-FAIL; exit 1; }
  echo COMPILE-OK; CMODE=fresh
fi
run() { echo "== $*"; "$@" || FAIL=1; }
want counts    && run ./hr166c test-counts
if want fixture; then
  run ./hr166c test-fixture hr166-warm-mega9201.bin fixture-dump.txt
  echo "== compare fixture (python3 stdlib)"
  python3 hr166-c-compare.py hr166-parity-fixture.json fixture-dump.txt || FAIL=1
fi
want accum     && run ./hr166c test-accum hr166-warm-mega9201.bin
want polar     && run ./hr166c test-polar hr166-polar-fixture.bin
want streams   && run ./hr166c test-streams
want gradcheck && run ./hr166c test-gradcheck hr166-warm-mega9201.bin
want optstep   && run ./hr166c test-optstep hr166-warm-mega9201.bin
python3 -c "
import json
json.dump({'suite':'hr166-c-parity','pass': $FAIL == 0,'impl':'hr166-c','tests':'$SEL','compileMode':'$CMODE','note':'no pip; cc+stdlib only'}, open('receipt-hr166-cparity.json','w'), indent=1)
"
if [ "$FAIL" = "0" ]; then echo "C-PARITY SUITE PASS"; else echo "C-PARITY SUITE FAIL"; fi
exit $FAIL
