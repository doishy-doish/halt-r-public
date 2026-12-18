#!/bin/sh
# hr166-c-parity.sh — THE parity gate for the C trainer (doc169). Supersedes hr166-parity.py (torch).
# No pip installs: cc + python3 stdlib only. Named tests encode each historical bug class:
#   counts    f32/registration class (100,032 params, f64, contiguous offsets, hidden count)
#   fixture   per-item logits/loss/grad vs JS oracle (1e-9 gates; catches f32 ~1e-5)
#   accum     zero_grad accumulation class (fresh==fresh exactly; sensitivity >1e-9)
#   polar     truncated-vs-completion class (rank-13 spectrum 13x1+51x0, resid sqrt51; fixture maxdiff)
#   streams   RNG/order regression class (JS drawAllT exact strings, alpha schedule)
#   gradcheck backward correctness independent of oracle (FD, incl. qknorm config)
#   optstep   optimizer mirror end-to-end (1 JS trainC step, 111 sampled weights + checksum)
set -u
FAIL=0
cc -O3 -march=native -fno-math-errno -std=c11 -Wall -o hr166c hr166-c-train.c -lm || { echo COMPILE-FAIL; exit 1; }
echo COMPILE-OK
run() { echo "== $*"; "$@" || FAIL=1; }
run ./hr166c test-counts
run ./hr166c test-fixture hr166-warm-mega9201.bin fixture-dump.txt
echo "== compare fixture (python3 stdlib)"
python3 hr166-c-compare.py hr166-parity-fixture.json fixture-dump.txt || FAIL=1
run ./hr166c test-accum hr166-warm-mega9201.bin
run ./hr166c test-polar hr166-polar-fixture.bin
run ./hr166c test-streams
run ./hr166c test-gradcheck hr166-warm-mega9201.bin
run ./hr166c test-optstep hr166-warm-mega9201.bin
python3 -c "
import json
json.dump({'suite':'hr166-c-parity','pass': $FAIL == 0,'impl':'hr166-c','note':'no pip; cc+stdlib only'}, open('receipt-hr166-cparity.json','w'), indent=1)
"
if [ "$FAIL" = "0" ]; then echo "C-PARITY SUITE PASS"; else echo "C-PARITY SUITE FAIL"; fi
exit $FAIL
