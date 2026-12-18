#!/usr/bin/env python3
# hr166-c-compare.py — stdlib-only comparator: C fixture dump vs JS oracle fixture JSON.
# Gates (per item, EVERY item must pass individually — the v2 lesson: item1 pass must not mask items 2-3):
#   logits maxabs < 1e-9 ; loss abs diff < 1e-9 ; grad scaled (atol 1e-7 + rtol 1e-4) < 1.0
import json, sys

fix = json.load(open(sys.argv[1]))
items = {}
cur = None
for line in open(sys.argv[2]):
    parts = line.split()
    if not parts:
        continue
    if parts[0] == 'ITEM':
        cur = parts[1]; items[cur] = {}
    elif parts[0] == 'LOGITS':
        items[cur]['logits'] = [float(x) for x in parts[1:]]
    elif parts[0] == 'LOSS':
        items[cur]['loss'] = float(parts[1])
    elif parts[0] == 'GRADS':
        items[cur]['grads'] = {int(parts[i]): float(parts[i+1]) for i in range(1, len(parts), 2)}

overall = True
for fi in fix['items']:
    got = items.get(fi['name'])
    if got is None:
        print(f"ITEM {fi['name']} MISSING FROM DUMP"); overall = False; continue
    dlog = max(abs(a-b) for a, b in zip(got['logits'], fi['logits']))
    dl = abs(got['loss'] - fi['loss'])
    gmax = 0.0
    for ix, fv in zip(fix['gcIdx'], fi['gradSamples']):
        tv = got['grads'][ix]
        gmax = max(gmax, abs(tv-fv)/(1e-7 + 1e-4*abs(fv)))
    ok = dlog < 1e-9 and dl < 1e-9 and gmax < 1.0
    overall = overall and ok
    print(f"ITEM {fi['name']}: logitMaxAbsDiff={dlog:.3e} lossAbsDiff={dl:.3e} gradScaledMax={gmax:.3e} -> {'PASS' if ok else 'FAIL'}")

print('COMPARE', 'PASS' if overall else 'FAIL')
sys.exit(0 if overall else 1)
