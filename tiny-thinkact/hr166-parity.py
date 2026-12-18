# hr166-parity.py — torch f64 port vs JS replica oracle (fixture hr166-parity-fixture.json).
# Predeclared tolerances (R70 protocol: short-horizon, per-step): logits maxabs < 1e-9;
# loss abs diff < 1e-9; grad samples scaled diff < 1.0 (atol 1e-7 + rtol 1e-4, hr160 gate form);
# polar factor maxabs diff < 1e-8 and ortho resid < 1e-10 (both implementations).
import json, sys, math
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr166-model').TinyLM

def polar_svd(M):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ Vh

fix = json.load(open('hr166-parity-fixture.json'))
model = TinyLM().double()
model.load_bin('hr166-warm-mega9201.bin')
assert model.p['tok.weight'].dtype == torch.float64, 'f64 required (run 50346273532 ran f32 via plain-dict .double())'
model.eval()
receipt = {'items': [], 'pass': True}
FLAT = []
for name, o, i in model.SPEC:
    FLAT.append((name, o * (i if i is not None else 1)))
def flat_index(idx):
    off = 0
    for name, n in FLAT:
        if idx < off + n:
            return name, idx - off
        off += n
    raise IndexError(idx)

for item in fix['items']:
    ids = item['ids']
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = model.forward(x, alpha=[0.0] * 16)[0]
    fx_logits = torch.tensor(item['logits'], dtype=torch.float64).reshape(len(ids), 13)
    dlog = float((logits - fx_logits).abs().max())
    # loss + grad (mean over tokens for this single item, JS lossGrad convention)
    logits2 = model.forward(x, alpha=[0.0] * 16)[0]
    tgt = torch.tensor(item['targetToks'], dtype=torch.long)
    pos = item['lossPos']
    loss = Fn.cross_entropy(logits2[pos], tgt)
    model.zero_grad()
    loss.backward()
    flat_grad = torch.cat([model.p[name].grad.reshape(-1) for name, _ in FLAT])
    gmax_scaled = 0.0; gdetail = []
    for ix, fv in zip(fix['gcIdx'], item['gradSamples']):
        tv = float(flat_grad[ix])
        scaled = abs(tv - fv) / (1e-7 + 1e-4 * abs(fv))
        gmax_scaled = max(gmax_scaled, scaled)
        gdetail.append({'idx': ix, 'torch': tv, 'js': fv, 'scaled': scaled})
    rec = {'name': item['name'], 'logitMaxAbsDiff': dlog, 'lossTorch': float(loss.item()), 'lossJS': item['loss'],
           'lossAbsDiff': abs(float(loss.item()) - item['loss']), 'gradScaledMax': gmax_scaled, 'gradSamplesDetail': gdetail,
           'logitsPass': dlog < 1e-9, 'lossPass': abs(float(loss.item()) - item['loss']) < 1e-9, 'gradPass': gmax_scaled < 1.0}
    rec['pass'] = rec['logitsPass'] and rec['lossPass'] and rec['gradPass']
    receipt['items'].append(rec)
    receipt['pass'] = receipt['pass'] and rec['pass']
    print(rec, flush=True)

# polar: SVD (torch) vs converged cubic NS (JS fixture) on blk.0.attn.qkv_w grad block
Min = torch.tensor(fix['polarInput192x64'], dtype=torch.float64).reshape(192, 64)
P_torch = polar_svd(Min)
P_js = torch.tensor(fix['polarOutput192x64'], dtype=torch.float64).reshape(192, 64)
pdiff = float((P_torch - P_js).abs().max())
def ortho_resid(P):
    G = P.T @ P
    return float((G - torch.eye(G.shape[0], dtype=torch.float64)).norm())
rec_t = ortho_resid(P_torch); rec_j = ortho_resid(P_js)
receipt['polar'] = {'maxAbsDiffTorchVsJS': pdiff, 'orthoResidTorch': rec_t, 'orthoResidJS': rec_j,
                    'pass': pdiff < 1e-8 and rec_t < 1e-10 and rec_j < 1e-10}
receipt['pass'] = receipt['pass'] and receipt['polar']['pass']
print(receipt['polar'], flush=True)
print('PARITY', 'PASS' if receipt['pass'] else 'FAIL', flush=True)
json.dump(receipt, open('receipt-hr166-parity.json', 'w'), indent=1)
sys.exit(0 if receipt['pass'] else 1)
