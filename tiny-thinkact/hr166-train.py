# hr166-train.py — GH torch port of the hr166 exact-stack sweep (doc162/165/166).
# Stack: SIG positions via staggered per-pair alpha homotopy (order banked doc162) + NorMuon
# (SVD exact polar in f64) OR Adam control. Trace arms T1 (current) / T2 (carry-everywhere) /
# T3 (carry-in-chains). Loss = mean over items of per-item mean-token CE (matches JS replica hr160 lossGrad).
# Warm init from mega9201 f32 bin (cast to f64) or fresh. Receipt + f32 bin out (compat) + f64 sha.
import argparse, json, sys, math, time, hashlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr166-model').TinyLM

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
VID = {c: i for i, c in enumerate(VOCAB)}
SEQ = 72

def ids_of(s): return [VID[c] for c in s]
def rev_lsd(n, w): return str(n).zfill(w)[::-1]
def sample_len(rng, ln):
    lo = 0 if ln == 1 else 10 ** (ln - 1)
    return int(rng.integers(lo, 10 ** ln))

def carry_cols(a, b, Wd):
    cols = []; carry = 0
    for k in range(Wd):
        da = (a // 10 ** k) % 10; db = (b // 10 ** k) % 10
        sm = da + db + carry; carry = sm // 10
        cols.append(f"{sm % 10}{carry}")
    return "\n".join(cols)

def enc_bin(arm, a, b, Wd):
    if arm == 'T2': return carry_cols(a, b, Wd) + "\n" + str(a + b).zfill(Wd + 1)
    return str(a + b).zfill(Wd + 1)

def enc_chain_seg(arm, x, y):
    if arm in ('T2', 'T3'): return carry_cols(x, y, 4) + "\n" + rev_lsd(x + y, 4)
    return rev_lsd(x + y, 4)

def draw_item(rng, arm):
    u = rng.random()
    if u < 0.3:
        Wd = 5 if rng.random() < 0.5 else 4
        a = int(rng.integers(0, 10 ** Wd)); b = int(rng.integers(0, 10 ** Wd))
        return f"{a:0{Wd}d}+{b:0{Wd}d}=", enc_bin(arm, a, b, Wd)
    if u < 0.55:
        a = int(rng.integers(0, 1000)); b = int(rng.integers(0, 1000)); c = int(rng.integers(0, 1000))
        return f"{a:03d}+{b:03d}+{c:03d}=", enc_chain_seg(arm, a, b) + "\n" + enc_chain_seg(arm, a + b, c)
    if u < 0.8:
        q = [int(rng.integers(0, 1000)) for _ in range(4)]
        p1 = q[0] + q[1]; p2 = p1 + q[2]; p3 = p2 + q[3]
        return "+".join(f"{x:03d}" for x in q) + "=", enc_chain_seg(arm, q[0], q[1]) + "\n" + enc_chain_seg(arm, p1, q[2]) + "\n" + enc_chain_seg(arm, p2, q[3])
    q = [sample_len(rng, 2) for _ in range(4)]
    p1 = q[0] + q[1]; p2 = p1 + q[2]; p3 = p2 + q[3]
    return "+".join(f"{x:02d}" for x in q) + "=", enc_chain_seg(arm, q[0], q[1]) + "\n" + enc_chain_seg(arm, p1, q[2]) + "\n" + enc_chain_seg(arm, p2, q[3])

ALPHA_ORDER = [14, 12, 15, 10, 13, 11, 9, 8, 7, 5, 6, 3, 4, 1, 2, 0]
ALPHA_RANK = [0] * 16
for _r, _j in enumerate(ALPHA_ORDER): ALPHA_RANK[_j] = _r

def alpha_vec(step, H, pos):
    if pos == 'id': return [0.0] * 16
    if pos == 'sig': return [1.0] * 16
    Wd = H // 2; span = H - Wd
    out = []
    for rk in ALPHA_RANK:
        st = rk * span / 16
        a = (step - st) / Wd
        out.append(0.0 if a < 0 else (1.0 if a > 1 else a))
    return out

def polar_svd(M):
    # Minimal partial isometry (rank-truncated SVD) = JS converged-cubic polar object.
    # Full SVD completion differs on rank-deficient blocks: blk.0 qkv momentum is rank<=13
    # structurally (ln1 input = 13 token embeddings only; measured spectrum sigma12=0.035,
    # sigma13~1e-8). Cubic leaves null dirs at 0; LAPACK SVD completes them arbitrarily.
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    if S.numel() == 0 or float(S[0]) == 0.0:
        return torch.zeros_like(M)
    r = int((S > S[0] * 1e-12).sum().item())
    return U[:, :r] @ Vh[:r, :]

class NorMuonOptim:
    """Mirrors hr160 trainC: manual Adam on non-hidden params; NorMuon on hidden matrices."""
    def __init__(self, model, lr=0.003):
        self.model = model; self.lr = lr; self.t = 0
        self.hidden = []
        for name, o, i in model.SPEC:
            if i is None or name in ('tok.weight', 'head.weight'): continue
            self.hidden.append((name, o, i))
        self.hidden_set = {n for n, _, _ in self.hidden}
        self.buf = {n: torch.zeros_like(model.p[n]) for n, _, _ in self.hidden}
        self.vrow = {n: torch.zeros(model.p[n].shape[0], dtype=model.p[n].dtype) for n, _, _ in self.hidden}
        self.mA = {}; self.vA = {}
        for name, o, i in model.SPEC:
            if name in self.hidden_set: continue
            self.mA[name] = torch.zeros_like(model.p[name]); self.vA[name] = torch.zeros_like(model.p[name])

    @torch.no_grad()
    def step(self):
        self.t += 1
        lr = self.lr
        # clip already applied to grads by caller
        for name, p in self.model.p.items():
            if p.grad is None: continue
            g = p.grad
            if name in self.hidden_set:
                buf = self.buf[name]
                buf.mul_(0.95).add_(g)
                mom = g + 0.95 * buf
                O = polar_svd(mom)
                rows, cols = O.shape
                row_ms = O.square().mean(dim=1)
                vr = self.vrow[name]
                vr.mul_(0.95).add_(0.05 * row_ms)
                bc = 1 - 0.95 ** self.t
                sc = 1.0 / torch.sqrt(vr / bc + 1e-10)
                U = O * sc[:, None]
                rs = torch.sqrt(O.square().sum() / (U.square().sum() + 1e-300))
                U = U * rs
                scale = lr * math.sqrt(max(rows, cols))
                p.add_(U, alpha=-scale)
            else:
                m = self.mA[name]; v = self.vA[name]
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                mh = m / (1 - 0.9 ** self.t); vh = v / (1 - 0.999 ** self.t)
                p.addcdiv_(mh, torch.sqrt(vh).add_(1e-8), value=-lr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--arm', required=True, choices=['T1', 'T2', 'T3'])
    ap.add_argument('--pos', required=True, choices=['id', 'sig', 'stag'])
    ap.add_argument('--opt', required=True, choices=['normon', 'adam'])
    ap.add_argument('--init', default='warm', choices=['warm', 'fresh'])
    ap.add_argument('--warm', default='hr166-warm-mega9201.bin')
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--homsteps', type=int, default=600)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=0.003)
    ap.add_argument('--qk', action='store_true')
    ap.add_argument('--eval-n', type=int, default=60)
    ap.add_argument('--out', default='receipt.json')
    ap.add_argument('--bin-out', default='')
    args = ap.parse_args()

    torch.manual_seed(args.seed + 777)
    rng = np.random.default_rng(args.seed + 31337)
    model = TinyLM(qknorm=args.qk).double()
    if args.init == 'warm':
        model.load_bin(args.warm)
    else:
        with torch.no_grad():
            for name, o, i in model.SPEC:
                p = model.p[name]
                if i is None: p.fill_(1.0)
                else: p.normal_(0.0, 0.02)
    n_params = sum(o * (i if i is not None else 1) for _, o, i in model.SPEC)
    assert n_params == 100032, n_params
    assert all(p.dtype == torch.float64 for p in model.p.values()), 'f64 required'

    def build_rows(items):
        rows = []
        for pr, tg in items:
            row = ids_of(pr + tg)
            assert len(row) <= SEQ, len(row)
            rows.append((row + [0] * (SEQ - len(row)), ids_of(tg), len(pr)))
        return rows

    def batch_loss(items, alpha):
        rows = build_rows(items)
        x = torch.tensor([r[0] for r in rows], dtype=torch.long)
        logits = model.forward(x, alpha=alpha)
        losses = []
        for i, (_, t, st) in enumerate(rows):
            tgt = torch.tensor(t, dtype=torch.long)
            losses.append(Fn.cross_entropy(logits[i, st - 1:st - 1 + len(t)], tgt))
        return torch.stack(losses).mean()

    def greedy(prompts, gen_len, alpha):
        seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
        with torch.no_grad():
            for _ in range(gen_len):
                xx = torch.zeros(len(seqs), SEQ, dtype=torch.long)
                for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
                logits = model.forward(xx, alpha=alpha)
                for i, sq in enumerate(seqs):
                    k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
        model.train(); return outs

    def make_bin_set(Wd, n, seed):
        r = np.random.default_rng(seed); s = []
        for _ in range(n):
            a = int(r.integers(0, 10 ** Wd)); b = int(r.integers(0, 10 ** Wd))
            s.append((f"{a:0{Wd}d}+{b:0{Wd}d}=", enc_bin(args.arm, a, b, Wd)))
        return s

    def make_tern_set(n, seed):
        r = np.random.default_rng(seed); s = []
        for _ in range(n):
            a = int(r.integers(0, 1000)); b = int(r.integers(0, 1000)); c = int(r.integers(0, 1000))
            s.append((f"{a:03d}+{b:03d}+{c:03d}=", enc_chain_seg(args.arm, a, b) + "\n" + enc_chain_seg(args.arm, a + b, c)))
        return s

    def snap(alpha):
        def ex(pairs, gl):
            outs = greedy([p for p, _ in pairs], gl, alpha)
            return sum(1 for (_, g), o in zip(pairs, outs) if o == g)
        return {
            'ownBin44_30': ex(make_bin_set(4, 30, 4242), len(enc_bin(args.arm, 1, 1, 4))),
            'ownBin55_30': ex(make_bin_set(5, 30, 4242), len(enc_bin(args.arm, 1, 1, 5))),
        }

    opt_n = NorMuonOptim(model, lr=args.lr) if args.opt == 'normon' else None
    opt_a = torch.optim.Adam(list(model.p.values()), lr=(0.001 if args.lr == 0.003 else args.lr)) if args.opt == 'adam' else None
    marks = {300, 600, 1000, 1500, 2000, 2500, 3000}
    traj = []
    a0 = alpha_vec(0, args.homsteps, args.pos)
    traj.append({'step': 0, **snap(a0)})
    print(f'step0 snap {traj[-1]}', flush=True)
    t0 = time.time(); first_loss = None; losses_seen = []
    for step in range(1, args.steps + 1):
        alpha = alpha_vec(step, args.homsteps, args.pos)
        items = [draw_item(rng, args.arm) for _ in range(args.bs)]
        loss = batch_loss(items, alpha)
        if opt_n is not None: opt_n.model.zero_grad()
        else: opt_a.zero_grad()
        loss.backward()
        # global grad clip 1.0 (mirror JS)
        gn = math.sqrt(sum(float(p.grad.square().sum()) for p in model.p.values() if p.grad is not None))
        clip = 1.0 / gn if gn > 1 else 1.0
        if clip != 1.0:
            with torch.no_grad():
                for p in model.p.values():
                    if p.grad is not None: p.grad.mul_(clip)
        if opt_n is not None: opt_n.step()
        else: opt_a.step()
        if step == 1: first_loss = float(loss.item())
        if step % 100 == 0:
            losses_seen.append(round(float(loss.item()), 4))
            print(f'step {step}/{args.steps} loss {float(loss.item()):.4f} alphaMean {sum(alpha)/16:.3f}', flush=True)
        if step in marks and step <= args.steps:
            traj.append({'step': step, **snap(alpha)})
            print(f'mark snap {traj[-1]}', flush=True)
    train_sec = round(time.time() - t0, 1)
    aF = alpha_vec(args.steps, args.homsteps, args.pos)
    def exact_on2(pairs):
        gl = max(len(g) for _, g in pairs)
        outs = greedy([p for p, _ in pairs], gl, aF)
        return sum(1 for (_, g), o in zip(pairs, outs) if o == g)
    def tf_on(pairs):
        model2 = model
        with torch.no_grad():
            losses = []
            for pr, tg in pairs:
                row = ids_of(pr + tg); row = row + [0] * (SEQ - len(row))
                x = torch.tensor([row], dtype=torch.long)
                logits = model2.forward(x, alpha=aF)
                st = len(pr); t = ids_of(tg)
                losses.append(float(Fn.cross_entropy(logits[0, st - 1:st - 1 + len(t)], torch.tensor(t))))
        return round(sum(losses) / len(losses), 4) if losses else None
    fin = {
        'ownBin44_30': exact_on2(make_bin_set(4, 30, 4242)),
        'ownBin55_30': exact_on2(make_bin_set(5, 30, 4242)),
        'ownBin44fresh60': exact_on2(make_bin_set(4, 60, 2026)),
        'ownTern60': exact_on2(make_tern_set(60, 2026)),
        'tfBin44fresh60': tf_on(make_bin_set(4, 60, 2026)),
        'tfTern50': tf_on(make_tern_set(50, 888001)),
    }
    tgt_lens = [len(g) for _, g in make_bin_set(4, 60, 2026)] + [len(g) for _, g in make_tern_set(60, 2026)]
    fin['meanTargetLen'] = round(sum(tgt_lens) / len(tgt_lens), 2)
    receipt = {'seed': args.seed, 'arm': args.arm, 'pos': args.pos, 'opt': args.opt, 'init': args.init,
               'steps': args.steps, 'homsteps': args.homsteps, 'bs': args.bs, 'lr': args.lr, 'qk': args.qk,
               'draws': int(args.steps * args.bs), 'lossFirst': round(first_loss, 4) if first_loss is not None else None,
               'lossTrace100': losses_seen, 'trainSec': train_sec, 'trajMarks': traj, 'final': fin,
               'ledger': {'trainableParams': int(n_params), 'dtype': 'float64'}}
    if args.bin_out:
        flat64 = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float64)
        flat32 = flat64.astype(np.float32)
        flat32.tofile(args.bin_out)
        receipt['binSha256F32'] = hashlib.sha256(flat32.tobytes()).hexdigest()
        receipt['binSha256F64'] = hashlib.sha256(flat64.tobytes()).hexdigest()
        receipt['binFloats'] = int(flat32.size)
    json.dump(receipt, open(args.out, 'w'), indent=1)
    print(json.dumps({'arm': args.arm, 'pos': args.pos, 'opt': args.opt, 'final': fin, 'trainSec': train_sec}, indent=1))
    print('WROTE', args.out)

if __name__ == '__main__':
    main()
