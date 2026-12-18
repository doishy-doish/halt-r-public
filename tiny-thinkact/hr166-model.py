# hr166-model.py — PORT of hr097-model48 TinyLM with hr166 extensions:
#  - dynamic sequence length (trainer pads to its SEQ; replica semantics are exact-length causal)
#  - per-item positions: identity / SIG (posSig port of hr160-lossless.js) / staggered per-pair alpha
#  - optional QK-norm (weightless RMS over head dim, pre-rotation)
#  - dtype-agnostic: create then .double() for f64 parity path (buffers convert with module)
# RoPE: angle_j = (p + alpha_j*(sig-p)) * theta_j, theta_j = 10000**(-2j/D), adjacent-pair rotation (JS/TF.js layout).
import math
import torch
import torch.nn.functional as Fn

V = 13
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
VID = {c: i for i, c in enumerate(VOCAB)}
NL, PLUS, EQ = VID['\n'], VID['+'], VID['=']

def spec(E=64, layers=2, H=2, F=170):
    S = [('tok.weight', V, E), ('ln_f.w', E, None), ('head.weight', V, E)]
    for l in range(layers):
        g = lambda n: f'blk.{l}.{n}'
        S += [(g('ln1.w'), E, None), (g('attn.qkv_w'), 3*E, E), (g('attn.out_w'), E, E),
              (g('ln2.w'), E, None), (g('mlp.gate_w'), F, E), (g('mlp.up_w'), F, E), (g('mlp.down_w'), E, F)]
    return S

def pos_sig(ids):
    """Port of hr160 posSig. ids: list of token ids for ONE sequence (exact length, no padding semantics needed:
    padding sits after real tokens; causal mask makes pad positions irrelevant to real-token logits)."""
    eq = ids.index(EQ)
    out = []
    for p in range(len(ids)):
        if p < eq:
            end = p
            while end < eq and ids[end] != PLUS:
                end += 1
            out.append(-0.5 if ids[p] == PLUS else float(p - end))
        elif p == eq:
            out.append(0.5)
        else:
            seg = 0; seg_start = eq + 1
            for i in range(eq + 1, p):
                if ids[i] == NL:
                    seg += 1; seg_start = i + 1
            local = p - seg_start
            n_plus = 0
            for i in range(eq):
                if ids[i] == PLUS:
                    n_plus += 1
            if n_plus >= 2:
                out.append(float(100 + seg * 8 + local))
            else:
                Wd = (eq - 1) / 2; ans_len = Wd + 1; sig = (ans_len - 1) - local
                out.append(100 - sig)
    return out

class TinyLM(torch.nn.Module):
    def __init__(self, E=64, layers=2, H=2, F=170, qknorm=False):
        super().__init__()
        self.E, self.layers, self.H, self.F = E, layers, H, F
        self.D = E // H
        self.qknorm = qknorm
        self.SPEC = spec(E, layers, H, F)
        self.p = {}
        for name, o, i in self.SPEC:
            shape = (o,) if i is None else (o, i)
            # f64 at creation. Plain-dict params are NOT traversed by Module.double()/.zero_grad()
            # (parity v1 ran f32; v2 grads accumulated) — see _apply/zero_grad overrides below.
            self.p[name] = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float64))
        j = torch.arange(self.D // 2, dtype=torch.float64)
        self.register_buffer('thetaT', 10000.0 ** (-2 * j / self.D))  # [D/2] float64; cast in forward to param dtype

    def _apply(self, fn, recurse=True):
        # Plain-dict params: swap .data in-place (identity preserved, dict stays valid).
        for p in self.p.values():
            p.data = fn(p.data)
        if 'thetaT' in self._buffers:
            self._buffers['thetaT'] = fn(self._buffers['thetaT'])
        return self

    def zero_grad(self, set_to_none=True):
        for p in self.p.values():
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def load_bin(self, path):
        import numpy as np
        arr = np.fromfile(path, dtype=np.float32)
        total = sum(o * (i if i is not None else 1) for _, o, i in self.SPEC)
        assert len(arr) == total, f'bin floats {len(arr)} != spec {total}'
        off = 0
        with torch.no_grad():
            for name, o, i in self.SPEC:
                n = o * (i if i is not None else 1)
                shape = (o,) if i is None else (o, i)
                self.p[name].copy_(torch.from_numpy(arr[off:off+n].reshape(shape).copy()))
                off += n
        assert self.p['tok.weight'].dtype == torch.float64, 'params must be f64 (plain dict: .double() does not traverse)'
        return self

    def _lin(self, x, name):
        return Fn.linear(x, self.p[name])

    def _norm(self, x, name):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.p[name]

    def _rope_cos_sin(self, t, alpha):
        """t: Long [n,S]. alpha: list/tensor [D/2] per-pair blend (0=identity, 1=SIG). Returns cos,sin [n,1,S,D/2] in param dtype."""
        n, S = t.shape
        dt = self.p['tok.weight'].dtype
        theta = self.thetaT.to(dt)
        a = torch.as_tensor(alpha, dtype=dt) if alpha is not None else torch.zeros(self.D // 2, dtype=dt)
        pos = torch.arange(S, dtype=dt)[None, :].expand(n, S)
        sig = torch.zeros(n, S, dtype=dt)
        rows = t.tolist()
        for i in range(n):
            sig[i] = torch.tensor(pos_sig(rows[i]), dtype=dt)
        eff = pos[:, :, None] + a[None, None, :] * (sig - pos)[:, :, None]  # [n,S,D/2]
        ang = eff * theta[None, None, :]
        return ang.cos().unsqueeze(1), ang.sin().unsqueeze(1)

    def _rot(self, a, cosT, sinT):
        # a: [n,H,S,D]
        n, Hh, S, D = a.shape
        r = a.reshape(n, Hh, S, D // 2, 2)
        e, o = r[..., 0], r[..., 1]
        out = torch.stack([e * cosT - o * sinT, e * sinT + o * cosT], dim=-1)
        return out.reshape(n, Hh, S, D)

    def forward(self, t, alpha=None):
        n, S = t.shape
        E, H, D, F = self.E, self.H, self.D, self.F
        cosT, sinT = self._rope_cos_sin(t, alpha)
        mask = torch.where(torch.arange(S)[None, :] > torch.arange(S)[:, None],
                           torch.tensor(-1e9, dtype=self.p['tok.weight'].dtype), torch.tensor(0.0, dtype=self.p['tok.weight'].dtype))
        mask = mask.view(1, 1, S, S)
        x = Fn.embedding(t, self.p['tok.weight'])
        for l in range(self.layers):
            k = lambda z: f'blk.{l}.{z}'
            qkv = self._lin(self._norm(x, k('ln1.w')), k('attn.qkv_w'))
            q, kk, v = qkv.chunk(3, dim=-1)
            def heads(a):
                return a.reshape(n, S, H, D).transpose(1, 2)
            q, kk, v = heads(q), heads(kk), heads(v)
            if self.qknorm:
                q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6)
                kk = kk * torch.rsqrt(kk.square().mean(-1, keepdim=True) + 1e-6)
            scores = (self._rot(q, cosT, sinT) @ self._rot(kk, cosT, sinT).transpose(-1, -2)) * (1.0 / math.sqrt(D)) + mask
            prob = torch.softmax(scores, dim=-1)
            z = (prob @ v).transpose(1, 2).reshape(n, S, E)
            x = x + self._lin(z, k('attn.out_w'))
            y = self._norm(x, k('ln2.w'))
            g = self._lin(y, k('mlp.gate_w'))
            x = x + self._lin(Fn.silu(g) * self._lin(y, k('mlp.up_w')), k('mlp.down_w'))
        return self._lin(self._norm(x, 'ln_f.w'), 'head.weight')
