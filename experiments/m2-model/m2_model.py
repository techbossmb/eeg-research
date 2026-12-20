"""M2 model: transformer over channel-patch tokens with a physics prior and a same-session calibration context.

Tokens: every (channel, 0.25-s patch) of the target window and of the calibration window.
  value   = patch samples (hidden target cells carry the physics prior instead of data)
  + where = Fourier features of the electrode's 3D position (and of its reference electrode for bipolar channels)
  + when  = patch index; + which window (target / calibration); + hidden flag
Output for each target token: a correction to the prior (mean) and a log-variance -> prediction = prior + mean,
uncertainty = exp(logvar). Calibration tokens can be switched off (no_calib) to measure their contribution.
"""
import math, torch, torch.nn as nn

PATCH, NP, NPC = 50, 8, 16
# scaling ladder: S = runs 1-3
SIZES = {"XS": dict(d=128, layers=4, heads=4, ff=512), "S": dict(d=256, layers=8, heads=8, ff=1024),
         "M": dict(d=384, layers=12, heads=6, ff=1536),
         "L": dict(d=512, layers=20, heads=8, ff=2048),        # ~63M  (extended ladder, H200)
         "XL": dict(d=768, layers=28, heads=12, ff=3072)}     # ~200M

class Fourier(nn.Module):
    def __init__(self, n=8):
        super().__init__(); self.register_buffer("f", 2.0 ** torch.arange(n) * math.pi / 0.12)   # head radius ~0.1 m
    def forward(self, p):                                           # (..., 3)
        a = p[..., None] * self.f                                   # (..., 3, n)
        return torch.cat([a.sin(), a.cos()], -1).flatten(-2)       # (..., 6n)

class M2(nn.Module):
    def __init__(self, d=256, layers=8, heads=8, ff=1024, dropout=0.0, indep_init=True, calib_prior=False, cov_bias=False):
        """calib_prior: hidden cells start from a same-session ridge prior fitted on the calibration clip (spline when the
        clip is dropped). cov_bias: every attention head gets a learned bias between channels, computed from their
        correlation in the calibration clip (tokens attend by how channels co-vary in THIS session)."""
        super().__init__()
        self.calib_prior, self.cov_bias, self.heads = calib_prior, cov_bias, heads
        if cov_bias:
            self.cov_mlp = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, heads))
            nn.init.zeros_(self.cov_mlp[2].weight); nn.init.zeros_(self.cov_mlp[2].bias)       # starts as no bias
        self.four = Fourier(8)
        self.val = nn.Linear(PATCH, d)
        self.where = nn.Sequential(nn.Linear(2 * 48 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.when = nn.Embedding(NP, d); self.when_c = nn.Embedding(NPC, d); self.seg = nn.Embedding(2, d); self.hid = nn.Embedding(2, d)
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        if indep_init:      # nn.TransformerEncoder deep-copies one layer, so every layer starts identical; give each its own init
            for l in self.tr.layers:
                l.self_attn._reset_parameters()
                for mod in (l.linear1, l.linear2, l.norm1, l.norm2): mod.reset_parameters()
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2 * PATCH)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)    # start exactly at the physics prior

    def forward(self, b, no_calib=False, return_hidden=False):
        B, C = b["inp"].shape[:2]
        drop = torch.ones(B, 1, dtype=torch.bool, device=b["inp"].device) if no_calib else b.get("drop_calib", torch.zeros(B, 1, dtype=torch.bool, device=b["inp"].device))
        prior = b["prior"]
        if self.calib_prior:
            prior = torch.where(drop[:, :, None, None], b["prior"], b["prior_cal"])
            b = dict(b, inp=torch.where(b["hidden"][..., None], prior, b["inp"]))
        w = self.where(torch.cat([self.four(b["pos"]), self.four(b["pos_ref"]) * b["is_bipolar"][..., None],
                                  b["is_bipolar"][..., None]], -1))                    # (B, C, d)
        npc = b["calib"].shape[2]
        tgt = self.val(b["inp"]) + w[:, :, None] + self.when(torch.arange(NP, device=w.device))[None, None] + self.seg.weight[0] + self.hid(b["hidden"].long())
        cal = self.val(b["calib"]) + w[:, :, None] + self.when_c(torch.arange(npc, device=w.device))[None, None] + self.seg.weight[1] + self.hid.weight[0]
        x = torch.cat([tgt.flatten(1, 2), cal.flatten(1, 2)], 1)                        # (B, C*NP + C*NPC, d)
        pad = ~b["chan_mask"][:, :, None].expand(B, C, NP).flatten(1)                    # True = ignore
        padc0 = ~b["chan_mask"][:, :, None].expand(B, C, npc).flatten(1)
        pad_c = padc0 | drop.expand_as(padc0)
        kpm = torch.cat([pad, pad_c], 1)
        if self.cov_bias:
            h = self.norm(self.tr(x, mask=self._cov_mask(b, drop, kpm, C, npc)))
        else:
            h = self.norm(self.tr(x, src_key_padding_mask=kpm))
        if return_hidden: return h[:, :C * NP].view(B, C, NP, -1)          # target-window token embeddings (downstream probes)
        out = self.head(h[:, :C * NP]).view(B, C, NP, 2, PATCH)
        mean = prior + out[..., 0, :]
        logvar = out[..., 1, :].clamp(-8, 6)
        return mean, logvar

    def _cov_mask(self, b, drop, kpm, C, npc):
        """Additive attention mask (B*heads, L, L): learned per-head bias from channel correlations in the calibration
        clip (zero when the clip is dropped), plus -inf on padded / dropped tokens."""
        B = kpm.shape[0]; cal = b["calib"].flatten(2).float()                          # (B, C, T)
        cal = cal - cal.mean(-1, keepdim=True); cal = cal / (cal.norm(dim=-1, keepdim=True) + 1e-6)
        r = cal @ cal.transpose(1, 2)                                                    # (B, C, C) correlation
        feat = torch.stack([r, r.abs(), torch.eye(C, device=r.device).expand(B, C, C)], -1)
        bias = self.cov_mlp(feat).permute(0, 3, 1, 2)                                    # (B, H, C, C)
        bias = bias * (~drop).float()[:, :, None, None]
        ch = torch.cat([torch.arange(C, device=r.device).repeat_interleave(NP), torch.arange(C, device=r.device).repeat_interleave(npc)])
        m = bias[:, :, ch][:, :, :, ch]                                                   # (B, H, L, L)
        m = m.masked_fill(kpm[:, None, None, :], float("-inf"))
        m = m.reshape(B * self.heads, m.shape[-2], m.shape[-1])
        return m.to(torch.get_autocast_gpu_dtype()) if (m.is_cuda and torch.is_autocast_enabled()) else m

def loss_fn(mean, logvar, b):
    m = (b["hidden"] & b["chan_mask"][:, :, None])[..., None].float()                    # hidden cells only
    err2 = (b["target"] - mean) ** 2
    nll = 0.5 * (logvar + err2 * torch.exp(-logvar))
    n = m.sum() * PATCH + 1e-6
    return (nll * m).sum() / n, (err2 * m).sum() / n
