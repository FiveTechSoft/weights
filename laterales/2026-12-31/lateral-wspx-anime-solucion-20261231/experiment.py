"""Solucion wspx-anime: VAE pequeno ENTRENADO + fit_tensor_closed_form.

Retorno al ultimo positivo del diagnostico: el encoder debe tener
semantica (como el VAE de Wan). Entrenamiento estandar como oraculo
solo para crear ese encoder; la edicion de estilo es cerrada, sin
gradiente, solo tensores conv del encoder, decodificador intacto.
Puerta en PLAN.md (validate_plan MCP 17/17 antes de medir).
"""
import copy, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "parche" / "engine"))
from fit_tensor_closed_form import fit_closed_form, placebo_same_norm, constant_same_norm  # noqa

torch.set_num_threads(4)
S = 32

# ---------- escenas pareadas foto/dibujo ----------
def scene(rng):
    bg = rng.uniform(0.55, 0.9, 3)
    fg = rng.uniform(0.05, 0.75, 3)
    if np.abs(bg - fg).mean() < 0.25:
        fg = 1 - fg
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
    shape = rng.integers(0, 3)
    cx, cy = rng.uniform(10, 22, 2)
    r = rng.uniform(5, 9)
    if shape == 0:
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - r
    elif shape == 1:
        d = np.maximum(np.abs(xx - cx), np.abs(yy - cy)) - r * 0.85
    else:
        d = np.maximum(np.abs(xx - cx) * 0.9 + (yy - cy) * 0.55,
                       -(yy - cy)) - r * 0.8
    mask = d < 0
    # foto: sombreado suave, borde difuso, textura
    shade = 0.75 + 0.45 * (xx / S) + 0.2 * np.sin(yy / 3.1)
    alpha = 1 / (1 + np.exp(d * 1.4))
    photo = np.zeros((S, S, 3))
    for c in range(3):
        photo[..., c] = (bg[c] * (0.85 + 0.3 * yy / S)) * (1 - alpha) \
            + fg[c] * shade * alpha
    photo += rng.normal(0, 0.02, photo.shape)
    # dibujo: color plano posterizado + contorno oscuro
    draw = np.tile(np.round(bg * 4) / 4, (S, S, 1)).copy()
    draw[mask] = np.round(fg * 4) / 4
    draw[np.abs(d) < 1.1] = 0.05
    return (np.clip(photo, 0, 1).astype(np.float32),
            np.clip(draw, 0, 1).astype(np.float32), mask)


def batch(rng, n):
    ph, dr, mk = zip(*[scene(rng) for _ in range(n)])
    t = lambda a: torch.tensor(np.stack(a)).permute(0, 3, 1, 2)
    return t(ph), t(dr), np.stack(mk)

# ---------- VAE pequeno ----------
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Conv2d(3, 16, 3, 2, 1)
        self.enc2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.enc3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.mu = nn.Conv2d(32, 8, 3, 1, 1)
        self.logvar = nn.Conv2d(32, 8, 3, 1, 1)
        self.dec1 = nn.Conv2d(8, 32, 3, 1, 1)
        self.dec2 = nn.ConvTranspose2d(32, 16, 4, 2, 1)
        self.dec3 = nn.ConvTranspose2d(16, 3, 4, 2, 1)

    def encode(self, x):
        h = F.silu(self.enc1(x)); h = F.silu(self.enc2(h)); h = F.silu(self.enc3(h))
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        h = F.silu(self.dec1(z)); h = F.silu(self.dec2(h))
        return torch.sigmoid(self.dec3(h))

    def forward(self, x, sample=True):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) * 0.1 if sample else mu
        return self.decode(z), mu, lv

EDIT_LAYERS = ["enc2", "enc3", "mu"]  # analogos down/mid/conv_out

def train_vae(seed=7, steps=1500):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = VAE(); opt = torch.optim.Adam(m.parameters(), 3e-3)
    pool_ph, pool_dr, _ = batch(rng, 1024)  # pool pregenerado, muestreo por paso
    pool = torch.cat([pool_ph, pool_dr])
    for i in range(steps):
        idx = torch.tensor(rng.integers(0, len(pool), 48))
        x = pool[idx]
        out, mu, lv = m(x)
        loss = F.mse_loss(out, x) + 1e-4 * (-0.5 * (1 + lv - mu**2 - lv.exp()).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    return m

# ---------- captura de parches / objetivos ----------
def layer_io(model, name, x):
    """Entrada y pre-activacion de la capa conv `name` para x."""
    h = x
    for ln in ["enc1", "enc2", "enc3", "mu"]:
        conv = getattr(model, ln)
        pre = conv(h)
        if ln == name:
            return h, pre
        h = F.silu(pre) if ln != "mu" else pre
    raise KeyError(name)

def patches(h, k=3, stride=1):
    # h:(N,C,H,W) -> parches en posiciones de salida (stride), orden (c,kh,kw)
    p = F.unfold(h, k, padding=1)          # (N, C*k*k, H*W)
    n, d, _ = p.shape
    p = p.permute(0, 2, 1).reshape(n, h.shape[2], h.shape[3], d)
    p = p[:, ::stride, ::stride, :]
    return p.reshape(-1, d).numpy().astype(np.float64)

def edit_model(base, photos, draws, lam, mode="aligned", seed=42):
    """Edicion secuencial cerrada; mode = brazo de control."""
    m = copy.deepcopy(base)
    rng = np.random.default_rng(seed)
    infos = {}
    for name in EDIT_LAYERS:
        conv = getattr(m, name)
        with torch.no_grad():
            h_in, _ = layer_io(m, name, photos)
            _, target_pre = layer_io(base, name, draws)
        x = patches(h_in, stride=conv.stride[0])
        y = target_pre.permute(0, 2, 3, 1).reshape(-1, target_pre.shape[1]).numpy().astype(np.float64)
        y = y - conv.bias.detach().numpy().astype(np.float64)  # sesgo intacto, fuera del ajuste
        if mode == "global":
            y = np.tile(y.mean(0, keepdims=True), (len(y), 1))
        elif mode == "shuffled":
            y = y[rng.permutation(len(y))]
        w0 = conv.weight.detach().numpy().reshape(conv.weight.shape[0], -1).astype(np.float64)
        w, info = fit_closed_form(w0, x, y, lam)
        if mode == "placebo":
            w = placebo_same_norm(w0, info["delta_frobenius"], seed)
        elif mode == "constant":
            w = constant_same_norm(w0, info["delta_frobenius"])
        with torch.no_grad():
            conv.weight.copy_(torch.tensor(w.reshape(conv.weight.shape)))
        infos[name] = info
    return m, infos

@torch.no_grad()
def evaluate(base, model, photos, draws, masks):
    out = model(photos, sample=False)[0]
    base_out = base(photos, sample=False)[0]
    mse = F.mse_loss(out, draws).item()
    mse_base = F.mse_loss(base_out, draws).item()
    # centroide de la forma: distancia al color de fondo (esquina)
    cents = []
    for i in range(len(photos)):
        bgc = draws[i, :, 0, 0]
        dist = (out[i] - bgc[:, None, None]).abs().mean(0).numpy()
        pred = dist > 0.12
        if pred.sum() < 5:
            cents.append(99.0); continue
        yy, xx = np.mgrid[0:S, 0:S]
        c_pred = np.array([(xx * pred).sum() / pred.sum(), (yy * pred).sum() / pred.sum()])
        mk = masks[i]
        c_true = np.array([(xx * mk).sum() / mk.sum(), (yy * mk).sum() / mk.sum()])
        cents.append(float(np.linalg.norm(c_pred - c_true)))
    return {"mse_draw": mse, "mse_base": mse_base,
            "reduction_pct": 100 * (1 - mse / mse_base),
            "centroid_px": float(np.median(cents))}

def hashes(model):
    return {n: hashlib.sha256(p.detach().numpy().tobytes()).hexdigest()
            for n, p in model.named_parameters()}

def main():
    t0 = time.time()
    base = train_vae()
    torch.save(base.state_dict(), HERE / "vae_checkpoint.pt")
    with torch.no_grad():
        ph, dr, _ = batch(np.random.default_rng(999), 60)
        recon = F.mse_loss(base(dr, sample=False)[0], dr).item()
    print(f"VAE entrenado, recon dibujo MSE={recon:.5f} ({time.time()-t0:.0f}s)")

    rng_fit = np.random.default_rng(100)
    fit_ph, fit_dr, _ = batch(rng_fit, 384)          # maestro pareado (como el frame rescatado)
    dev_ph, dev_dr, dev_mk = batch(np.random.default_rng(200), 40)
    best = None
    for lam in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        m, _ = edit_model(base, fit_ph, fit_dr, lam)
        ev = evaluate(base, m, dev_ph, dev_dr, dev_mk)
        print(f"dev lambda={lam}: reduccion {ev['reduction_pct']:.1f}% centroide {ev['centroid_px']:.2f}px")
        if best is None or ev["reduction_pct"] > best[1]["reduction_pct"]:
            best = (lam, ev)
    lam = best[0]
    print("lambda elegida en dev:", lam)

    sealed_ph, sealed_dr, sealed_mk = batch(np.random.default_rng(31337), 60)
    results = {"lambda_dev": lam, "recon_draw_mse": recon, "arms": {}}
    base_hash = hashes(base)
    for mode in ["aligned", "global", "shuffled", "placebo", "constant"]:
        m, infos = edit_model(base, fit_ph, fit_dr, lam, mode=mode)
        ev = evaluate(base, m, sealed_ph, sealed_dr, sealed_mk)
        changed = [n for n, h in hashes(m).items() if h != base_hash[n]]
        ev["changed_tensors"] = changed
        ev["bytes_edited_fp16"] = int(sum(
            getattr(base, n).weight.numel() * 2 for n in EDIT_LAYERS))
        ev["delta_norms"] = {n: infos[n]["delta_frobenius"] for n in EDIT_LAYERS}
        results["arms"][mode] = ev
        print(mode, {k: ev[k] for k in ("reduction_pct", "centroid_px", "changed_tensors")})

    a = results["arms"]["aligned"]
    controls = ["global", "shuffled", "placebo", "constant"]
    gate = {
        "reduction>=50": a["reduction_pct"] >= 50,
        "beat_controls>=20pp": all(a["reduction_pct"] - results["arms"][c]["reduction_pct"] >= 20 for c in controls),
        "centroid<=1.5px": a["centroid_px"] <= 1.5,
        "only_encoder_conv_changed": set(a["changed_tensors"]) ==
            {f"{n}.weight" for n in EDIT_LAYERS},
        "decoder_byte_identical": all(
            not n.startswith("dec") for n in a["changed_tensors"]),
    }
    results["gate"] = gate
    results["verdict"] = "POSITIVO" if all(gate.values()) else "NEGATIVO"
    results["seconds"] = round(time.time() - t0, 1)
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    print("PUERTA", gate, "=>", results["verdict"])

if __name__ == "__main__":
    main()
