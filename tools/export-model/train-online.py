#!/usr/bin/env python3
"""train-online.py — entraîne le petit modèle de trajectoires [1,T,8] (encodeur
transformer + CTC) sur online-base.parquet (voir prepare-online-base.py), puis
exporte en ONNX (axe T dynamique) + syms.txt pour le runtime rten de l'app
(--online-model, voir src/online.rs).

Usage (hors ligne uniquement, jamais au runtime) :
  tools/export-model/.venv/bin/python tools/export-model/train-online.py \
      [--epochs 15] [--batch 64] [--d 128] [--layers 3] [--out DIR]

Sortie par défaut : ~/.cache/ecriture-rs/online/{model.onnx,syms.txt,model.pth}
"""
import argparse
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE = os.environ.get("ECRITURE_CACHE", os.path.expanduser("~/.cache/ecriture-rs"))
BASE = os.path.join(CACHE, "datasets", "online-base.parquet")
OUT = os.path.join(CACHE, "online")


def t_out(T):
    """Longueur de sortie temporelle après les 2 conv stride-2 (k=3, p=1)."""
    T = (T - 1) // 2 + 1
    return (T - 1) // 2 + 1


class TinyTransformer(nn.Module):
    """2x Conv1d stride-2 (T -> T/4) + pos. emb. + N couches transformer
    (pre-norm) + Linear(D->C). Le sous-échantillonnage temporel est essentiel
    pour le CTC sur les longues lignes (ratio T/label)."""

    def __init__(self, f_in, d, layers, heads, ff, n_classes, max_t=2048, dropout=0.1):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv1d(f_in, d, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(d, d, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.pos = nn.Embedding(max_t, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=ff,
            batch_first=True, norm_first=True, dropout=dropout, activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_classes)

    def forward(self, x):  # x: [B, T, 8] -> logits [B, T/4, C]
        B, T, _ = x.shape
        h = self.down(x.transpose(1, 2)).transpose(1, 2)  # [B, T/4, d]
        T2 = h.shape[1]
        h = h + self.pos.weight[:T2].unsqueeze(0)
        h = self.enc(h)
        return self.out(self.norm(h))  # [B, T/4, C] logits


def greedy_ctc(logits, blank=0):
    """logits [T, C] -> texte."""
    ids = logits.argmax(dim=-1).tolist()
    out, prev = [], blank
    for i in ids:
        if i != blank and i != prev:
            out.append(i)
        prev = i
    return out


def cer(ref_ids, hyp_ids):
    """Levenshtein / len(ref) sur listes d'ids."""
    la, lb = len(ref_ids), len(hyp_ids)
    d = list(range(lb + 1))
    for i in range(1, la + 1):
        prev, d[0] = d[0], i
        for j in range(1, lb + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ref_ids[i - 1] != hyp_ids[j - 1]))
    return d[lb] / max(la, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-t", type=int, default=1500)
    ap.add_argument("--train-limit", type=int, default=20000)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export-only", action="store_true",
                    help="ré-exporte model.pth en ONNX sans dropout (sans entraîner)")
    args = ap.parse_args()

    if args.export_only:
        sd = torch.load(os.path.join(args.out, "model.pth"), map_location="cpu", weights_only=True)
        d = sd["down.0.weight"].shape[0]
        layers = sum(1 for k in sd if k.startswith("enc.layers.") and k.endswith("self_attn.in_proj_weight"))
        ff = sd["enc.layers.0.linear1.weight"].shape[0]
        n_classes = sd["out.weight"].shape[0]
        m = TinyTransformer(8, d, layers, args.heads, ff, n_classes, dropout=0.0)
        m.load_state_dict(sd)
        m.eval()
        os.makedirs(args.out, exist_ok=True)
        onnx_path = os.path.join(args.out, "model.onnx")
        torch.onnx.export(m, torch.randn(1, 16, 8), onnx_path,
                          input_names=["x"], output_names=["logits"],
                          dynamic_axes={"x": {1: "T"}, "logits": {1: "T"}},
                          opset_version=17)
        import onnx
        mo = onnx.load(onnx_path)
        onnx.save_model(mo, onnx_path, save_as_external_data=False)
        if os.path.exists(onnx_path + ".data"):
            os.remove(onnx_path + ".data")
        print("export OK:", onnx_path, os.path.getsize(onnx_path), "o")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 8)
    # GPU si disponible (admin-dev : T600), sinon CPU.
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} ({p.total_memory / 1e9:.1f} Go VRAM)")
    print(f"threads torch: {torch.get_num_threads()}, device: {dev}")

    t = pq.read_table(BASE)
    ids = t.column("id").to_pylist()
    srcs = t.column("source").to_pylist()
    splits = t.column("split").to_pylist()
    texts = t.column("text").to_pylist()
    Ts = t.column("T").to_pylist()
    feats_col = t.column("feats")

    # charset depuis les textes train ; l'espace est <space>, jamais un
    # caractère littéral (sinon la ligne syms.txt "  N" casse le parser)
    chars = sorted(c for c in set("".join(texts[i] for i, s in enumerate(splits) if s == "train")) if not c.isspace())
    syms = ["<ctc>", "<space>", "<unk>"] + chars
    c2i = {c: i for i, c in enumerate(syms)}
    n_classes = len(syms)
    print(f"charset: {n_classes} classes ({len(chars)} caractères)")

    def enc_text(s):
        return [c2i.get("<space>" if c.isspace() else c, 2) for c in s]  # blanc -> <space>, inconnu -> <unk>

    def load_split(name):
        X, Y, meta = [], [], []
        for i in np.where(np.array(splits) == name)[0]:
            T = Ts[i]
            if T < 1 or T > args.max_t:
                continue
            y = enc_text(texts[i])
            if not y or len(y) > T:
                continue
            x = np.array(feats_col[i].as_py(), dtype=np.float32).reshape(T, 8)
            X.append(x)
            Y.append(y)
            meta.append((ids[i], srcs[i], texts[i]))
        # tri par longueur pour des batchs homogènes
        order = np.argsort([len(x) for x in X])
        return [X[i] for i in order], [Y[i] for i in order], [meta[i] for i in order]

    Xtr, Ytr, Mtr = load_split("train")
    Xtr, Ytr, Mtr = Xtr[: args.train_limit], Ytr[: args.train_limit], Mtr[: args.train_limit]
    Xva, Yva, Mva = load_split("val")
    Xte, Yte, Mte = load_split("test")
    print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)}")

    model = TinyTransformer(8, args.d, args.layers, args.heads, args.ff, n_classes).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def batches(X, Y, bs):
        for i in range(0, len(X), bs):
            yield X[i:i + bs], Y[i:i + bs]

    def collate(xs, ys):
        Tm = max(len(x) for x in xs)
        B = len(xs)
        x = torch.zeros(B, Tm, 8, device=dev)
        ilens = torch.tensor([t_out(len(v)) for v in xs], dtype=torch.long, device=dev)
        for i, v in enumerate(xs):
            x[i, : len(v)] = torch.from_numpy(v)
        tlens = torch.tensor([len(v) for v in ys], dtype=torch.long, device=dev)
        y = torch.zeros(B, max(tlens), dtype=torch.long, device=dev)
        for i, v in enumerate(ys):
            y[i, : len(v)] = torch.tensor(v, dtype=torch.long)
        return x, ilens, y, tlens

    @torch.no_grad()
    def evaluate(X, Y, limit=800):
        model.eval()
        cer_l, n = 0.0, 0
        t0 = time.time()
        for xs, ys in batches(X[:limit], Y[:limit], args.batch):
            x, ilens, y, tlens = collate(xs, ys)
            logits = model(x)  # [B,T,C]
            lp = F.log_softmax(logits, dim=-1)
            for b in range(x.shape[0]):
                hyp = greedy_ctc(lp[b, : ilens[b]])
                cer_l += cer(ys[b], hyp)
                n += 1
        dt = time.time() - t0
        model.train()
        return cer_l / max(n, 1), dt / max(n, 1) * 1000

    best_cer = 1e9
    os.makedirs(args.out, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        t0 = time.time()
        for xs, ys in batches(Xtr, Ytr, args.batch):
            x, ilens, y, tlens = collate(xs, ys)
            logits = model(x)
            lp = F.log_softmax(logits, dim=-1)  # [B,T,C]
            loss = ctc(lp.permute(1, 0, 2), y, ilens, tlens)  # CTCLoss veut [T,B,C]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        vcer, ms = evaluate(Xva, Yva)
        print(f"epoch {ep:2d}/{args.epochs}  loss={tot / max(nb, 1):.4f}  "
              f"val CER={vcer:.4f}  ({ms:.1f} ms/ech, {time.time() - t0:.0f}s)")
        if vcer < best_cer:
            best_cer = vcer
            torch.save(model.state_dict(), os.path.join(args.out, "model.pth"))
            # export ONNX, axe T dynamique — avec un clone SANS dropout et en
            # eval (sinon le graphe embarque des noeuds Dropout que rten refuse)
            dummy = torch.randn(1, 16, 8, device=dev)
            onnx_path = os.path.join(args.out, "model.onnx")
            m_export = TinyTransformer(8, args.d, args.layers, args.heads, args.ff,
                                       n_classes, dropout=0.0).to(dev)
            m_export.load_state_dict(model.state_dict())
            m_export.eval()
            torch.onnx.export(
                m_export, dummy, onnx_path,
                input_names=["x"], output_names=["logits"],
                dynamic_axes={"x": {1: "T"}, "logits": {1: "T"}},
                opset_version=17,
            )
            # embarque les poids dans le .onnx (pas de fichier .onnx.data)
            try:
                import onnx
                m = onnx.load(onnx_path)
                onnx.save_model(m, onnx_path, save_as_external_data=False)
                data_f = onnx_path + ".data"
                if os.path.exists(data_f):
                    os.remove(data_f)
            except ImportError:
                pass
            model.to(dev)
            with open(os.path.join(args.out, "syms.txt"), "w", encoding="utf-8") as f:
                for i, c in enumerate(syms):
                    f.write(f"{c} {i}\n")
            print(f"  -> meilleur modèle sauvegardé (val CER={best_cer:.4f})")

    # éval finale test
    model.load_state_dict(torch.load(os.path.join(args.out, "model.pth"), weights_only=True))
    tcer, ms = evaluate(Xte, Yte, limit=1500)
    print(f"== TEST CER={tcer:.4f}  latence={ms:.1f} ms/ech (device={dev}, {torch.get_num_threads()} threads CPU)")


if __name__ == "__main__":
    main()
