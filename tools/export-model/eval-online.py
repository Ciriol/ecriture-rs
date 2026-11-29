#!/usr/bin/env python3
"""eval-online.py — évalue le modèle de trajectoires entraîné (model.pth) sur le
split test de online-base.parquet : CER glouton + latence moyenne par échantillon.

  tools/export-model/.venv/bin/python tools/export-model/eval-online.py \
      [--model ~/.cache/ecriture-rs/online/model.pth] [--limit 1500]
"""
import argparse
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

CACHE = os.environ.get("ECRITURE_CACHE", os.path.expanduser("~/.cache/ecriture-rs"))


def greedy_ctc(logits, blank=0):
    ids = logits.argmax(dim=-1).tolist()
    out, prev = [], blank
    for i in ids:
        if i != blank and i != prev:
            out.append(i)
        prev = i
    return out


def cer(ref, hyp):
    la, lb = len(ref), len(hyp)
    d = list(range(lb + 1))
    for i in range(1, la + 1):
        prev, d[0] = d[0], i
        for j in range(1, lb + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
    return d[lb] / max(la, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(CACHE, "online", "model.pth"))
    ap.add_argument("--syms", default=os.path.join(CACHE, "online", "syms.txt"))
    ap.add_argument("--base", default=os.path.join(CACHE, "datasets", "online-base.parquet"))
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 8)
    # syms.txt : "<sym> <idx>" par ligne ; <space> = espace
    i2c = {}
    for l in open(args.syms, encoding="utf-8"):
        parts = l.rstrip("\n").rsplit(" ", 1)
        i2c[int(parts[1])] = parts[0]
    n_classes = len(i2c)

    sd = torch.load(args.model, map_location="cpu", weights_only=True)
    # infère l'arch depuis les poids
    d = sd["down.0.weight"].shape[0]
    layers = sum(1 for k in sd if k.startswith("enc.layers.") and k.endswith("self_attn.in_proj_weight"))
    heads = 4
    ff = sd["enc.layers.0.linear1.weight"].shape[0]
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "train_online", os.path.join(os.path.dirname(__file__), "train-online.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.TinyTransformer(8, d, layers, heads, ff, n_classes)
    model.load_state_dict(sd)
    model.eval()

    t = pq.read_table(args.base)
    all_test = [i for i, s in enumerate(t.column("split").to_pylist()) if s == "test"]
    rng = np.random.default_rng(0)
    rng.shuffle(all_test)
    idx = all_test[: args.limit]
    X = [np.array(t.column("feats")[i].as_py(), dtype=np.float32).reshape(t.column("T")[i].as_py(), 8)
         for i in idx]
    c2i = {}
    for l in open(args.syms, encoding="utf-8"):
        parts = l.rstrip("\n").rsplit(" ", 1)
        c2i[parts[0] if parts[0] != "<space>" else " "] = int(parts[1])
    texts = t.column("text").to_pylist()
    Y = [[c2i.get(c, 2) for c in texts[i]] for i in idx]
    srcs = t.column("source").to_pylist()

    cer_l, n, lat = 0.0, 0, []
    with torch.no_grad():
        for b0 in range(0, len(X), args.batch):
            xs, ys = X[b0 : b0 + args.batch], Y[b0 : b0 + args.batch]
            Tm = max(len(x) for x in xs)
            x = torch.zeros(len(xs), Tm, 8)
            ilens = torch.tensor([mod.t_out(len(v)) for v in xs])
            for i, v in enumerate(xs):
                x[i, : len(v)] = torch.from_numpy(v)
            t0 = time.time()
            logits = model(x)
            lat.append((time.time() - t0) / len(xs) * 1000)
            lp = F.log_softmax(logits, dim=-1)
            for b in range(len(xs)):
                hyp = greedy_ctc(lp[b, : ilens[b]])
                cer_l += cer(ys[b], hyp)
                n += 1
    print(f"TEST n={n}  CER={cer_l / max(n, 1):.4f}  latence moy={np.mean(lat):.1f} ms/ech "
          f"(CPU {torch.get_num_threads()} threads, batch {args.batch})")
    # détail par source
    cer_src = {}
    with torch.no_grad():
        for b0 in range(0, len(X), args.batch):
            xs, ys = X[b0 : b0 + args.batch], Y[b0 : b0 + args.batch]
            Tm = max(len(x) for x in xs)
            x = torch.zeros(len(xs), Tm, 8)
            ilens = torch.tensor([mod.t_out(len(v)) for v in xs])
            for i, v in enumerate(xs):
                x[i, : len(v)] = torch.from_numpy(v)
            lp = F.log_softmax(model(x), dim=-1)
            for b in range(len(xs)):
                hyp = greedy_ctc(lp[b, : ilens[b]])
                cer_src.setdefault(srcs[idx[b0 + b]], []).append(cer(ys[b], hyp))
    for s, cs in cer_src.items():
        print(f"  {s}: n={len(cs)} CER={np.mean(cs):.4f}")


if __name__ == "__main__":
    main()
