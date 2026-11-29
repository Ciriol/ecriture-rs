#!/usr/bin/env python3
"""prepare-online-base.py — construit la base d'entraînement ONLINE unifiée
(strokes + texte + features [T,8]) à partir des datasets de
~/.cache/ecriture-rs/datasets/ (voir fetch-online-datasets.sh) :

  - iamondb/   : IAM-OnDB (subset LstmOnlineHTR, XML WhiteboardCaptureSession
                 + labels.mlf HTK char-level) — FILTRÉ : seules les lignes dont
                 tous les mots sont dans le lexique FR (assets/lexique-fr.txt)
                 sont gardées (IAM est anglais : quasi tout est supprimé, car un
                 modèle entraîné sur de l'anglais entre en conflit avec le
                 rescoring N-best par le lexique français au décodage)
  - mathwriting/: MathWriting+ (Zenodo 15091575, InkML X/Y/T + label LaTeX),
                 lu directement depuis le zip (Train/Val/Test human)
  - ujipenchars2.txt : UJIpenChars2 (glyphes isolés UNipen)

Sortie : ~/.cache/ecriture-rs/datasets/online-base.parquet
  colonnes : id, source, split, text, T, feats (float32 plat, T*8)
Les features répliquent EXACTEMENT src/ink.rs (strokes_to_features +
resample_n_points, t_per_stroke=8) : même normalisation bbox, mêmes dt/direction.
"""
import os
import re
import sys
import unicodedata
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CACHE = os.environ.get("ECRITURE_CACHE", os.path.expanduser("~/.cache/ecriture-rs"))
DS = os.path.join(CACHE, "datasets")
OUT = os.path.join(DS, "online-base.parquet")
T_PER_STROKE = 8  # == online::T_PER_STROKE

# Lexique FR embarqué dans le dépôt (assets/lexique-fr.txt), pour filtrer IAM-OnDB.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LEXIQUE_FR = os.environ.get("LEXIQUE_FR", os.path.join(REPO_ROOT, "assets", "lexique-fr.txt"))


# ---------------------------------------------------------------- lexique FR
def normalize_word(w):
    """minuscule + sans accents (pour comparer IAM labels et lexique FR)."""
    w = unicodedata.normalize("NFD", w.lower())
    return "".join(c for c in w if not unicodedata.combining(c))


def load_french_lexicon(path=LEXIQUE_FR):
    """Lexique FR -> (set des mots normalisés, {mot: rang}). Le fichier est trié
    par fréquence décroissante dans le corpus source : le rang sert de proxy de
    « mot français cœur » (le corpus web étant mixte FR/EN, les mots anglais
    fréquents y figurent aussi, mais en queue de liste)."""
    words = set()
    ranks = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            w = normalize_word(line.strip())
            if w:
                words.add(w)
                ranks.setdefault(w, i)
    print(f"lexique FR: {len(words)} mots ({path})")
    return words, ranks


# Stopwords anglais les plus fréquents : le lexique FR embarqué (corpus web mixte)
# en contient aussi ("the", "of", "and"...), donc l'appartenance seule ne suffit
# pas à dire qu'un label IAM est français.
EN_STOPWORDS = frozenset("""
the of and a to in is you that it he was for on are with as his they i at be this
have from or one had by word but not what all were we when your can said there use
an each which she do how their if will up other about out many then them these so
some her would make like into him has two more very after first most over such take
than been call its who now people may shall should must upon among while here where
why whom whose am being does did could ought me him her us them my your its our
their mine yours hers ours theirs no yes just only also even still yet already
always never often sometimes usually rarely seldom not
""".split())

# Une ligne IAM n'est gardée que si son rang moyen dans le lexique FR est dans le
# vocabulaire cœur (test empirique : ~2 lignes sur 12 179 passent, le reste du
# corpus IAM étant anglais — c'est l'effet voulu : supprimer IAM-OnDB).
FRENCH_MEAN_RANK = 2000

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)  # tokens alphabétiques


def is_french_label(text, lexicon, ranks):
    """True si le label ne contient que des mots français : tous les tokens
    alphabétiques sont dans le lexique FR, aucun n'est un stopword anglais, et le
    rang moyen est <= FRENCH_MEAN_RANK (vocabulaire cœur français)."""
    words = [normalize_word(w) for w in _WORD_RE.findall(text)]
    if not words:
        return False
    rs = []
    for w in words:
        if w not in lexicon or w in EN_STOPWORDS:
            return False
        rs.append(ranks[w])
    return sum(rs) / len(rs) <= FRENCH_MEAN_RANK


# ---------------------------------------------------------------- features
# Réplication exacte de ink::resample_n_points (f32 pour x/y/p, f64 pour t).
def resample_n_points(pts, n):
    # pts: np.array [M,4] float64 (x,y,t,p) ; x,y,p seront castés f32 en features
    if len(pts) < 2 or n < 2:
        return pts
    xy = pts[:, :2].astype(np.float32)
    d = np.sqrt(((xy[1:] - xy[:-1]) ** 2).sum(axis=1)).astype(np.float32)
    L = float(d.sum())
    if L <= 0.0:
        return np.repeat(pts[:1], n, axis=0)
    step = np.float32(L / (n - 1))
    out = [pts[0]]
    acc = np.float32(0.0)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        di = float(d[i])
        s = np.float32(step - acc)
        while s <= di:
            r = np.float32(s / di) if di > 0 else np.float32(0.0)
            out.append(a + r * (b - a))
            s = np.float32(s + step)
        acc = np.float32(di - (s - step))
    while len(out) < n:
        out.append(out[-1])
    return np.array(out[:n])


def strokes_to_features(strokes, t_per_stroke=T_PER_STROKE):
    """strokes: list of np.array [M,4] (x,y,t,p). Retourne np.array [T,8] f32."""
    allp = np.concatenate(strokes, axis=0)
    min_x, min_y = allp[:, 0].min(), allp[:, 1].min()
    max_x, max_y = allp[:, 0].max(), allp[:, 1].max()
    cx = np.float32((min_x + max_x) / 2.0)
    cy = np.float32((min_y + max_y) / 2.0)
    scale = np.float32(max(max_x - min_x, max_y - min_y, 1.0))
    feats = []
    prev = None
    for s in strokes:
        for p in resample_n_points(s, t_per_stroke):
            px = np.float32((np.float32(p[0]) - cx) / scale)
            py = np.float32((np.float32(p[1]) - cy) / scale)
            if prev is not None:
                dx = np.float32((np.float32(p[0]) - np.float32(prev[0])) / scale)
                dy = np.float32((np.float32(p[1]) - np.float32(prev[1])) / scale)
                dt = np.float32(min(max((p[2] - prev[2]) / 0.1, 0.0), 1.0))
            else:
                dx = dy = dt = np.float32(0.0)
            direction = np.float32(np.arctan2(dy, dx))
            feats.append([px, py, dx, dy, dt, np.float32(p[3]),
                          np.cos(direction), np.sin(direction)])
            prev = p
    return np.array(feats, dtype=np.float32)


# ---------------------------------------------------------------- IAM-OnDB
def parse_mlf(path):
    """labels.mlf HTK -> {basename_sans_ext: texte} ('sp' -> ' ')."""
    labels = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [l.strip() for l in f]
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith('"') and l.endswith('.lab"'):
            base = os.path.basename(l[1:-5])  # a02-050-01
            chars = []
            i += 1
            while i < len(lines) and lines[i] != ".":
                c = lines[i]
                chars.append(" " if c == "sp" else c)
                i += 1
            labels[base] = "".join(chars)
        i += 1
    return labels


def load_iamondb(root, french_lexicon=None):
    """IAM-OnDB -> [(id, texte, strokes)]. Si `french_lexicon` = (mots, rangs) est
    fourni, ne garde que les lignes 100 % françaises (voir is_french_label) :
    IAM est un corpus anglais, et un modèle entraîné sur de l'anglais entre en
    conflit avec le rescoring N-best par le lexique FR au décodage CTC."""
    mlf = os.path.join(root, "labels.mlf")
    ls = os.path.join(root, "lineStrokes")
    if not os.path.isdir(ls):
        print("IAM-OnDB: absent (non téléchargé) — ignoré")
        return []
    labels = parse_mlf(mlf)
    out = []
    n_missing = 0
    n_dropped = 0
    for dirpath, _dirs, files in os.walk(ls):
        for fn in files:
            if not fn.endswith(".xml"):
                continue
            base = fn[:-4]
            if base not in labels:
                n_missing += 1
                continue
            text = labels[base]
            if french_lexicon is not None and not is_french_label(text, *french_lexicon):
                n_dropped += 1
                continue
            try:
                tree = ET.parse(os.path.join(dirpath, fn))
            except ET.ParseError:
                continue
            strokes = []
            for st in tree.getroot().iter("Stroke"):
                pts = []
                for p in st.iter("Point"):
                    pts.append([float(p.get("x")), float(p.get("y")),
                                float(p.get("time", 0.0)), 1.0])
                if pts:
                    strokes.append(np.array(pts, dtype=np.float64))
            if not strokes:
                continue
            out.append((f"iamondb/{base}", text, strokes))
    print(f"IAM-OnDB: {len(out)} lignes gardées"
          + (f" ({n_dropped} supprimées : label non 100 % français)" if french_lexicon is not None else "")
          + f" ({n_missing} sans label ignorées)")
    return out


# ---------------------------------------------------------------- MathWriting+
def load_mathwriting(zip_path, split_tag, limit, rng):
    """Retourne [(id, source, split, texte, strokes)] ; split_tag = Train/Val/Test."""
    z = zipfile.ZipFile(zip_path)
    names = [n for n in z.namelist()
             if n.startswith(f"MathWriting+/{split_tag}/") and n.endswith(".inkml")]
    if len(names) > limit:
        idx = rng.choice(len(names), size=limit, replace=False)
        names = [names[i] for i in idx]
    split = {"Train": "train", "Val": "val", "Test": "test"}[split_tag]
    out = []
    for n in names:
        try:
            root = ET.fromstring(z.read(n))
        except ET.ParseError:
            continue
        ns = "{http://www.w3.org/2003/InkML}"
        label = None
        for a in root.findall(f"{ns}annotation"):
            if a.get("type") == "label":
                label = a.text
                break
        traces = root.findall(f"{ns}trace")  # top-level uniquement
        strokes = []
        for t in traces:
            vals = [float(v) for v in re.split(r"[,\s]+", t.text.strip()) if v]
            if len(vals) % 3 != 0:
                vals = vals[: len(vals) - len(vals) % 3]
            arr = np.array(vals, dtype=np.float64).reshape(-1, 3)
            pts = np.column_stack([arr[:, 0], arr[:, 1], arr[:, 2] / 1000.0,
                                   np.ones(len(arr))])  # T ms -> s, pression 1.0
            if len(pts) >= 1:
                strokes.append(pts)
        if label and strokes:
            out.append((f"mathwriting/{os.path.basename(n)[:-6]}", "mathwriting",
                        split, label, strokes))
    print(f"MathWriting+ {split_tag}: {len(out)} expressions retenues")
    return out


# ---------------------------------------------------------------- UJIpenChars2 (UCI)
def load_ujipenchars(path, rng, max_per_char=None):
    """UJIpenChars2 (UNipen .txt) -> [(id, 'ujipenchars', split, label, strokes)].
    Pas de timestamps dans UNipen : t = index*16 ms synthétique, pression 1.0."""
    samples = []
    cur_label, strokes, n_strokes, in_points = None, [], 0, 0
    per_char = {}

    def flush():
        nonlocal cur_label, strokes, n_strokes, in_points
        if cur_label is not None and strokes:
            if max_per_char is None or per_char.get(cur_label, 0) < max_per_char:
                per_char[cur_label] = per_char.get(cur_label, 0) + 1
                samples.append((f"ujipenchars/{len(samples):06d}", cur_label, strokes.copy()))
        cur_label, strokes, n_strokes, in_points = None, [], 0, 0

    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("//"):
                continue
            if line.startswith("WORD"):
                flush()
                parts = line.split()
                cur_label = parts[1] if len(parts) > 1 else None
            elif line.startswith("NUMSTROKES"):
                n_strokes = int(line.split()[1]) if len(line.split()) > 1 else 0
            elif line.startswith("POINTS"):
                in_points = int(line.split()[1])
                pts_part = line.split("#", 1)[1] if "#" in line else ""
                vals = [float(v) for v in pts_part.split()]
                arr = np.array(vals[: 2 * (len(vals) // 2)], dtype=np.float64).reshape(-1, 2)
                pts = np.column_stack([
                    arr[:, 0], arr[:, 1],
                    np.arange(len(arr), dtype=np.float64) * 0.016,
                    np.ones(len(arr)),
                ])
                if len(pts):
                    strokes.append(pts)
            elif line.startswith("DELAY"):
                pass  # pas de gestion du délai inter-strokes ici
    flush()
    # split 90/5/5 aléatoire
    rng.shuffle(samples)
    n = len(samples)
    out = []
    for i, (sid, label, strokes) in enumerate(samples):
        split = "train" if i < int(0.9 * n) else ("val" if i < int(0.95 * n) else "test")
        out.append((sid, "ujipenchars", split, label, strokes))
    print(f"UJIpenChars2: {len(out)} glyphes (labels distincts: {len(per_char)})")
    return out


# ---------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(42)
    samples = []
    # Filtre lexique FR sur IAM-OnDB (voir docstring) : on ne garde que les
    # séquences 100 % françaises (tous les mots dans le lexique FR, aucun
    # stopword anglais, rang moyen dans le vocabulaire cœur).
    french_lex = load_french_lexicon() if os.path.isdir(os.path.join(DS, "iamondb")) else None
    iam = load_iamondb(os.path.join(DS, "iamondb"), french_lex)
    mw_zip = os.path.join(DS, "mathwriting.zip")
    if os.path.exists(mw_zip):
        samples += load_mathwriting(mw_zip, "Train", 40000, rng)
        samples += load_mathwriting(mw_zip, "Val", 3000, rng)
        samples += load_mathwriting(mw_zip, "Test", 3000, rng)
    uji = os.path.join(DS, "ujipenchars2.txt")
    if os.path.exists(uji):
        samples += load_ujipenchars(uji, rng)

    # IAM -> split aléatoire 90/5/5
    rng.shuffle(iam)
    n = len(iam)
    for i, (sid, text, strokes) in enumerate(iam):
        split = "train" if i < int(0.9 * n) else ("val" if i < int(0.95 * n) else "test")
        samples.append((sid, "iamondb", split, text, strokes))

    rows = []
    for sid, src, split, text, strokes in samples:
        feats = strokes_to_features(strokes)
        rows.append((sid, src, split, text, feats.shape[0],
                     feats.astype(np.float32).ravel()))

    table = pa.table({
        "id": pa.array([r[0] for r in rows]),
        "source": pa.array([r[1] for r in rows]),
        "split": pa.array([r[2] for r in rows]),
        "text": pa.array([r[3] for r in rows]),
        "T": pa.array([r[4] for r in rows], pa.int32()),
        "feats": pa.array([r[5].tolist() for r in rows], pa.list_(pa.float32())),
    })
    pq.write_table(table, OUT)
    print(f"== base écrite: {OUT} ({len(rows)} échantillons)")
    from collections import Counter
    print(Counter((r[1], r[2]) for r in rows))


if __name__ == "__main__":
    main()
