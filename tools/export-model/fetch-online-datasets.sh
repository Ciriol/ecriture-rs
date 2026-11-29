#!/bin/sh
# fetch-online-datasets.sh — télécharge les bases de tracés ONLINE (hors ligne,
# jamais au runtime) dans ~/.cache/ecriture-rs/datasets/ pour entraîner le
# modèle de trajectoires [1,T,F] (voir prepare-online-base.py + train-online.py).
#
# Sources (29/11/2026) :
# - IAM-OnDB (anglais) : sous-ensemble lineStrokes embarqué dans
#   github.com/kmr-rohit/LstmOnlineHTR (data/db, ~14k lignes XML + labels.mlf).
#   La base officielle IAM-OnDB (fki.tic.heia-fr.ch) est derrière formulaire.
#   /!\ IAM-OnDB n'est PLUS téléchargé par défaut : prepare-online-base.py filtre
#   les lignes hors lexique FR (IAM est anglais, en conflit avec le rescoring
#   N-best par le lexique français). Forcer avec FETCH_IAM=1.
# - MathWriting+ (français, expressions maths, InkML) : Zenodo 15091575,
#   https://zenodo.org/records/15091575 (MathWriting+.zip, ~1.1 Go).
# - IRONOFF : distribution officielle morte (a2ia.com/static/datasets/IRONOFF.zip
#   -> 409), aucun miroir libre trouvé (HF/Zenodo/GitHub) — remplacé par
#   MathWriting+ pour le français online. Le zip officiel reste à récupérer
#   manuellement si un jour réouvert ; déposer alors IRONOFF/ dans datasets/.
# - UJIpenChars2 (glyphes isolés, UNipen, UCI ML Repository) :
#   https://archive.ics.uci.edu/dataset/... uji-penchars version2
set -eu

CACHE="${ECRITURE_CACHE:-$HOME/.cache/ecriture-rs}/datasets"
mkdir -p "$CACHE"

# --- IAM-OnDB (subset LstmOnlineHTR) — désactivé par défaut, FETCH_IAM=1 pour forcer ---
if [ "${FETCH_IAM:-0}" = "1" ] && [ ! -d "$CACHE/iamondb/lineStrokes" ]; then
    echo "== IAM-OnDB (sparse clone LstmOnlineHTR data/db)"
    tmp=$(mktemp -d)
    git clone --filter=blob:none --sparse --depth 1 \
        https://github.com/kmr-rohit/LstmOnlineHTR "$tmp/iamon"
    (cd "$tmp/iamon" && git sparse-checkout set data/db)
    mkdir -p "$CACHE/iamondb"
    cp -r "$tmp/iamon/data/db/lineStrokes" "$CACHE/iamondb/"
    cp "$tmp/iamon/data/db/labels.mlf" "$CACHE/iamondb/"
    rm -rf "$tmp"
fi

# --- MathWriting+ (Zenodo, InkML) ---
if [ ! -f "$CACHE/mathwriting.zip" ]; then
    echo "== MathWriting+ (Zenodo 15091575, ~1.1 Go)"
    curl -sL -o "$CACHE/mathwriting.zip" \
        "https://zenodo.org/records/15091575/files/MathWriting+.zip?download=1"
fi
if [ ! -d "$CACHE/mathwriting" ]; then
    echo "== décompression MathWriting+ (train/test InkML)"
    mkdir -p "$CACHE/mathwriting"
    python3 - "$CACHE/mathwriting.zip" "$CACHE/mathwriting" <<'EOF'
import sys, zipfile
zp, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zp)
names = [n for n in z.namelist() if n.endswith('.inkml') and ('/train/' in n or '/test/' in n or '/val/' in n)]
print(f"{len(names)} fichiers .inkml à extraire")
for n in names:
    z.extract(n, out)
print("OK")
EOF
fi

# --- UJIpenChars2 (UCI) ---
if [ ! -f "$CACHE/ujipenchars2.txt" ]; then
    echo "== UJIpenChars2 (UCI ML Repository)"
    curl -sL -o "$CACHE/ujipenchars2.txt" \
        "https://archive.ics.uci.edu/ml/machine-learning-databases/uji-penchars/version2/ujipenchars2.txt"
fi

echo "== base prête dans $CACHE"
du -sh "$CACHE"/* 2>/dev/null || true
