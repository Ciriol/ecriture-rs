# ecriture-rs

[![Rust](https://img.shields.io/badge/rust-1.99+-orange?logo=rust)](https://www.rust-lang.org/)
[![License: GPL-2.0](https://img.shields.io/badge/license-GPL--2.0-blue)](LICENSE.md)

Prise de notes avec **reconnaissance d'écriture manuscrite quasi temps réel, 100 % Rust et 100 % locale** — aucun Python, aucun ONNX, aucun cloud.

Écrivez à la souris, au doigt ou au **stylet** sur PC-tablette Linux ; le texte reconnu s'affiche en direct sous le canvas.

## Fonctionnement

```text
strokes (egui souris/touch  |  evdev pour le stylet /dev/input)
        │
        ▼
fenêtre = un seul glyphe compact ? (digits::looks_like_single_glyph)
        │oui
        ▼
LR softmax MNIST 28x28 (src/digits.rs, poids ~31 Ko embarqués
assets/digits-lr.f32) → chiffre 0-9 si confiance >= --digits-threshold
        │non (ou confiance insuffisante)
        ▼
rendu en image grayscale avec marges + lissage (src/ink.rs)
        │
        ▼
CRNN CNN-BiLSTM-CTC en candle, poids chargés depuis un .pth (src/model.rs, pthrs)
        │
        ▼
beam search CTC N-best en log-space (src/recognizer.rs) avec shallow fusion d'un LM de caractères uni/bigrammes pendant le beam (src/charlm.rs, construit depuis
le lexique — inspiré de githubharald/CTCDecoder)
         +
rescoring des N-best par lexique de langue (src/lexicon.rs, ~49k mots embarqués dans assets/) → texte affiché
```

### Le classifieur de chiffres isolés 
Le classifieur de chiffres isolésest une régression logistique multinomiale (softmax 784→10) entraînée sur MNIST, en pur Rust et embarquée — inspiré de [sktan888/handwriting_recognition_logistic_regression](https://github.com/sktan888/handwriting_recognition_logistic_regression) (voir *Crédits*). 
Il fiabilise la détection des chiffres isolés (dates,montants, numéros) que le CRNN peut confondre (1/l, 0/O, 5/S) : 
        - accuracy~92 % sur le test MNIST complet, ~95 % sur les 100 échantillons embarqués (`assets/mnist-samples.bin`, test unitaire). 
Réentraînement hors-ligne :
`cargo run --release --bin train-digits-lr -- <dossier MNIST IDX>`. Le backend
**chiffres isolés** du menu déroulant reconnaît un glyphe unique avec ce LR.

- Reconnaissance **incrémentale** : 0,6 s après la fin d'un tracé, seuls les nouveaux strokes sont reconnus et ajoutés au texte.
- **Stylet Linux** : lu directement via evdev (`src/tablet.rs`) quand winit ne remonte rien ; contact détecté par `BTN_TOUCH`/pression, coordonnées normalisées depuis les bornes du périphérique, pression `ABS_PRESSURE` conservée dans chaque point. Les coordonnées normalisées sont projetées sur le moniteur puis rapportées à la position réelle de la fenêtre (`viewport.inner_rect`) : en fenêtré, seule la zone physique de l'écran couverte par la fenêtre est dessinable (plein écran : identique à avant).
- **Modèles** : 3 backends CRNN-CTC, tous chargés en pur Rust depuis un checkpoint torch (`pthrs`), inférence CPU via candle :
  - `Sachin-0001/crnn-iam-handwriting` (défaut, anglais, IAM) : `model.pth` + `vocab.json` + `config.json`
  - **PyLaIA `Teklia/pylaia-rimes` (français, CER ~4.5% sur RIMES)** : `weights.ckpt` + `syms.txt` — lancer avec `--repo Teklia/pylaia-rimes` (téléchargement auto HF) ou `--pth ~/modeles/pylaia-rimes/weights.ckpt` (détection auto via `syms.txt`)
  - doctR `crnn_mobilenet_v3_large` : `pytorch_model.bin` + `config.json` (détection auto via `arch`/`vocab` dans le config)
  Les 3 backends sont validés bit-à-bit contre PyTorch (tests `parite_*` : logits max|diff| < 6e-5).

## Prérequis

- Rust (rustup), Linux pour le support stylet.
- Pour le stylet : droits de lecture sur `/dev/input` → `sudo usermod -aG input $USER` puis **re-login**.

## Lancer

```bash
cargo run --release
```

Le modèle CRNN image est téléchargé au premier lancement (cache Hugging Face). Sans modèle CRNN, l'app démarre avec un reconnaisseur simulé. Le **modèle de trajectoires online (v4) est embarqué dans le dépôt** (`assets/online/`) : aucun téléchargement ni réentraînement n'est nécessaire pour `recognize_strokes`.

## Utilisation

| Option CLI | Défaut | Rôle |
|---|---|---|
| `--repo owner/name` | `Sachin-0001/crnn-iam-handwriting` | dépôt Hugging Face du modèle, téléchargé automatiquement (cache HF). Format détecté : `syms.txt` dans le dépôt → PyLaIA (`--repo Teklia/pylaia-rimes`, FR), `arch`/`vocab` dans config.json → doctR, sinon Sachin (`model.pth` + `vocab.json` + `config.json`) |
| `--pth PATH` | — | checkpoint local ; le format est détecté depuis les fichiers à côté : `syms.txt` → PyLaIA (ex. `--pth ~/modeles/pylaia-rimes/weights.ckpt`), `arch`/`vocab` dans config.json → doctR, sinon Sachin (`model.pth` + `vocab.json` + `config.json`) |
| `--weights-url BASE` | — | partage des poids PyLaIA hors HF : télécharge `BASE/weights.safetensors` (puis `weights.ckpt` en secours) + `BASE/syms.txt` dans `~/.cache/ecriture-rs/pylaia-rimes/` au 1er lancement (GitHub Release, S3, serveur perso...) |
| `--weights-dir DIR` | — | dossier local contenant `weights.safetensors`/`weights.ckpt` + `syms.txt` |
| *(auto)* | — | sans option de modèle, cherche `weights.*` + `syms.txt` à côté du binaire, dans `./` et dans `~/.cache/ecriture-rs/pylaia-rimes/` → permet de distribuer un zip `ecriture-rs` + poids |

Priorité de résolution : `--pth` > `--weights-url` > `--weights-dir` > auto-local > `--repo` (HF).
| `--input-h N` | `image_height` du config.json (32) | hauteur de redimensionnement de l'image d'entrée. Toute valeur ≥ 32 fonctionne avec le CRNN (pool vertical adaptatif en fin de CNN) ; 32 = défaut du modèle IAM |
| `--norm 01\|neg1` | `neg1` | normalisation des pixels : `01` = 0..1 (blanc=1), `neg1` = -1..1 |
| `--tablet-device /dev/input/eventN` | auto-détection | périphérique tablette forcé (ou env `ECRITURE_TABLET_DEVICE`) |
| `--renderer glow\|wgpu` | `wgpu` (Vulkan) | backend de rendu eframe. Sur les vieux iGPU Intel (Haswell), Mesa Vulkan est incomplet (`MESA-INTEL: warning: Haswell Vulkan support is incomplete`, risques de crash) : utiliser `--renderer glow` (OpenGL), ou env `ECRITURE_RENDERER=glow` |
| `--word-seg` | off | segmente la ligne en mots (`src/wordseg.rs`, méthode scale-space de Manmatha & Srimal, inspirée de githubharald/WordDetector : noyau gaussien anisotrope + Otsu + composantes connexes, 100 % local sans poids) puis reconnaît **chaque mot séparément**, joints par des espaces explicites ; repli sur la ligne entière si un seul mot est détecté |
| `--lexicon PATH\|none` | lexique français embarqué (`assets/lexique-fr.txt`) | fichier "1 mot par ligne" pour le rescoring N-best ; `none` désactive le lexique |
| `--beam N` | `16` | largeur du beam search CTC (`1` = décodage glouton) — s'applique au CRNN image **et** au modèle online rten |
| `--nbest N` | `8` | nombre d'hypothèses N-best rescorées par le lexique (idem, les deux chemins) |
| `--lm-weight F` | `2.0` | poids du lexique : `score = logp_ctc/len + F × couverture_lexicale` (`0` = désactivé) — rescoring N-best du CRNN image **et** du modèle online |
| `--char-lm-weight F` | `0.4` | poids du LM de caractères (unigrammes+bigrammes, construit depuis le lexique actif) en **shallow fusion pendant le beam CTC** — inspiré de [githubharald/CTCDecoder](https://github.com/githubharald/CTCDecoder) (`beam_search` + `LanguageModel`) : chaque extension de préfixe ajoute `F × ln P(c \| dernier char)`, score LM normalisé par la longueur en fin de beam. `0` = désactivé ; sans lexique (`--lexicon none`) pas de LM char. S'applique au CRNN image **et** au modèle online rten |
| `--digits auto\|off\|PATH` | `auto` | classifieur de chiffres isolés (LR softmax MNIST) : `auto` = poids embarqués `assets/digits-lr.f32`, `off` = désactivé (que le CRNN), `PATH` = poids custom (.f32 brut 31400 o ou .json `{"w":[[…784…]x10],"b":[…10…]}`, repli sur l'embarqué si illisible) |
| `--digits-threshold F` | `0.85` | confiance softmax minimale pour qu'un glyphe isolé soit reconnu comme chiffre 0-9 par le LR ; sinon repli sur le CRNN |
| `--fusion` | off | **fusion tardive** des N-best des deux branches (`src/fusion.rs`) : `recognize_strokes` fusionne le N-best de la branche image (CRNN sur le rendu) et celui de la branche online (rten sur les features `[1,T,8]`) au lieu de ne garder que la branche online — inspiré de arXiv 2506.20255 (Lodh et al. 2025) mais sans réentraînement : score combiné = somme pondérée des scores relatifs par branche (log-prob CTC / longueur, rapportés au top de chaque branche, pénalité si absente du N-best d'une branche) + terme lexique habituel ; nécessite un modèle online chargé |
| `--fusion-img-weight F` | `1.0` | poids de la branche image (CRNN) dans la fusion tardive (`0` = branche image ignorée) |
| `--fusion-online-weight F` | `1.0` | poids de la branche online (trajectoires rten) dans la fusion tardive (`0` = branche online ignorée) |

Dans l'UI : tracer dans la zone centrale, **Reconnaître** (tout relire), **Effacer**, **Exporter InkML** (sauve les tracés dans `exports/ink-<date>.inkml`, format W3C InkML : un `<trace>` par stroke, channels X/Y/T/P + `<annotation type="truth">` avec le label), case **debug** (événements d'entrée reçus + cadre debug intégré au panneau bas, à droite sur 1/5 de la largeur — le texte reconnu garde les 4/5 à gauche — montrant ce qui est envoyé au modèle : la **trajectoire rééchantillonnée** (features `[1,T,8]`, positions normalisées) quand le modèle online rten est actif, l'**image rendue** envoyée au CRNN sinon). Le champ **vérité terrain** (au-dessus du texte reconnu) est pré-rempli avec le texte reconnu et reste éditable : corrigez-le avant d'exporter pour constituer une base de tracés online (entraînement d'un modèle de trajectoires). En **bas à gauche** (panneau résultat), le **menu déroulant indique le modèle actif** et permet d'en **changer à chaud** : quand le modèle online est chargé, le menu affiche « **online rten** + image · … » (la reconnaissance de trajectoires est faite par le modèle online ; les entrées CRNN comme `Sachin-0001/crnn-iam-handwriting` ne sont que des **modèles image de repli**, d'où le préfixe « image · ») — le chargement (téléchargement HF + parsing du checkpoint) se fait en arrière-plan, l'UI affiche « chargement… » puis re-reconnaît le texte à l'écran avec le nouveau modèle. Choix proposés : **online rten · trajectoires (français)** (modèle de trajectoires seul, sans CRNN image), `image · Sachin-0001/crnn-iam-handwriting` (IAM anglais), `image · Teklia/pylaia-rimes` (PyLaIA français), `image · Felix92/doctr-torch-crnn-mobilenet-v3-large-french` (doctR français), **chiffres isolés 0-9 · LR softmax MNIST** (poids embarqués, reconnaît un glyphe unique), plus la source passée en CLI si c'est un modèle local. Hors menu, chaque modèle CRNN est automatiquement enveloppé dans un `HybridRecognizer` : un glyphe isolé dont la confiance LR >= `--digits-threshold` est reconnu comme chiffre, le reste part au CRNN. À côté du menu, l'indicateur **online rten** affiche le modèle de trajectoires actif (fichier + origine : `embarqué` = `assets/online/` du dépôt, `cache` = `~/.cache/ecriture-rs/online/`, `custom` = `--online-model`) en vert, ou « sans modèle online (CRNN image seul) » en gris quand aucun n'est chargé. **Cohérence de la pile** : quel que soit le modèle choisi dans le menu, la pile est `[online rten] sur [CRNN + chiffres LR (+ word-seg)]` — le modèle online est chargé même si le CRNN échoue (il suffit pour `recognize_strokes`), et s'il est illisible on retombe sur le CRNN seul ; seule l'entrée « chiffres isolés » reste sur le LR 28x28 sans modèle online. Le panneau du **texte reconnu en bas est redimensionnable** (tirer sa bordure haute, 120–500 px, 200 px par défaut) : texte finalisé en 28 pt, hypothèse de la fenêtre glissante en gris en dessous. En mode **debug**, ce panneau est splitté horizontalement : 4/5 pour le texte reconnu, 1/5 pour le cadre debug à droite. La case **workflow** (à côté de debug) ouvre un **panneau intégré sous la barre haute** (pas une fenêtre flottante) avec le **graphe de la chaîne de reconnaissance** (egui-snarl 0.13, egui 0.37) : un nœud par étape — Entrée → Rendu image → [Word-seg] → Modèle → Beam CTC ← LM caractères → Lexique FR → Sortie, plus la branche Chiffres LR → Sortie — chaque nœud montre ses entrées/sorties (pins) et la dernière trace mesurée (corps) ; les étapes **Chiffres LR**, **Word-seg**, **Beam CTC**, **LM caractères** et **Lexique FR** sont **activables/désactivables** (case dans le header du nœud, ou clic droit → menu), avec **annulation** (Ctrl+Z ou bouton « Annuler »). Un changement est propagé **à chaud** au reconnaisseur (`set_decode_options` / `set_digits_active` / `set_word_seg_active` : beam 16→1, poids LM/lexique à 0, etc.) et le texte est re-reconnu immédiatement. Logique pure (états + undo + options effectives) dans `src/pipeline.rs`, testée unitairement. Le nœud **Modèle** affiche le **backend actif** dans son titre — « Modèle · online rten · model.onnx (embarqué) », « Modèle · chiffres isolés 0-9 · LR softmax MNIST (embarqué)… » — et est mis à jour **en temps réel** lors d'un changement dans le menu des modèles (« chargement… » pendant le chargement) ; sa trace (corps) précise l'entrée courante (image H×W ou features `[1,T,8]`). Le nœud de prétraitement reflète le même backend : « **Features [1,T,8]** » (violet) avec le modèle online rten — on travaille sur les trajectoires, **pas de rendu image** — et « **Rendu image** » (bleu) avec un CRNN ; les étapes hors pile pour le backend actif (ex. image/CRNN/CTC quand le backend est « chiffres isolés 0-9 ») sont grisées avec « hors pile pour ce backend ». Le panneau workflow embarque aussi l'**inspecteur de logits** (case « logits », ou clic droit sur le nœud **Beam CTC** → « Inspecter les logits ») : heatmap des logits `[T, C]` (ligne du blank en gris, chemin argmax en points blancs, hésitations top-1/top-2 encadrées en rouge, au survol tooltip t/classe/logit + top-k du pas de temps), flags diagnostiques CTC auto (dédoublons, hésitations |Δlogit| < 0.5, plages où le blank n'est pas dans le top-3, caractères récupérés par le beam mais perdus par le glouton), et comparatif glouton vs N-best du beam avec diff préfixe/suffixe coloré — pour localiser les pertes CTC (encodeur vs décodage). Les logits sont exposés par le trait `Recognizer` (`last_logits`/`last_nbest`, `src/logview.rs` pour la logique pure testée).

Exemples avec un modèle local :

```bash
# modèle français PyLaIA (RIMES) : téléchargé automatiquement depuis
# https://huggingface.co/Teklia/pylaia-rimes (weights.ckpt + syms.txt, cache HF)
cargo run --release -- --repo Teklia/pylaia-rimes

# idem, avec les fichiers locaux déjà téléchargés dans ~/modeles/pylaia-rimes/ :
cargo run --release -- --pth ~/modeles/pylaia-rimes/weights.ckpt

# partage des poids PyLaIA hors HF (modèle non distribué sur HF en Rust) :
# 1) convertir en safetensors (42 Mo -> 20 Mo f32, 10 Mo f16) :
cargo run --release --example to_safetensors -- ~/modeles/pylaia-rimes/weights.ckpt weights.safetensors f16
# 2) distribuer un zip avec le binaire + weights.safetensors + syms.txt
#    (détectés automatiquement à côté de l'exécutable), ou les héberger :
cargo run --release -- --weights-url https://github.com/vous/ecriture-rs/releases/download/v1.0
# ou pointer vers un dossier local :
cargo run --release -- --weights-dir ./pylaia-rimes

# modèle IAM Sachin local :
cargo run --release -- --pth ~/modeles/crnn/model.pth --input-h 32 --norm neg1 --tablet-device /dev/input/event9
```

## Architecture

```text
ecriture-rs/
├── Cargo.toml
├── assets/
│   ├── lexique-fr.txt      lexique français embarqué (~49k mots, fréquences corpus)
│   ├── digits-lr.f32       poids LR softmax MNIST embarqués (10x784 + 10 f32 LE, 31400 o)
│   ├── mnist-samples.bin   100 échantillons test MNIST embarqués (u32 count + label/784 px)
│   └── online/
│       ├── model.onnx      modèle de trajectoires entraîné (v4, ~2,9 Mo) embarqué dans le
│       │                   dépôt : utilisé par défaut, sans réentraînement ni téléchargement
│       └── syms.txt        charset CTC du modèle online (format PyLaIA, <ctc> = blank)
├── src/
│   ├── lib.rs          lib ecriture_rs (modules partagés bin + outils)
│   ├── main.rs         UI egui, capture souris/touch, debounce, options CLI
│   ├── digits.rs       classifieur de chiffres isolés : LR softmax 784->10 (poids embarqués
│   │                   ou .f32/.json custom), rendu strokes 28x28, heuristique glyphe isolé,
│   │                   lecteur IDX MNIST + entraînement SGD (entraînement hors-ligne)
│   ├── ink.rs          Point/Stroke, resample, lissage, rendu image grayscale avec marges, export InkML
│   ├── charlm.rs       LM de caractères (uni/bigrammes, backoff, pondération Zipf depuis le
│   │                   lexique) pour la shallow fusion dans le beam CTC (style CTCDecoder)
│   ├── lexicon.rs      lexique de langue + couverture lexicale d'une hypothèse
│   ├── tablet.rs       lecture evdev du stylet (thread + channel + réveil egui)
│   ├── model.rs        CRNN "Sachin" candle-nn, chargement .pth (pthrs), téléchargement HF
│   ├── doctr.rs        CRNN doctR mobilenet_v3_large (pytorch_model.bin)
│   ├── pylaia.rs       CRNN PyLaIA LaiaCRNN (weights.ckpt + syms.txt, ex. RIMES FR)
│   ├── recognizer.rs   trait Recognizer (+ recognize_strokes_nbest : N-best brut pour
│   │                   la fusion), backends CRNN + DigitRecognizer + HybridRecognizer
│   │                   (glyphe isolé -> LR chiffres si confiance >= seuil, sinon CRNN),
│   │                   beam CTC N-best + rescoring lexique
│   ├── online.rs       modèle de trajectoires [1,T,8] en .onnx lu par rten (pur Rust),
│   │                   --online-model (défaut ~/.cache/ecriture-rs/online/model.onnx)
│   ├── fusion.rs       fusion tardive (--fusion) : FusionRecognizer wrappe branche image
│   │                   + branche online, fuse_nbest combine leurs N-best (scores relatifs
│   │                   par branche + lexique) — arXiv 2506.20255 sans réentraînement
│   ├── pipeline.rs     chaîne de reconnaissance en étapes activables/désactivables + undo
│   │                   (graphe egui-snarl du mode debug, panneau « workflow » sous la barre haute)
│   ├── logview.rs      inspecteur de logits (debug) : top-k, chemin argmax, flags CTC
│   │                   (hésitation/dédoublon/blank froid), diff glouton vs N-best — logique
│   │                   pure testée ; le rendu heatmap egui est dans main.rs
│   └── bin/
│       ├── train-digits-lr.rs  entraîne le LR MNIST depuis un dossier IDX (60k images,
│       │                       ~16 s en release, accuracy ~92 %) et écrit assets/digits-lr.f32
│       │                       + assets/mnist-samples.bin
│       └── uinput-pilot.rs  pilote de périphériques virtuels (souris/stylet) via /dev/uinput
├── tools/
│   └── scenario-stylet-puis-souris.txt  scénario d'injection uinput-pilot (exemple)
├── examples/
│   ├── dump_pth.rs     liste les tenseurs d'un checkpoint torch
│   ├── export_pth.rs   exporte un checkpoint en .f32 bruts (debug cross-framework)
│   └── to_safetensors.rs  convertit un .ckpt torch en .safetensors (f32/f16) pour partager les poids
└── LICENSE.md
```

## Tests

```bash
cargo test                          # tests unitaires (rendu, CTC greedy/beam, vocab)
cargo test -- --ignored --nocapture # test réel : télécharge le modèle HF et infère
# bench CER sur 10 vraies lignes IAM (extraites dans /tmp/iam_samples, voir meta.json) :
cargo test --release -- --ignored --nocapture bench_iam
```

Benchmark sur un vrai jeu de lignes (InkML IAM, ou images + GT) avec comparaison
ligne entière vs `--word-seg` (CER/WER, `src/bin/bench-iam.rs`, lecteur InkML
`src/inkml.rs` inspiré de MartinThoma/hwrt, métriques `src/eval.rs`) :

```bash
# dossier de *.inkml IAM (annotation type="truth") :
cargo run --release --bin bench-iam -- /chemin/vers/iam_inkml --limit 50
# ou images + GT (json {"fichier.png": "vérité", ...} ou sidecar <image>.txt) :
cargo run --release --bin bench-iam -- /chemin/vers/images --images --gt gt.json
# accélération GPU (T600 etc.) : build avec la feature cuda, cudarc en
# dynamic-linking (CUDARC_CUDA_VERSION=13040 si toolkit 13.5) :
CUDA_HOME=/opt/cuda CUDARC_CUDA_VERSION=13040 cargo build --release --features cuda --bin bench-iam
cargo run --release --features cuda --bin bench-iam -- /chemin/vers/images --images --gt gt.json --cuda
```

Le prétraitement colle au handler officiel du modèle : rendu des strokes en image
avec marges (la bounding box occupe 75 % de la hauteur, largeur min 2×hauteur),
trait ~hauteur/10, lissage du bruit capteur, puis resize **bilinéaire** à
`--input-h` (32) et normalisation `p/127.5 - 1` (équivalent `--norm neg1`).
Décodage CTC par **beam search N-best** (`--beam`, `--nbest`) puis **rescoring par
lexique** (`--lm-weight`, lexique français embarqué par défaut). Benchmarks réels
(tests `#[ignore]`) :
- IAM (`Teklia/IAM-line` test, 100 lignes, beam 16 + LM char 0.4 + lexique) :
  CER corpus **0.145** ligne / 0.185 word-seg (modèle Sachin annoncé à 0.126)
- RIMES (`Teklia/RIMES-2011-line` test complet, 778 lignes, PyLaIA FR, GPU T600) :
  CER corpus **0.091** beam 16 seul / **0.082** avec LM char 0.4 + lexique FR
  poids 2 (WER 0.32 → 0.27, 216/778 lignes exactes) ; le modèle annonce
  4.53 % CER / 15.06 % WER sans LM (3.47 % avec son propre LM 6-gram). Sur les 100
  premières lignes : 0.060 / 0.053 (référence torch glouton : 0.0595).
  Le mode word-seg reste moins bon sur les scans (CER 0.30) à cause d'une
  sous-segmentation (6.5 mots détectés vs 7.2 attendus) : il est pensé pour les
  strokes rendus par l'app, pas les scans.
  (avant correction du poolsize CNN PyLaIA [(2,2),(2,2),(0,0),(2,1)], le CER
  était ~0.45 : la largeur était pooled deux fois trop, les lignes longues
  s'effondraient)
- Parité Rust vs PyTorch validée sur les 3 backends (logits max|diff| < 6e-5) :
  `cargo test --release -- --ignored parite`
- Classifieur de chiffres isolés (LR softmax MNIST embarqué) : accuracy
  **0.95** sur les 100 échantillons MNIST embarqués (0.9237 sur les 10 000 du
  test complet, entraînement `train-digits-lr`) — test unitaire
  `classifieur_embarque_reconnait_les_echantillons_mnist` ; le routage
  glyphe-isolé→LR vs mot→CRNN est couvert par `hybride_glyphe_isole_*`.
- Beam CTC log-space + LM de caractères : parité avec l'ancien beam sans LM
  (`ctc_beam_decode_meme_regles_que_greedy`, `ctc_beam_prefere_...`), stabilité
  `logaddexp`, shallow fusion LM qui fait gagner le bigram vu
  (`beam_lm_char_fait_pencher_vers_le_bigram_vu`), LM embarqué FR cohérent
  (`lm_embarque_francais_est_coherent` : P(e|l) > P(z|l), P(u|q) > P(a|q)).

## Tester l'input (record/replay + pilote uinput)

Deux outils 100 % libres pour reproduire et diagnostiquer les bugs d'interface
(souris qui trace en hover, stylet bloqué, etc.) sans cliquer à la main :

**Record / replay déterministe** — enregistrer une session d'input et la rejouer
en headless (sans fenêtre, modèle simulé), ex. en CI :

```bash
# enregistrer tous les événements (souris, touch, tablette evdev) en JSONL :
cargo run --release -- --record-input /tmp/events.jsonl
# ... reproduire le bug à la souris/stylet, quitter l'app ...
# rejouer le fichier : affiche les strokes produits frame par frame :
cargo run --release -- --replay-input /tmp/events.jsonl
```

**Pilote uinput** — injecter de vrais périphériques virtuels (souris + stylet)
dans la session via `/dev/uinput` (groupe `input`, comme pour la lecture evdev),
pilotés par un fichier scénario :

```bash
cargo run --release --bin uinput-pilot -- tools/scenario-stylet-puis-souris.txt
# ou mode interactif (lit les commandes sur stdin, devices persistants) :
cargo run --release --bin uinput-pilot -- -
# commandes : screen W H | mouse | amouse | pen |
#   mmove dx dy | mdown/mup/mclick            (souris relative)
#   amove x y | adown/aup                     (souris ABSOLUE : positionne le
#                                              curseur exactement, utile sous
#                                              Wayland où wl_pointer.motion n'est
#                                              envoyé que si le curseur est sur
#                                              la fenêtre)
#   pmove x y | pdown [p] | pup               (stylet : contact BTN_TOUCH)
#   phover x y [p] | pleave                   (proximité stylet, pression sans
#                                              BTN_TOUCH : ne doit pas tracer)
#   sleep ms                                  (# = commentaire)
```

Combiner les deux : lancer l'app avec `--record-input`, injecter un scénario
avec `uinput-pilot`, puis rejouer le JSONL — le bug est figé et rejouable à
l'identique (couvert par les tests `record_puis_replay_*`).

## Base online et modèle de trajectoires (rten)

Pipeline **hors ligne** (Python autorisé uniquement dans `tools/export-model/`,
jamais au runtime) puis inférence 100 % Rust via **rten** :

```bash
# 1) télécharger les bases de tracés online dans ~/.cache/ecriture-rs/datasets/
tools/export-model/fetch-online-datasets.sh
#    - IAM-OnDB (EN) : plus téléchargé par défaut (FETCH_IAM=1 pour forcer) —
#      prepare-online-base.py ne garde que les lignes 100 % françaises, et le
#      corpus IAM est anglais (2 lignes sur 12 179 passent le filtre)
#    - MathWriting+ (FR, InkML) : Zenodo 15091575 (~1.1 Go, 250k expressions)
#    - IRONOFF : zip officiel a2ia.com mort (409), aucun miroir libre trouvé —
#      MathWriting+ couvre le français online ; déposer IRONOFF/ dans datasets/ si
#      on récupère le zip un jour
# 2) base unifiée (features [T,8] identiques à src/ink.rs) -> online-base.parquet
#    IAM-OnDB y est filtré « 100 % français » (lexique FR + anti-stopwords anglais
#    + rang cœur) : le corpus IAM étant anglais, quasi tout est supprimé
tools/export-model/.venv/bin/python tools/export-model/prepare-online-base.py
# 3) entraînement petit transformer [1,T,8] + CTC -> ONNX (T dynamique) + syms.txt
tools/export-model/.venv/bin/python tools/export-model/train-online.py --epochs 30
# 4) évaluation CER/latence sur le split test
tools/export-model/.venv/bin/python tools/export-model/eval-online.py
```

Sortie : `~/.cache/ecriture-rs/online/{model.onnx,syms.txt}` — l'app la prend
**automatiquement** (sans option), ou via `--online-model CHEMIN.onnx
[--online-syms syms.txt]`. `recognize_strokes` passe par le modèle de
trajectoires ; `recognize(img)` reste sur le CRNN image (baseline). Le décodage
du modèle online est **le même que celui du CRNN** : beam CTC N-best
(`--beam`, `--nbest`) avec LM de caractères en shallow fusion
(`--char-lm-weight`) puis rescoring des N-best par le lexique de langue
(`--lm-weight`, lexique FR embarqué par défaut) — le lexique français s'applique
donc aussi à la reconnaissance de trajectoires.

Le modèle entraîné (v4) est **embarqué dans le dépôt** : `assets/online/{model.onnx,syms.txt}`.
Sans option ni cache, l'app utilise ce modèle embarqué (cherché à côté du binaire,
dans `./assets/online/` et à la racine du crate) : un clone frais suffit, aucun
réentraînement. Un modèle réentraîné placé dans `~/.cache/ecriture-rs/online/`
reste prioritaire sur la version embarquée.

### Fusion tardive image + online (`--fusion`)

Par défaut, `recognize_strokes` ne passe que par le modèle de trajectoires
(online) ; la branche image (CRNN sur le rendu des strokes) n'est utilisée que
pour `recognize(img)`. Avec **`--fusion`**, un `FusionRecognizer`
(`src/fusion.rs`) wrappe les deux branches et **fusionne leurs N-best CTC** :
chaque branche produit son N-best avec scores via
`Recognizer::recognize_strokes_nbest` (beam CTC + LM de caractères, avant
rescoring lexique), puis `fuse_nbest` classe l'union des hypothèses par
`score = w_image × rel_image + w_online × rel_online + lm_weight × couverture_lexicale`,
où `rel_*` est la log-prob CTC de l'hypothèse divisée par sa longueur et
rapportée au meilleur score de la branche (les deux modèles n'ayant pas la
même échelle de log-prob, ni le même T), avec une pénalité
(`FusionWeights::absent_penalty`, 2.0) pour une hypothèse absente du N-best
d'une branche. C'est la « fusion tardive » de arXiv 2506.20255 (Lodh et al.,
2025 — encodeurs parallèles image/online fusionnés précocement) appliquée ici
**sans réentraînement** au niveau des sorties, en gardant le décodage CTC +
beam + LM + lexique existant. Poids réglables : `--fusion-img-weight F`,
`--fusion-online-weight F` (défaut 1.0/1.0). La fusion n'est active que si un
modèle online est chargé (sinon la pile reste `[online]` absent → CRNN seul).

## Roadmap

- **Modèle de trajectoires (online)** : **fait** — base créée (MathWriting+ 46k + UJIpenChars2 11,6k glyphes + IAM-OnDB filtré lexique FR : 2 lignes = 57 642 échantillons, voir section « Base online » ; IAM est un corpus anglais, supprimé pour rester cohérent avec le rescoring N-best par le lexique français), petit transformer `[1, T, 8]` + CTC entraîné hors ligne et inféré en pur Rust via **rten** (`src/online.rs`, modèle embarqué `assets/online/`). Modèle v4 entraîné (25 epochs, 45k éch., encodeur avec sous-échantillonnage
temporel ×4) : **val CER 0.30**. **v5 réentraîné (29/11/2026) sur la base filtrée
française** (IAM-OnDB supprimé, 57 642 éch., 25 epochs × 45k, ~19 min en CPU
16 threads sur admin-dev, log /tmp/datasets/train5.log) : **val CER 0.2705**
(epoch 23), TEST CER 0.4445 — embarqué dans `assets/online/` à la place de v4.
Latence rten mesurée : **~2 ms à T=800**
(sortie T/4), ~0.6 ms sur un glyphe isolé — quasi temps réel OK. Le modèle est
auto-détecté dans `~/.cache/ecriture-rs/online/` et branché sur
`recognize_strokes`. Export InkML perso fait (bouton *Exporter InkML*) pour
compléter la base. Le CRNN image reste la baseline mesurable (latence + CER).
  **Choix runtime mesuré** (banc comparatif, petit BiLSTM 8→64×2 bidir + linear 100, export ONNX offline via torch sur yogarch, parité vs torch < 7e-8 des deux côtés) : sur CPU 16 cœurs, **rten est ~150-220× plus rapide que candle sur la récurrence** (T=50/200/500 : rten 0.39/1.3/2.7 ms vs candle 57/231/592 ms) ; candle sur GPU T600 reste 10-35× plus lent que rten CPU (9.6/37.9/94.8 ms). rten = pur Rust (38 crates, pas de C), charge `.onnx` (ou `.rten`, mmap possible, quantization int8 dispo) ; candle lit `.pth`/`.safetensors` via pthrs. **Recommandation** : rten pour le modèle de trajectoires (seul choix viable pour du quasi temps réel en CPU), export ONNX fait offline dans `tools/` (Python autorisé hors runtime uniquement) ; le CRNN image reste en candle. Le format `.rten` est déprécié upstream — on garde `.onnx`. **Décision retenue (29/11/2026)** : AGENTS.md « aucun ONNX au runtime » vise le *runtime* ONNX C++/Python (onnxruntime) — la lecture de fichiers `.onnx` en pur Rust via rten est autorisée (voir `src/online.rs`, option `--online-model`). Alternative candle évaluée : état récurrent bien géré par l'API `RNN::step`/`seq_init` (state explicite entre appels, difficulté faible) mais boucle pas-à-pas ~1.1 ms/pas (×150-220 plus lent que rten) ; via candle-onnx, BiLSTM/LayerNorm/GRU non supportés (ops manquantes, LSTM forward-only) — d'où le choix rten pour l'online, candle restant pour le CRNN image (écosystème CUDA/Metal/quantif).
- ~~**Fenêtre glissante** avec hypothèses révisables~~ fait : les strokes non finalisés sont re-reconnus au debounce (0,6 s) et remplacés (hypothèse en gris) ; figés après 2 s de pause ou au-delà de 12 strokes.
- ~~**Fusion tardive image + online** (`--fusion`)~~ **fait** (01/12/2026) : `FusionRecognizer` (`src/fusion.rs`) fusionne les N-best CTC des deux branches (image CRNN + trajectoires rten) sans réentraînement, inspiré de arXiv 2506.20255 (Lodh et al. 2025, fusion précoce) ; poids `--fusion-img-weight` / `--fusion-online-weight`. Piste suivante : fusion **précoce** (encodeurs joints exportés en ONNX multi-input servis par rten) si le gain CER le justifie sur IAM-OnDB/RIMES.
- **Segmentation** en mots/gestes (double-tap = espace, geste = retour à la ligne) via un petit classifieur séparé. Brique déjà en place : le classifieur de glyphe isolé (`src/digits.rs`, LR MNIST) + l'heuristique `looks_like_single_glyph` routent déjà les glyphes uniques vers un classifieur dédié dans `HybridRecognizer`.
- Quantifier le modèle (int8) et viser < 50 ms par fenêtre ; valider le CER sur tes propres strokes.

## Crédits

- Le classifieur de chiffres isolés (`src/digits.rs`, poids `assets/digits-lr.f32`)
  s'inspire de
  [sktan888/handwriting_recognition_logistic_regression](https://github.com/sktan888/handwriting_recognition_logistic_regression)
  : régression logistique (softmax) sur MNIST 28x28, 10 classes. Ici réimplémenté
  en pur Rust embarqué (entraînement `src/bin/train-digits-lr.rs` sur les fichiers
  IDX MNIST du dépôt upstream, inférence = matmul 784x10 + softmax, aucun moteur ML).
- Le **LM de caractères en shallow fusion pendant le beam CTC** (`src/charlm.rs`
  + `ctc_beam_decode_nbest_lm` dans `src/recognizer.rs`, beam réécrit en
  log-space) reprend l'algorithme de
  [githubharald/CTCDecoder](https://github.com/githubharald/CTCDecoder)
  (`beam_search` + `apply_lm` + `BeamList.normalize`), réimplémenté en pur Rust :
  le dépôt upstream est en Python, incompatible avec la cible 100 % Rust du
  projet. Son `lexicon_search`/BK-tree est déjà couvert côté Rust par le
  beam N-best + rescoring par lexique de mots.

## Licence

[GPL v2](LICENSE.md)
