# Tests E2E automatisés sur session Wayland (wayland-mcp) — yogarch

Tests de bout en bout de l'application **ecriture-rs** sur une vraie session
Wayland (niri sur `yogarch`), pilotés par **wayland-mcp 0.5.x** (MCP stdio,
binaire `~/.local/bin/wayland-mcp`) :

- capture d'écran native via `zwlr_screencopy`/`ext-image-copy-capture`
  (niri les advertise ; `screenshot` renvoie l'image en base64 + un `shot_id`) ;
- entrée pointer/clavier native via `zwp_virtual_pointer`/`virtual_keyboard`
  (`click`/`move`/`drag` en coordonnées logiques, `key` pour les raccourcis) ;
- `diff` compare deux captures, `desktop_info` expose les capacités ;
- le harnais (`src/bin/e2e-wayland.rs`) met l'app en plein écran
  (`niri msg action fullscreen-window`), détecte les boutons de la barre haute
  sur la capture, trace un stroke, clique « Reconnaître » puis « Exporter
  InkML », assert la vérité terrain exportée, ouvre debug + la fenêtre
  **workflow** (graphe egui-snarl) et assert son apparition par diff, et
  vérifie l'enregistrement `--record-input`.

Aucun paquet système requis : wayland-mcp 0.5.2 sur niri utilise directement
les protocoles virtuels du compositeur (pas de portal, pas de /dev/uinput).

## Prérequis sur yogarch

- session niri active (`WAYLAND_DISPLAY=wayland-1`, socket IPC
  `niri.wayland-1.*.sock` dans `$XDG_RUNTIME_DIR`) ;
- wayland-mcp installé : `~/.local/bin/wayland-mcp`.

## Lancer

```bash
sh tools/e2e-wayland/run-on-yogarch.sh            # host par défaut: yogarch
```

Le script pousse le dépôt vers `yogarch:~/Projets/ecriture-rs` (tar over ssh),
build en release, lance l'app (`--record-input /tmp/e2e-wayland/events.jsonl`),
exécute le harnais, puis rapatrie les artefacts (captures PNG, `summary.txt`,
`desktop_info.json`, `truth.txt`, `widgets.json`, `events.jsonl`,
`mcp-log.jsonl`) dans `./e2e-artifacts/`. Code de sortie 0 si tous les checks
passent.

## Fichiers

- `run-on-yogarch.sh` — orchestration (sync, build, lancement, artefacts).
- `../../src/bin/e2e-wayland.rs` — harnais MCP + scénario + assertions.

## Sans wayland-mcp / hors yogarch

Les tests d'input déterministes sans session graphique restent ceux du dépôt :
`--record-input` / `--replay-input` et `uinput-pilot`
(`cargo run --release --bin uinput-pilot -- tools/scenario-stylet-puis-souris.txt`,
voir readme « Tester l'input » et `cargo test`).
