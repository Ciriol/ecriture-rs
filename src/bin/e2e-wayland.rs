//! Harnais de tests E2E automatisés d'ecriture-rs sur une vraie session Wayland
//! (niri sur yogarch), piloté par **wayland-mcp** (MCP stdio, v0.5.x :
//! `screenshot` renvoie l'image en base64 + un `shot_id`, `click`/`move`/`drag`
//! en coordonnées logiques, `diff` compare deux shots, `desktop_info` donne les
//! capacités). À exécuter SUR la machine de test — voir
//! `tools/e2e-wayland/run-on-yogarch.sh` et `tools/e2e-wayland/README.md`.
//!
//! Scénario : handshake MCP → desktop_info (capture_screencopy + virtual_pointer)
//! → plein écran de la fenêtre ecriture-rs via `niri msg` → capture → détection
//! des boutons de la barre haute sur l'image → tracé d'un stroke (`drag`) →
//! clic « Reconnaître » → diff de captures (panneau résultat changé) → clic
//! « Exporter InkML » → assertion sur le `<annotation type="truth">` → case
//! « debug » puis « workflow » → diff (la fenêtre du graphe workflow s'ouvre) →
//! vérifie l'enregistrement `--record-input`.
//!
//! Binaire wayland-mcp : $WAYLAND_MCP_BIN ou ~/.local/bin/wayland-mcp.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Client MCP stdio (JSON-RPC 2.0, lignes)
// ---------------------------------------------------------------------------

struct Mcp {
    child: Child,
    stdin: ChildStdin,
    lines: BufReader<std::process::ChildStdout>,
    next_id: u64,
    log: Option<std::fs::File>,
}

impl Mcp {
    fn spawn() -> std::io::Result<Self> {
        let bin = std::env::var("WAYLAND_MCP_BIN")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{}/.local/bin/wayland-mcp", std::env::var("HOME").unwrap_or_default()));
        let mut child = Command::new(&bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        Ok(Self {
            child,
            stdin,
            lines: BufReader::new(stdout),
            next_id: 0,
            log: std::fs::File::create("/tmp/e2e-wayland/mcp-log.jsonl").ok(),
        })
    }

    fn send(&mut self, v: &Value) {
        let line = serde_json::to_string(v).unwrap();
        let _ = writeln!(self.stdin, "{line}");
        let _ = self.stdin.flush();
        if let Some(l) = &mut self.log {
            let _ = writeln!(l, ">> {line}");
        }
    }

    fn response(&mut self, id: u64) -> Value {
        for _ in 0..500 {
            let mut line = String::new();
            match self.lines.read_line(&mut line) {
                Ok(0) => panic!("wayland-mcp a fermé stdout avant la réponse {id}"),
                Ok(_) => {}
                Err(e) => panic!("lecture stdout wayland-mcp: {e}"),
            }
            let line = line.trim().to_string();
            if line.is_empty() {
                continue;
            }
            if let Some(l) = &mut self.log {
                let _ = writeln!(l, "<< {}", &line[..line.len().min(4000)]);
            }
            let v: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
            if v.get("id").and_then(|i| i.as_u64()) == Some(id) {
                return v;
            }
        }
        panic!("pas de réponse pour id={id}");
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        self.response(id)
    }

    fn initialize(&mut self) {
        let r = self.request(
            "initialize",
            json!({"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "e2e-wayland", "version": "0.1"}}),
        );
        assert!(r.get("result").is_some(), "initialize: {r}");
        self.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    }

    fn tools(&mut self) -> Vec<String> {
        let r = self.request("tools/list", json!({}));
        r["result"]["tools"]
            .as_array()
            .map(|a| a.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect())
            .unwrap_or_default()
    }

    /// Appelle un outil ; renvoie le `result` complet (content + éventuel texte JSON).
    fn call_raw(&mut self, name: &str, args: Value) -> Value {
        let r = self.request("tools/call", json!({"name": name, "arguments": args}));
        r.get("result").cloned().unwrap_or(r)
    }

    /// Appelle un outil et renvoie le JSON du premier bloc `text` de content.
    fn call(&mut self, name: &str, args: Value) -> Value {
        let r = self.call_raw(name, args);
        if r.get("isError").and_then(|e| e.as_bool()).unwrap_or(false) {
            panic!("outil {name} en erreur: {r}");
        }
        r["content"]
            .as_array()
            .and_then(|c| {
                c.iter()
                    .find(|b| b["type"] == "text")
                    .and_then(|b| b["text"].as_str())
                    .and_then(|t| serde_json::from_str(t).ok())
            })
            .unwrap_or(r)
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

// ---------------------------------------------------------------------------
// Helpers niri + images
// ---------------------------------------------------------------------------

fn niri_msg(args: &[&str]) -> String {
    Command::new("niri")
        .args(["msg"])
        .args(args)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default()
}

fn find_app_window() -> Option<u64> {
    let out = niri_msg(&["windows"]);
    let mut id = None;
    let mut fallback = None;
    for line in out.lines() {
        if let Some(rest) = line.trim().strip_prefix("Window ID ") {
            id = rest
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse::<u64>()
                .ok();
        } else if line.contains("Title:") {
            let title = line.split("Title:").nth(1).unwrap_or("").trim().to_lowercase();
            // Titre exact de l'app egui : prioritaire (les terminaux ouverts
            // dans ~/Projets/ecriture-rs ont un titre de chemin contenant
            // aussi « ecriture » → les exclure du fallback via « / »).
            if title == "ecriture-rs" {
                return id;
            }
            if title.contains("ecriture") && !title.contains('/') && fallback.is_none() {
                fallback = id;
            }
        }
    }
    fallback
}

/// Capture via wayland-mcp ; renvoie (shot_id, image RGB, w, h) et sauve le PNG.
fn screenshot(mcp: &mut Mcp, artifacts: &Path, name: &str) -> (String, image::RgbImage, u32, u32) {
    let r = mcp.call_raw("screenshot", json!({}));
    let content = r["content"].as_array().cloned().unwrap_or_default();
    let img_b64 = content
        .iter()
        .find(|c| c["type"] == "image")
        .and_then(|c| c["data"].as_str())
        .expect("screenshot: pas de bloc image");
    let meta: Value = content
        .iter()
        .find(|c| c["type"] == "text")
        .and_then(|c| c["text"].as_str())
        .and_then(|t| serde_json::from_str(t).ok())
        .expect("screenshot: pas de bloc texte meta");
    let shot_id = meta["shot_id"].as_str().unwrap_or("").to_string();
    let png = base64_decode(img_b64);
    let path = artifacts.join(name);
    std::fs::write(&path, &png).unwrap();
    let img = image::load_from_memory(&png).expect("décodage PNG screenshot").to_rgb8();
    let (w, h) = (img.width(), img.height());
    (shot_id, img, w, h)
}

fn base64_decode(s: &str) -> Vec<u8> {
    // base64 standard, sans crate externe
    fn val(c: u8) -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut acc = 0u32;
    let mut nbits = 0;
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        acc = (acc << 6) | val(c);
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((acc >> nbits) as u8);
        }
    }
    out
}

/// Bounding box (x, y, w, h) des pixels qui diffèrent (>40) entre deux images.
fn diff_bbox(a: &image::RgbImage, b: &image::RgbImage) -> Option<(u32, u32, u32, u32)> {
    let w = a.width().min(b.width());
    let h = a.height().min(b.height());
    let (mut minx, mut miny, mut maxx, mut maxy) = (u32::MAX, u32::MAX, 0u32, 0u32);
    let mut any = false;
    for yy in 0..h {
        for xx in 0..w {
            let p = a.get_pixel(xx, yy);
            let q = b.get_pixel(xx, yy);
            let d = (p[0] as i32 - q[0] as i32).abs()
                + (p[1] as i32 - q[1] as i32).abs()
                + (p[2] as i32 - q[2] as i32).abs();
            if d > 40 {
                any = true;
                minx = minx.min(xx);
                maxx = maxx.max(xx);
                miny = miny.min(yy);
                maxy = maxy.max(yy);
            }
        }
    }
    if any {
        Some((minx, miny, maxx - minx + 1, maxy - miny + 1))
    } else {
        None
    }
}

/// Diff de pixels entre deux images sur une région (x, y, w, h).
fn diff_count(a: &image::RgbImage, b: &image::RgbImage, x: u32, y: u32, w: u32, h: u32) -> u64 {
    let mut n = 0u64;
    for yy in y..(y + h).min(a.height()).min(b.height()) {
        for xx in x..(x + w).min(a.width()).min(b.width()) {
            let p = a.get_pixel(xx, yy);
            let q = b.get_pixel(xx, yy);
            let d = (p[0] as i32 - q[0] as i32).abs()
                + (p[1] as i32 - q[1] as i32).abs()
                + (p[2] as i32 - q[2] as i32).abs();
            if d > 40 {
                n += 1;
            }
        }
    }
    n
}

/// Widgets (boutons / cases) de la barre haute, en PIXELS de l'image capturée :
/// colonnes dont une partie significative des pixels diffèrent du fond.
/// Renvoie (x0, x1, y0, y1) triés par x. `min_fill` = fraction min de la
/// colonne (0.6 pour un bouton plein, 0.25 pour une petite case à cocher).
fn top_bar_widgets(img: &image::RgbImage, strip_h: u32, min_fill: u32) -> Vec<(u32, u32, u32, u32)> {
    top_bar_widgets_gap(img, strip_h, min_fill, 2)
}

fn top_bar_widgets_gap(img: &image::RgbImage, strip_h: u32, min_fill: u32, gap: u32) -> Vec<(u32, u32, u32, u32)> {
    let strip_h = strip_h.min(img.height());
    let mut hist = std::collections::HashMap::new();
    for y in 2..strip_h.saturating_sub(2) {
        for x in 0..img.width() {
            *hist.entry(img.get_pixel(x, y).0).or_insert(0u32) += 1;
        }
    }
    let bg = hist.into_iter().max_by_key(|(_, n)| *n).map(|(c, _)| c).unwrap_or([0, 0, 0]);
    let differs = |p: image::Rgb<u8>| {
        (p[0] as i32 - bg[0] as i32).abs()
            + (p[1] as i32 - bg[1] as i32).abs()
            + (p[2] as i32 - bg[2] as i32).abs()
            > 30
    };
    let mut cols = Vec::new();
    for x in 0..img.width() {
        let mut n = 0u32;
        let mut y0 = strip_h;
        let mut y1 = 0u32;
        for y in 2..strip_h.saturating_sub(2) {
            if differs(*img.get_pixel(x, y)) {
                n += 1;
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
        let h = strip_h.saturating_sub(4);
        if h > 0 && n * 100 >= h * min_fill as u32 {
            cols.push((x, y0, y1));
        }
    }
    let mut rects = Vec::new();
    let mut i = 0;
    while i < cols.len() {
        let mut j = i;
        while j + 1 < cols.len() && cols[j + 1].0 <= cols[j].0 + gap {
            j += 1;
        }
        let y0 = cols[i..=j].iter().map(|c| c.1).min().unwrap_or(0);
        let y1 = cols[i..=j].iter().map(|c| c.2).max().unwrap_or(0);
        rects.push((cols[i].0, cols[j].0, y0, y1));
        i = j + 1;
    }
    rects
}

fn center(r: (u32, u32, u32, u32)) -> (f64, f64) {
    (((r.0 + r.1) as f64) / 2.0, ((r.2 + r.3) as f64) / 2.0)
}

/// Hauteur du panneau haut : première ligne (à partir du haut) presque
/// uniforme (le canvas blanc commence là), fallback 56.
fn panel_height(img: &image::RgbImage) -> u32 {
    for y in 4..img.height().min(120) {
        let first = img.get_pixel(0, y).0;
        let uniform = (0..img.width())
            .filter(|&x| img.get_pixel(x, y).0 == first)
            .count() as f64
            / img.width() as f64;
        if uniform > 0.9 {
            return y;
        }
    }
    56
}

/// Clic en coordonnées PIXELS de la capture `shot_id` (l'écran est scalé :
/// les coordonnées logiques MCP ≠ pixels de l'image, d'où space='screenshot').
fn click_px(mcp: &mut Mcp, shot_id: &str, x: f64, y: f64) -> Value {
    mcp.call("click", json!({"x": x, "y": y, "button": "left", "space": "screenshot", "shot_id": shot_id}))
}

fn drag_px(mcp: &mut Mcp, shot_id: &str, x1: f64, y1: f64, x2: f64, y2: f64) -> Value {
    mcp.call(
        "drag",
        json!({"from": {"x": x1, "y": y1, "space": "screenshot", "shot_id": shot_id},
               "to": {"x": x2, "y": y2, "space": "screenshot", "shot_id": shot_id},
               "waypoints": [{"x": (x1 + x2) / 2.0, "y": (y1 + y2) / 2.0, "space": "screenshot", "shot_id": shot_id}],
               "button": "left", "duration_ms": 300}),
    )
}

// ---------------------------------------------------------------------------
// Scénario
// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let artifacts = args
        .windows(2)
        .find(|w| w[0] == "--artifacts")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| PathBuf::from("/tmp/e2e-wayland"));
    std::fs::create_dir_all(&artifacts).unwrap();
    let app_cwd = std::env::var("E2E_APP_CWD")
        .unwrap_or_else(|_| format!("{}/Projets/ecriture-rs", std::env::var("HOME").unwrap_or_default()));

    let mut results: Vec<(String, bool, String)> = Vec::new();
    macro_rules! check {
        ($name:expr, $ok:expr, $detail:expr) => {{
            let ok = $ok;
            let detail = $detail;
            println!("[{}] {} — {}", if ok { "PASS" } else { "FAIL" }, $name, detail);
            results.push(($name.to_string(), ok, detail));
        }};
    }

    let mut mcp = Mcp::spawn().expect("spawn wayland-mcp (WAYLAND_MCP_BIN ou ~/.local/bin/wayland-mcp)");
    mcp.initialize();
    let tools = mcp.tools();
    let wanted = ["screenshot", "click", "move", "drag", "diff", "desktop_info", "wait", "key"];
    let missing: Vec<&str> = wanted.into_iter().filter(|t| !tools.iter().any(|x| x == t)).collect();
    check!("mcp.tools", missing.is_empty(), format!("{} tools, manquants={:?}", tools.len(), missing));

    // 1) Capacités : capture screencopy + pointer virtuel natifs sur niri.
    let info = mcp.call("desktop_info", json!({}));
    std::fs::write(artifacts.join("desktop_info.json"), serde_json::to_string_pretty(&info).unwrap()).unwrap();
    let caps = &info["capabilities"];
    check!(
        "desktop_info.capabilities",
        caps["capture_screencopy"] == true && caps["virtual_pointer"] == true,
        format!("capture_screencopy={} virtual_pointer={} virtual_keyboard={}", caps["capture_screencopy"], caps["virtual_pointer"], caps["virtual_keyboard"])
    );

    // 2) App en plein écran via niri.
    let win = find_app_window().expect("fenêtre ecriture-rs introuvable (niri msg windows) — l'app est lancée ?");
    niri_msg(&["action", "focus-window", "--id", &win.to_string()]);
    std::thread::sleep(std::time::Duration::from_millis(400));
    niri_msg(&["action", "fullscreen-window"]);
    std::thread::sleep(std::time::Duration::from_millis(900));
    let (shot_a, img_a, w, h) = screenshot(&mut mcp, &artifacts, "shot1-app.png");
    check!("niri.plein-ecran", w > 800 && h > 600, format!("fenêtre id={win}, capture {w}x{h}"));

    // 3) Boutons de la barre haute (pixels de l'image 1920x1080 ; l'écran a un
    //    scale 1.25 → on cliquera en space='screenshot' avec ces coordonnées).
    let strip = panel_height(&img_a).max(44).min(h);
    let widgets = top_bar_widgets(&img_a, strip, 55);
    std::fs::write(artifacts.join("widgets.json"), serde_json::to_string_pretty(&widgets).unwrap()).unwrap();
    // boutons = rectangles larges et hauts ; cases à cocher = petits carrés
    let buttons: Vec<_> = widgets
        .iter()
        .filter(|r| r.3 - r.2 >= strip / 2 && r.1 - r.0 >= 30)
        .cloned()
        .collect();
    check!("ui.boutons", buttons.len() >= 3, format!("panel_h={strip}, {} boutons détectés: {:?}", buttons.len(), buttons));
    if buttons.len() < 3 {
        finish(&results, &artifacts);
        return;
    }
    let btn_reconnaitre = buttons[0];
    let btn_export = buttons[2];

    // 4) Tracé d'un stroke vertical (« 1 ») au centre du canvas.
    let canvas_cy = (strip + (h - 200)) / 2;
    let (cx, cy) = (w as f64 / 2.0, canvas_cy as f64);
    let r = drag_px(&mut mcp, &shot_a, cx, cy - 60.0, cx, cy + 60.0);
    check!("input.drag-stroke", r.get("dispatched").and_then(|v| v.as_bool()).unwrap_or(false), format!("drag -> {}", serde_json::to_string(&r).unwrap_or_default().chars().take(120).collect::<String>()));
    mcp.call("wait", json!({"ms": 1200})); // debounce 0,6 s de l'app

    // 5) Clic « Reconnaître » → le panneau résultat change (diff de captures MCP).
    let (bx, by) = center(btn_reconnaitre);
    let r = click_px(&mut mcp, &shot_a, bx, by);
    check!("input.click-reconnaitre", r.get("dispatched").and_then(|v| v.as_bool()).unwrap_or(false), format!("click Reconnaître ({bx:.0},{by:.0}) -> dispatched={:?}", r.get("dispatched")));
    mcp.call("wait", json!({"ms": 1500}));
    let (shot_b, img_b, _, _) = screenshot(&mut mcp, &artifacts, "shot2-apres-reconnaitre.png");
    let changed = diff_count(&img_a, &img_b, 0, h - 220, w, 220);
    let d = mcp.call("diff", json!({"shot_id": shot_b, "other_shot_id": shot_a}));
    check!(
        "ui.resultat-change",
        changed > 300,
        format!("{} px changés dans le panneau bas; diff MCP ratio={}", changed, d.get("changed_ratio").or(d.get("ratio")).cloned().unwrap_or(Value::Null))
    );

    // 6) Clic « Exporter InkML » → annotation truth non vide.
    let (ex, ey) = center(btn_export);
    let r = click_px(&mut mcp, &shot_b, ex, ey);
    check!("input.click-exporter", r.get("dispatched").and_then(|v| v.as_bool()).unwrap_or(false), format!("click Exporter ({ex:.0},{ey:.0}) -> dispatched={:?}", r.get("dispatched")));
    mcp.call("wait", json!({"ms": 1000}));
    let exports = Path::new(&app_cwd).join("exports");
    let newest = std::fs::read_dir(&exports)
        .ok()
        .and_then(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".inkml"))
                .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
                .map(|e| e.path())
        });
    match newest {
        Some(p) => {
            let content = std::fs::read_to_string(&p).unwrap_or_default();
            // <annotation type="truth" label="TEXTE"/>
            let truth = content
                .split("<annotation type=\"truth\"")
                .nth(1)
                .and_then(|s| s.split("label=\"").nth(1))
                .and_then(|s| s.split('"').next())
                .unwrap_or("")
                .to_string();
            std::fs::write(artifacts.join("truth.txt"), &truth).unwrap();
            check!(
                "export.inkml-truth",
                !truth.is_empty(),
                format!("{} → truth=\"{truth}\"", p.file_name().unwrap_or_default().to_string_lossy())
            );
        }
        None => check!("export.inkml-truth", false, "aucun exports/*.inkml trouvé".to_string()),
    }

    // 7) Case « debug » puis « workflow » → la fenêtre du graphe s'ouvre (diff).
    //    Les cases à cocher sont de petits carrés : détection avec un seuil bas.
    // Cases à cocher placées AVANT les boutons (juste après le titre) : ce sont
    // les premiers petits carrés de la barre haute (x > 100 pour sauter le titre).
    let find_checkboxes = |img: &image::RgbImage| -> Vec<(u32, u32, u32, u32)> {
        let mut v: Vec<_> = top_bar_widgets(img, strip, 30)
            .into_iter()
            .filter(|r| r.0 >= 100 && r.1 - r.0 <= 26 && r.3 - r.2 >= 10 && r.3 - r.2 <= 20)
            .collect();
        v.sort_by_key(|r| r.0);
        v
    };
    let cb1 = find_checkboxes(&img_b);
    // Case « debug » : premier petit carré après le titre. Coordonnées fixes
    // (barre haute stable : x≈205..227, y≈3..31 en 1920x1080), fallback sur la
    // détection pixellique.
    let dbg = cb1.first().copied().unwrap_or((205, 227, 3, 31));
    {
        let (dx, dy) = center(dbg);
        let _ = click_px(&mut mcp, &shot_b, dx, dy);
        mcp.call("wait", json!({"ms": 700}));
        let (shot_c, img_c, _, _) = screenshot(&mut mcp, &artifacts, "shot3-debug.png");

        // 7a) Re-reconnaissance en mode debug (clic « Reconnaître ») : les
        //      inspecteurs de pins se remplissent (logits du modèle actif,
        //      trace du prétraitement, N-best — voir `draw_pin_inspector`).
        //      ATTENTION : une fois « debug » coché, la case « workflow »
        //      apparaît dans la barre haute et décale les boutons → on
        //      recalcule les widgets sur la capture courante.
        let buttons_c: Vec<_> = top_bar_widgets(&img_c, strip, 55)
            .into_iter()
            .filter(|r| r.3 - r.2 >= strip / 2 && r.1 - r.0 >= 30)
            .collect();
        let btn_reco_c = buttons_c.first().copied().unwrap_or(btn_reconnaitre);
        let (rbx, rby) = center(btn_reco_c);
        let _ = click_px(&mut mcp, &shot_c, rbx, rby);
        mcp.call("wait", json!({"ms": 1800}));
        let (shot_c2, img_c2, _, _) = screenshot(&mut mcp, &artifacts, "shot3b-debug-reco.png");

        // 7b) Inspecteur de pins : la case « logits » de la barre du panneau
        //      workflow (premier petit carré de la bande y=strip..strip+40)
        //      ouvre l'inspecteur sous le graphe → diff significatif.
        let band = image::imageops::crop_imm(&img_c2, 0, strip, w, 40).to_image();
        // Case « logits » : petit bloc carré (~20 px) après les deux boutons
        // « Annuler » / « Tout réactiver » (x > 240 en 1920x1080) — ne pas
        // confondre avec les bords arrondis des boutons (texte pleine hauteur).
        let cbs: Vec<_> = top_bar_widgets(&band, 40, 25)
            .into_iter()
            .filter(|r| {
                let (ww, hh) = (r.1 - r.0, r.3 - r.2);
                (12..=44).contains(&ww) && (10..=24).contains(&hh) && r.0 > 240
            })
            .collect();
        let cb_logits = cbs
            .first()
            .map(|r| (r.0, r.1, r.2 + strip, r.3 + strip))
            .unwrap_or((272, 308, strip + 8, strip + 28));
        {
            let (lx, ly) = center(cb_logits);
            let _ = click_px(&mut mcp, &shot_c2, lx, ly);
            mcp.call("wait", json!({"ms": 900}));
            let (shot_i, img_i, _, _) = screenshot(&mut mcp, &artifacts, "shot7-inspecteur-pins.png");
            let changed_insp = diff_count(&img_c2, &img_i, 0, strip + 40, w, 400);
            check!(
                "workflow.inspecteur-pins",
                changed_insp > 400,
                format!("case « logits » {cb_logits:?} → {changed_insp} px changés dans le panneau workflow (y {}..{})", strip + 40, strip + 440)
            );
        }

        // 7c) Backend actif reflété dans le graphe workflow (la fenêtre est
        //     ouverte depuis le coche « debug ») : on change de modèle dans le
        //     menu déroulant (bas à gauche, combo « online rten + image · … »)
        //     vers la dernière entrée (« chiffres isolés 0-9 »), et le nœud
        //     « Modèle » du graphe doit changer de titre + trace.
        // Panneau workflow intégré sous la barre haute : pleine largeur, de y=strip
        // (haut de la barre) sur ~380 px de haut.
        let wf_rect = (0u32, strip, w, 400u32);
        let _ = click_px(&mut mcp, &shot_c, 240.0, 955.0); // ComboBox menu des modèles (bande y≈940..970)
        mcp.call("wait", json!({ "ms": 700 }));
        let (shot_m, img_m, _, _) = screenshot(&mut mcp, &artifacts, "shot5-menu-ouvert.png");
        let menu_opened = diff_count(&img_c, &img_m, 0, 600, w, 480) > 2000;
        // Le popup egui s'ouvre vers le haut depuis le combo (y≈955) : 5 entrées
        // espacées de ~28 px depuis y≈810, la dernière (« chiffres isolés 0-9 ·
        // LR MNIST », sans modèle online) est à y≈924. Clic direct plus fiable
        // que la navigation clavier (wrap egui imprévisible).
        let _ = click_px(&mut mcp, &shot_m, 300.0, 924.0);
        mcp.call("wait", json!({ "ms": 3000 })); // chargement (LR embarqué) + re-reco + trace du graphe
        let (_shot_b2, img_b2, _, _) = screenshot(&mut mcp, &artifacts, "shot6-backend-change.png");
        let (rx, ry, rw, rh) = wf_rect;
        let changed_wf = diff_count(&img_c, &img_b2, rx, ry, rw, rh);
        check!(
            "workflow.backend-change",
            menu_opened && changed_wf > 400,
            format!("menu ouvert={menu_opened}; {changed_wf} px changés dans la fenêtre workflow {wf_rect:?} après changement de backend")
        );
        // Le combo lui-même doit afficher le nouveau modèle (« chiffres isolés »).
        let changed_menu = diff_count(&img_c, &img_b2, 0, 930, 700, 60);
        check!(
            "menu.backend-change",
            changed_menu > 200,
            format!("{changed_menu} px changés sur la ligne du menu des modèles (y 930..990)")
        );

        let cb2 = find_checkboxes(&img_c);
        // Case « workflow » : 2ème petit carré (x≈245..267), fallback fixe.
        let wf = cb2
            .iter()
            .find(|r| r.0 > dbg.0 + 20)
            .copied()
            .or(Some((245, 267, 3, 31)));
        match wf {
            Some(r) => {
                let (wx, wy) = center(r);
                let _ = click_px(&mut mcp, &shot_c, wx, wy);
                mcp.call("wait", json!({"ms": 900}));
                let (shot_d, _img_d, _, _) = screenshot(&mut mcp, &artifacts, "shot4-workflow.png");
                let d = mcp.call("diff", json!({"shot_id": shot_d, "other_shot_id": shot_c}));
                let ratio = d.get("changed_ratio").or(d.get("ratio")).and_then(|v| v.as_f64()).unwrap_or(0.0);
                check!(
                    "ui.fenetre-workflow",
                    ratio > 0.003,
                    format!("diff MCP changed_ratio={ratio:.4} après ouverture workflow")
                );
            }
            None => check!("ui.fenetre-workflow", false, "case « workflow » non apparue après debug".to_string()),
        }
    }

    // 8) Enregistrement --record-input.
    let rec = artifacts.join("events.jsonl");
    let n = std::fs::read_to_string(&rec).map(|s| s.lines().count()).unwrap_or(0);
    check!("record-input.events", n > 10, format!("{n} lignes dans events.jsonl"));

    finish(&results, &artifacts);
}

fn finish(results: &[(String, bool, String)], artifacts: &Path) {
    let failed = results.iter().filter(|r| !r.1).count();
    let summary = format!(
        "E2E wayland-mcp: {} checks, {} OK, {} FAIL\n{}",
        results.len(),
        results.len() - failed,
        failed,
        results.iter().map(|r| format!("  [{}] {} — {}", if r.1 { "PASS" } else { "FAIL" }, r.0, r.2)).collect::<Vec<_>>().join("\n")
    );
    std::fs::write(artifacts.join("summary.txt"), &summary).unwrap();
    println!("{summary}");
    std::process::exit(if failed == 0 { 0 } else { 1 });
}
