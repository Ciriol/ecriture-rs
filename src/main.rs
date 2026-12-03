//! UI egui : canvas d'écriture + bouton de reconnaissance.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};

use anyhow::Context as _;
use eframe::egui;
use ecriture_rs::digits::DigitClassifier;
use ecriture_rs::ink::{self, Point, Stroke};
use ecriture_rs::logview::{self, LogitsView};
use ecriture_rs::pintrace::{self, FeatsView, RenderTrace};
use ecriture_rs::pipeline::{PipelineState, Step};
use ecriture_rs::recognizer::{
    CrnnRecognizer, DecodeOptions, DigitRecognizer, HybridRecognizer, MockRecognizer, Norm,
    Recognizer,
};
use egui_snarl::ui::{PinInfo, SnarlPin, SnarlViewer, SnarlWidget};
use egui_snarl::{InPin, InPinId, NodeId, OutPin, OutPinId, Snarl};
use ecriture_rs::tablet::{self, TabletEvent};
use ecriture_rs::wintrace::{self, BeamHypothesis, TraceLog, WindowTrace};
use ecriture_rs::wordseg::WordSegRecognizer;
use ecriture_rs::{doctr, lexicon, model};

/// Délai de pause (en secondes) après lequel on re-reconnaît la fenêtre en cours.
const DEBOUNCE_SECS: f64 = 0.6;
/// Pause plus longue (s) après laquelle la fenêtre en cours est figée dans le texte.
const FINALIZE_PAUSE_SECS: f64 = 2.0;
/// Nombre max de strokes non finalisés dans la fenêtre glissante.
const WINDOW_MAX_STROKES: usize = 12;

struct InkApp {
    strokes: Vec<Stroke>,
    current: Option<Stroke>,
    /// Texte finalisé (figé).
    result: String,
    /// Hypothèse courante de la fenêtre glissante (révisable, affichée en gris).
    pending_text: String,
    /// Nombre de strokes finalisés (intégrés dans `result`).
    finalized: usize,
    /// Temps (s) du dernier point tracé.
    last_draw_time: f64,
    recognizer: Box<dyn Recognizer>,
    /// Un touch (stylet/doigt) est actuellement actif.
    touch_active: bool,
    /// Bouton principal de la souris réellement enfoncé. État suivi nous-mêmes
    /// à partir des événements bruts : `pointer.any_down()` peut rester bloqué
    /// après un contact stylet sous Wayland (le release du PointerButton émulé
    /// n'arrive jamais), ce qui faisait tracer la souris en hover.
    mouse_down: bool,
    /// Temps du dernier événement Touch reçu (détecte un touch bloqué : Start sans End).
    last_touch_event: f64,
    /// Temps du dernier événement tablette evdev reçu (détecte un contact bloqué : Up manqué).
    last_tablet_event: f64,
    /// Un contact stylet est actif via evdev (aucun événement winit reçu).
    tablet_active: bool,
    /// Dernière position connue d'un touch (si le backend n'émule pas la souris).
    last_touch_pos: Option<egui::Pos2>,
    /// Mode debug : affiche les événements d'entrée reçus.
    debug: bool,
    debug_info: String,
    /// Image envoyée au modèle lors de la dernière reconnaissance (mode debug,
    /// backend image uniquement — un modèle online ne produit pas d'image).
    debug_img: Option<egui::ColorImage>,
    /// Features de trajectoire `[T, 8]` envoyées au modèle online lors de la
    /// dernière reconnaissance (mode debug) : positions normalisées en tête.
    debug_feats: Option<Vec<f32>>,
    /// Inspecteur de logits (heatmap T×C + diagnostic CTC), rempli à la
    /// dernière reconnaissance (mode debug) depuis `Recognizer::last_logits`
    /// + `last_nbest` (voir `logview::LogitsView`, note vault 10.2).
    logits_view: Option<LogitsView>,
    /// Trace des sous-étapes du prétraitement image (rendu brut → resize →
    /// normalisation, miniatures + histogrammes), remplie à la dernière
    /// reconnaissance depuis `Recognizer::last_render_trace` (mode debug,
    /// `pintrace::RenderTrace`) — inspecteur du pin « Rendu image ».
    render_trace: Option<RenderTrace>,
    /// Inspecteur de pin ouvert dans le panneau workflow (clic sur un pin du
    /// graphe, case « logits », ou menu du nœud) : `None` = fermé.
    inspector: Option<PinFlow>,
    /// Réception des événements du stylet lus via evdev.
    tablet_rx: Option<Receiver<TabletEvent>>,
    /// Compteur d'événements tablette reçus (pour le mode debug).
    tablet_count: u64,
    /// Sources de modèles proposées dans le menu déroulant (haut à droite).
    model_sources: Vec<ModelSource>,
    /// Index dans `model_sources` du modèle sélectionné (actif ou en chargement).
    model_index: usize,
    /// Description du modèle actif (backend, taille d'entrée, erreur...).
    model_desc: String,
    /// Modèle de trajectoires (online rten) actif, affiché dans l'UI :
    /// `Some("model.onnx (embarqué|cache|custom)")` si chargé, None sinon.
    online_model: Option<String>,
    /// Backend de reconnaissance actif (online rten / CRNN image / chiffres
    /// isolés) : détermine les phases actives du graphe workflow.
    backend: BackendKind,
    /// Un chargement de modèle est en cours en arrière-plan.
    model_loading: bool,
    /// Réception du reconnaisseur chargé en arrière-plan (bascule à chaud).
    model_rx: Option<Receiver<(Box<dyn Recognizer>, String, Option<String>)>>,
    /// Config CLI (pour recharger un modèle avec les mêmes options).
    cfg: Config,
    /// Options de décodage (beam, lexique...) appliquées à chaque modèle.
    decode_opts: DecodeOptions,
    /// Label de vérité terrain pour l'export InkML (pré-rempli avec le texte
    /// reconnu, éditable manuellement avant export).
    export_label: String,
    /// Dernier label auto-généré (pour ne pas écraser une correction manuelle).
    last_auto_label: String,
    /// Statut du dernier export InkML (chemin écrit ou erreur).
    export_status: String,
    /// Enregistreur d'input (--record-input) : une ligne JSONL par frame egui
    /// et par batch d'événements tablette evdev.
    recorder: Option<std::io::BufWriter<std::fs::File>>,
    /// Nombre de frames enregistrées (flush périodique du BufWriter).
    recorded_frames: u64,
    /// Graphe workflow de la chaîne de reconnaissance (mode debug) : étapes
    /// activables/désactivables, undo, trace E/S de chaque nœud.
    pipeline: PipelineUi,
    /// Fenêtre du graphe workflow ouverte ?
    wf_open: bool,
    /// Journal de débogage des fenêtres glissantes (mode debug) : une entrée
    /// par fenêtre envoyée au modèle, avec fusion avant/après
    /// (`wintrace::TraceLog`).
    wintrace: TraceLog,
}

/// Une ligne d'un fichier d'enregistrement d'input (JSONL) : soit une frame
/// egui complète (`RawInput` sérialisé, avec time + events), soit un batch
/// d'événements tablette lus via evdev (qui ne passent pas par winit).
#[derive(serde::Serialize, serde::Deserialize)]
enum RecordedLine {
    Frame(egui::RawInput),
    Tablet(Vec<TabletEvent>),
}

/// Données d'un nœud du graphe workflow (mode debug) : l'étape de la chaîne
/// et la dernière ligne de trace affichée dans le corps du nœud (E/S mesurées).
struct NodeData {
    step: Step,
    info: String,
}

/// Graphe workflow (egui-snarl) + état du pipeline (étapes actives, undo).
struct PipelineUi {
    state: PipelineState,
    snarl: Snarl<NodeData>,
    /// Label du backend actif (modèle online rten ou CRNN image), affiché dans
    /// le titre du nœud « Modèle » : reflète en temps réel le choix du menu
    /// des modèles (voir `InkApp::current_model_label`).
    model_label: String,
}

/// Connecte la sortie `fo` du nœud `from` à l'entrée `ti` du nœud `to`.
fn snarl_connect(snarl: &mut Snarl<NodeData>, from: NodeId, fo: usize, to: NodeId, ti: usize) {
    snarl.connect(
        OutPinId {
            node: from,
            output: fo,
        },
        InPinId {
            node: to,
            input: ti,
        },
    );
}

impl PipelineUi {
    /// Construit le graphe de la chaîne de reconnaissance : Entrée → (Chiffres LR
    /// | Rendu image → [Word-seg] → Modèle → Beam CTC ← LM caractères → Lexique FR
    /// → Sortie), avec la branche chiffres qui rejoint directement la Sortie.
    fn new(has_word_seg: bool) -> Self {
        let mut snarl = Snarl::new();
        let mk = |step: Step| NodeData {
            step,
            info: String::new(),
        };
        let input = snarl.insert_node(egui::pos2(40.0, 120.0), mk(Step::Input));
        let digits = snarl.insert_node(egui::pos2(40.0, 300.0), mk(Step::Digits));
        let render = snarl.insert_node(egui::pos2(230.0, 120.0), mk(Step::Render));
        let wordseg = if has_word_seg {
            Some(snarl.insert_node(egui::pos2(420.0, 120.0), mk(Step::WordSeg)))
        } else {
            None
        };
        let model_x = if has_word_seg { 610.0 } else { 420.0 };
        let model = snarl.insert_node(egui::pos2(model_x, 120.0), mk(Step::Model));
        let beam = snarl.insert_node(egui::pos2(model_x + 190.0, 120.0), mk(Step::BeamCtc));
        let charlm = snarl.insert_node(egui::pos2(model_x + 190.0, 300.0), mk(Step::CharLm));
        let lexicon = snarl.insert_node(egui::pos2(model_x + 380.0, 120.0), mk(Step::Lexicon));
        let output = snarl.insert_node(egui::pos2(model_x + 570.0, 120.0), mk(Step::Output));

        snarl_connect(&mut snarl, input, 0, render, 0);
        snarl_connect(&mut snarl, input, 1, digits, 0);
        match wordseg {
            Some(ws) => {
                snarl_connect(&mut snarl, render, 0, ws, 0);
                snarl_connect(&mut snarl, ws, 0, model, 0);
            }
            None => snarl_connect(&mut snarl, render, 0, model, 0),
        }
        snarl_connect(&mut snarl, model, 0, beam, 0);
        snarl_connect(&mut snarl, charlm, 0, beam, 1);
        snarl_connect(&mut snarl, beam, 0, lexicon, 0);
        snarl_connect(&mut snarl, lexicon, 0, output, 0);
        snarl_connect(&mut snarl, digits, 0, output, 1);

        Self {
            state: PipelineState::new(has_word_seg),
            snarl,
            model_label: String::new(),
        }
    }

    /// Met à jour le label du backend affiché sur le nœud « Modèle ».
    fn set_model_label(&mut self, label: impl Into<String>) {
        self.model_label = label.into();
    }
}

/// Titre du nœud « Modèle » du graphe : nom de l'étape + backend actif
/// (tronqué pour tenir dans le header du nœud).
fn model_node_title(model_label: &str) -> String {
    let l = model_label.trim();
    if l.is_empty() {
        return Step::Model.label().to_string();
    }
    let short: String = l.chars().take(48).collect();
    if l.chars().count() > 48 {
        format!("{} · {short}…", Step::Model.label())
    } else {
        format!("{} · {l}", Step::Model.label())
    }
}

/// Backend de reconnaissance actif — détermine quelles phases du graphe
/// participent réellement au flux (vérifié contre `online.rs` / `recognizer.rs`) :
/// - `Online` : `OnlineRecognizer::recognize_strokes` = `ink::strokes_to_features`
///   `[1,T,8]` → modèle rten → logits. **Pas de rendu image** (l'image n'est
///   rendue que par le fallback `inner` en cas d'erreur).
/// - `Image` : `CrnnRecognizer` = `ink::render_to_image` → prétraitement
///   (bbox 75 %, resize bilinéaire, normalisation) → CRNN candle → logits.
/// - `Digits` : `DigitRecognizer` = `render_strokes_28` (image 28×28) → LR
///   softmax → chiffre ; les nœuds image/CTC sont hors pile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BackendKind {
    Online,
    Image,
    Digits,
}

/// Titre du nœud de prétraitement selon le backend : avec le modèle online
/// rten, on travaille sur les **trajectoires** (features), pas sur une image.
fn preproc_title(online: bool) -> &'static str {
    if online {
        "Features [1,T,8]"
    } else {
        "Rendu image"
    }
}

/// Descripteur de la sortie du nœud de prétraitement selon le backend.
fn preproc_out_desc(online: bool) -> &'static str {
    if online {
        "features [1,T,8]"
    } else {
        "image H×W"
    }
}

/// Une étape est hors pile (grisée dans le graphe) quand elle ne participe pas
/// au backend actif : backend « chiffres isolés » = LR 28×28 seul (pas de
/// rendu ligne / CRNN / CTC) ; sinon la branche chiffres n'existe que si le
/// classifieur LR est dans la pile (HybridRecognizer, « +chiffres LR » dans la
/// description du modèle).
fn step_inactive_for_backend(s: Step, backend: BackendKind, digits_in_pile: bool) -> bool {
    match backend {
        BackendKind::Digits => matches!(
            s,
            Step::Render | Step::Model | Step::BeamCtc | Step::CharLm | Step::Lexicon
        ),
        BackendKind::Online | BackendKind::Image => s == Step::Digits && !digits_in_pile,
    }
}

/// Flux de données qu'on peut inspecter en cliquant sur un pin du graphe
/// workflow (mode debug) : chaque pin ouvre un panneau dédié sous le graphe.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PinFlow {
    /// Pin du nœud de prétraitement (« Rendu image » / « Features [T,8] ») :
    /// sous-étapes du rendu (miniatures + histogrammes) ou courbes des
    /// features de trajectoire.
    Preproc,
    /// Pin « logits [T, C] » (sortie Modèle / entrée Beam CTC) : heatmap +
    /// diagnostic CTC (inspecteur de logits, note vault 10.2).
    Logits,
    /// Pin « N-best » (sortie Beam CTC / Lexique → Sortie) : comparatif
    /// glouton / beam / final (après lexique) avec diff.
    Nbest,
    /// Pin de la branche chiffres LR : miniature 28×28 + seuil.
    Digits,
}

impl PinFlow {
    fn label(self) -> &'static str {
        match self {
            PinFlow::Preproc => "Prétraitement (rendu / features)",
            PinFlow::Logits => "Logits [T, C] (heatmap)",
            PinFlow::Nbest => "N-best : glouton / beam / final",
            PinFlow::Digits => "Chiffre isolé (LR 28×28)",
        }
    }
}

/// Flux inspectable porté par un pin du graphe : `is_output` distingue la
/// sortie de l'entrée d'un nœud, `idx` est l'index du pin.
fn pin_flow(step: Step, is_output: bool, idx: usize) -> Option<PinFlow> {
    match (step, is_output, idx) {
        (Step::Input, true, 0) | (Step::Render, _, _) => Some(PinFlow::Preproc),
        (Step::Input, true, 1) => Some(PinFlow::Digits),
        (Step::Model, true, _) | (Step::BeamCtc, false, 0) => Some(PinFlow::Logits),
        (Step::BeamCtc, true, _) | (Step::Lexicon, _, _) | (Step::Output, false, 0) => {
            Some(PinFlow::Nbest)
        }
        (Step::Digits, _, _) | (Step::Output, false, 1) => Some(PinFlow::Digits),
        _ => None,
    }
}

/// Couleur de pin selon le type de donnée qui transite. Le nœud de
/// prétraitement change de couleur selon le backend : bleu = image, violet =
/// features de trajectoires (online rten).
fn pin_color(step: Step, online: bool) -> egui::Color32 {
    if step == Step::Render {
        return if online {
            egui::Color32::from_rgb(0x80, 0x40, 0xff)
        } else {
            egui::Color32::from_rgb(0x40, 0x70, 0xff)
        };
    }
    match step {
        Step::Input => egui::Color32::from_rgb(0x40, 0x70, 0xff),
        Step::Render => unreachable!("géré par le early return ci-dessus"),
        Step::Digits => egui::Color32::from_rgb(0xb0, 0x60, 0x00),
        Step::WordSeg => egui::Color32::from_rgb(0x00, 0x90, 0x90),
        Step::Model => egui::Color32::from_rgb(0xb0, 0x00, 0xb0),
        Step::BeamCtc => egui::Color32::from_rgb(0xb0, 0x00, 0x00),
        Step::CharLm | Step::Lexicon => egui::Color32::from_rgb(0x00, 0x80, 0x00),
        Step::Output => egui::Color32::from_rgb(0x60, 0x60, 0x60),
    }
}

/// Viewer egui-snarl du workflow : header = case activer/désactiver + titre,
/// pins = descripteurs d'E/S, body = dernière trace du nœud, menu clic droit.
struct WorkflowViewer<'a> {
    state: &'a mut PipelineState,
    /// Backend actif, affiché dans le titre du nœud « Modèle ».
    model_label: &'a str,
    /// Backend de reconnaissance actif : le nœud de prétraitement affiche
    /// « Features [1,T,8] » (online rten) ou « Rendu image » (CRNN), et les
    /// étapes hors pile sont grisées.
    backend: BackendKind,
    /// Le classifieur de chiffres est-il dans la pile (HybridRecognizer) ?
    digits_in_pile: bool,
    /// Inspecteur de pin à ouvrir (set au clic sur un pin ou via le menu d'un
    /// nœud) — rendu sous le graphe par `InkApp::ui_inner`.
    inspector: &'a mut Option<PinFlow>,
    /// Image envoyée au modèle (backend image) : aperçu inline dans le body
    /// du nœud « Rendu image » (miniature + mini-histogramme).
    img: Option<&'a egui::ColorImage>,
    /// Features [T, 8] envoyées au modèle online : mini-courbes dans le body
    /// du nœud de prétraitement (backend online).
    feats: Option<&'a [f32]>,
}

impl SnarlViewer<NodeData> for WorkflowViewer<'_> {
    fn title(&mut self, node: &NodeData) -> String {
        if node.step == Step::Model {
            model_node_title(self.model_label)
        } else if node.step == Step::Render {
            preproc_title(self.backend == BackendKind::Online).to_string()
        } else {
            node.step.label().to_string()
        }
    }

    fn inputs(&mut self, node: &NodeData) -> usize {
        match node.step {
            Step::Input => 0,
            Step::BeamCtc => 2, // logits du modèle + LM caractères
            Step::Output => 2,  // lexique + branche chiffres
            _ => 1,
        }
    }

    fn outputs(&mut self, node: &NodeData) -> usize {
        match node.step {
            Step::Input => 2, // rendu image + branche chiffres
            Step::Output => 0,
            _ => 1,
        }
    }

    fn show_input(
        &mut self,
        pin: &InPin,
        ui: &mut egui::Ui,
        snarl: &mut Snarl<NodeData>,
    ) -> impl SnarlPin + 'static {
        let step = snarl[pin.id.node].step;
        ui.label(egui::RichText::new(step.input_desc()).small().monospace());
        // Pin cliquable : ouvre l'inspecteur du flux qui entre ici.
        if let Some(flow) = pin_flow(step, false, pin.id.input) {
            let r = ui
                .add(
                    egui::Label::new(
                        egui::RichText::new("inspecter")
                            .small()
                            .monospace()
                            .color(egui::Color32::from_rgb(0x40, 0x70, 0xff)),
                    )
                    .sense(egui::Sense::click()),
                )
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text("ouvrir l'inspecteur de ce flux sous le graphe");
            if r.clicked() {
                *self.inspector = Some(flow);
            }
        }
        PinInfo::circle().with_fill(pin_color(step, self.backend == BackendKind::Online))
    }

    fn show_output(
        &mut self,
        pin: &OutPin,
        ui: &mut egui::Ui,
        snarl: &mut Snarl<NodeData>,
    ) -> impl SnarlPin + 'static {
        let step = snarl[pin.id.node].step;
        let online = self.backend == BackendKind::Online;
        let desc = if step == Step::Render {
            preproc_out_desc(online)
        } else {
            step.output_desc()
        };
        ui.label(egui::RichText::new(desc).small().monospace());
        // Pin cliquable : ouvre l'inspecteur du flux qui sort ici.
        if let Some(flow) = pin_flow(step, true, pin.id.output) {
            let r = ui
                .add(
                    egui::Label::new(
                        egui::RichText::new("inspecter")
                            .small()
                            .monospace()
                            .color(egui::Color32::from_rgb(0x40, 0x70, 0xff)),
                    )
                    .sense(egui::Sense::click()),
                )
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text("ouvrir l'inspecteur de ce flux sous le graphe");
            if r.clicked() {
                *self.inspector = Some(flow);
            }
        }
        PinInfo::circle().with_fill(pin_color(step, online))
    }

    fn has_body(&mut self, _node: &NodeData) -> bool {
        true
    }

    fn show_body(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut egui::Ui,
        snarl: &mut Snarl<NodeData>,
    ) {
        let step = snarl[node].step;
        let info = snarl[node].info.clone();
        let enabled = self.state.is_enabled(step);
        let inactive = step_inactive_for_backend(step, self.backend, self.digits_in_pile);
        let color = if inactive || !enabled {
            egui::Color32::DARK_RED
        } else {
            egui::Color32::GRAY
        };
        // Aperçu inline du flux de prétraitement dans le nœud « Rendu image »
        // / « Features [T,8] » : miniature + mini-histogramme (backend image)
        // ou mini-courbes des 8 features (backend online). Le détail complet
        // (sous-étapes) s'ouvre en cliquant sur le pin « inspecter ».
        if step == Step::Render && !inactive {
            if self.backend == BackendKind::Online {
                if let Some(f) = self.feats {
                    draw_feats_plot(ui, f, ink::FEATURE_F, 150.0, 40.0, false);
                }
            } else if let Some(ci) = self.img {
                let tex = ui
                    .ctx()
                    .load_texture("wf_render_thumb", ci.clone(), egui::TextureOptions::NEAREST);
                ui.add(egui::Image::new(&tex).max_size(egui::vec2(150.0, 44.0)));
                draw_histogram(ui, &pintrace::histogram(ci.as_raw()), 150.0, 14.0);
            }
        }
        let text = if inactive {
            "hors pile pour ce backend"
        } else if info.is_empty() {
            "…"
        } else {
            info.as_str()
        };
        ui.label(egui::RichText::new(text).small().monospace().color(color));
    }

    fn show_header(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut egui::Ui,
        snarl: &mut Snarl<NodeData>,
    ) {
        let step = snarl[node].step;
        let toggleable = step.toggleable() && (step != Step::WordSeg || self.state.has_word_seg);
        let inactive = step_inactive_for_backend(step, self.backend, self.digits_in_pile);
        ui.horizontal(|ui| {
            if toggleable {
                let mut on = self.state.is_enabled(step);
                if ui.checkbox(&mut on, "").changed() && on != self.state.is_enabled(step) {
                    self.state.toggle(step);
                }
            }
            // egui-snarl : quand show_header est implémenté, c'est lui qui rend
            // le header (title() n'est plus affiché) → le nœud « Modèle » y
            // montre le backend actif, et le nœud de prétraitement « Features
            // [1,T,8] » (online) ou « Rendu image » (CRNN).
            let mut t = if step == Step::Model {
                egui::RichText::new(model_node_title(self.model_label)).strong()
            } else if step == Step::Render {
                egui::RichText::new(preproc_title(self.backend == BackendKind::Online)).strong()
            } else {
                egui::RichText::new(step.label()).strong()
            };
            if inactive || (toggleable && !self.state.is_enabled(step)) {
                t = t.color(egui::Color32::DARK_RED);
            }
            ui.label(t);
        });
    }

    fn has_node_menu(&mut self, node: &NodeData) -> bool {
        node.step.toggleable() && (node.step != Step::WordSeg || self.state.has_word_seg)
    }

    fn show_node_menu(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut egui::Ui,
        snarl: &mut Snarl<NodeData>,
    ) {
        let step = snarl[node].step;
        let on = self.state.is_enabled(step);
        let label = if on {
            "Désactiver cette étape"
        } else {
            "Activer cette étape"
        };
        if ui.button(label).clicked() {
            self.state.toggle(step);
            ui.close();
        }
        // Le nœud « Beam CTC » ouvre l'inspecteur de logits (heatmap T×C,
        // diagnostic CTC — note vault 10.2).
        if step == Step::BeamCtc && ui.button("Inspecter les logits (heatmap)").clicked() {
            *self.inspector = Some(PinFlow::Logits);
            ui.close();
        }
        // Les autres nœuds ouvrent l'inspecteur de leur flux de sortie.
        if step != Step::BeamCtc {
            if let Some(flow) = pin_flow(step, true, 0) {
                if ui
                    .button(format!("Inspecter : {}", flow.label()))
                    .clicked()
                {
                    *self.inspector = Some(flow);
                    ui.close();
                }
            }
        }
    }
}

impl InkApp {
    fn new(
        recognizer: Box<dyn Recognizer>,
        model_desc: String,
        online_model: Option<String>,
        model_sources: Vec<ModelSource>,
        model_index: usize,
        cfg: Config,
        decode_opts: DecodeOptions,
        tablet_device: Option<String>,
        ctx: egui::Context,
    ) -> Self {
        // Lance la lecture evdev des périphériques stylet/touch en arrière-plan.
        // Le thread evdev réveille egui (request_repaint) à chaque événement.
        let (tx, rx) = channel();
        tablet::spawn_readers(tx, tablet_device, ctx);
        let mut app = Self::with_tablet_rx(
            recognizer,
            model_desc,
            model_sources,
            model_index,
            cfg.clone(),
            decode_opts,
            Some(rx),
        );
        app.online_model = online_model;
        app.backend = app.compute_backend();
        // Label initial du backend sur le nœud « Modèle » du graphe workflow.
        app.pipeline.set_model_label(app.current_model_label());
        // --record-input : enregistre chaque frame dans un fichier JSONL.
        app.recorder = cfg.record_input.as_ref().map(|p| {
            let f = std::fs::File::create(p).unwrap_or_else(|e| {
                eprintln!("record-input: impossible de créer {p}: {e}");
                std::process::exit(1);
            });
            eprintln!("record-input: écriture des événements dans {p}");
            std::io::BufWriter::new(f)
        });
        app
    }

    /// Construit l'app avec le channel tablette fourni (`None` = pas de
    /// lecture evdev ; utilisé par les tests).
    fn with_tablet_rx(
        recognizer: Box<dyn Recognizer>,
        model_desc: String,
        model_sources: Vec<ModelSource>,
        model_index: usize,
        cfg: Config,
        decode_opts: DecodeOptions,
        tablet_rx: Option<Receiver<TabletEvent>>,
    ) -> Self {
        let has_word_seg = cfg.word_seg;
        Self {
            strokes: Vec::new(),
            current: None,
            result: String::new(),
            pending_text: String::new(),
            finalized: 0,
            last_draw_time: 0.0,
            recognizer,
            touch_active: false,
            mouse_down: false,
            last_touch_event: 0.0,
            last_tablet_event: 0.0,
            tablet_active: false,
            last_touch_pos: None,
            debug: false,
            debug_info: String::new(),
            debug_img: None,
            debug_feats: None,
            logits_view: None,
            render_trace: None,
            inspector: None,
            tablet_rx,
            tablet_count: 0,
            model_sources,
            model_index,
            model_desc,
            online_model: None,
            backend: BackendKind::Image,
            model_loading: false,
            model_rx: None,
            cfg,
            decode_opts,
            export_label: String::new(),
            last_auto_label: String::new(),
            export_status: String::new(),
            recorder: None,
            recorded_frames: 0,
            pipeline: PipelineUi::new(has_word_seg),
            wf_open: false,
            wintrace: TraceLog::new(),
        }
    }

    /// Enregistre la frame egui courante (RawInput complet : time, screen_rect,
    /// events...) comme une ligne JSONL. Flush à chaque ligne : un kill brutal
    /// de l'app ne doit rien perdre.
    fn record_frame(&mut self, ctx: &egui::Context) {
        use std::io::Write as _;
        if let Some(w) = &mut self.recorder {
            let raw = ctx.input(|i| i.raw.clone());
            if let Ok(line) = serde_json::to_string(&RecordedLine::Frame(raw)) {
                let _ = writeln!(w, "{line}");
                let _ = w.flush();
                self.recorded_frames += 1;
            }
        }
    }

    /// Enregistre un batch d'événements tablette (evdev) reçus cette frame.
    fn record_tablet(&mut self, events: &[TabletEvent]) {
        use std::io::Write as _;
        if let Some(w) = &mut self.recorder {
            if let Ok(line) = serde_json::to_string(&RecordedLine::Tablet(events.to_vec())) {
                let _ = writeln!(w, "{line}");
                let _ = w.flush();
            }
        }
    }

    /// Flush final du fichier d'enregistrement.
    fn flush_recorder(&mut self) {
        use std::io::Write as _;
        if let Some(w) = &mut self.recorder {
            let _ = w.flush();
        }
    }

    /// Met à jour le label d'export (vérité terrain) avec le texte reconnu,
    /// sans écraser une correction manuelle de l'utilisateur.
    fn sync_export_label(&mut self) {
        let mut cur = self.result.clone();
        if !self.pending_text.is_empty() {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(&self.pending_text);
        }
        if self.export_label.is_empty() || self.export_label == self.last_auto_label {
            self.export_label = cur.clone();
            self.last_auto_label = cur;
        }
    }

    /// Exporte les strokes courants en InkML dans `exports/` (relatif au CWD).
    fn do_export(&mut self) {
        if self.strokes.is_empty() {
            self.export_status = "rien à exporter (aucun stroke)".to_string();
            return;
        }
        match export_inkml_to(std::path::Path::new("exports"), &self.strokes, &self.export_label) {
            Ok(p) => {
                self.export_status = format!("exporté : {}", p.display());
                eprintln!("{}", self.export_status);
            }
            Err(e) => self.export_status = format!("erreur export : {e}"),
        }
    }

    /// Charge un autre modèle dans un thread d'arrière-plan (le téléchargement
    /// HF + le parsing du checkpoint peuvent prendre plusieurs secondes) puis
    /// bascule dessus dès réception.
    fn start_model_load(&mut self, idx: usize, ctx: egui::Context) {
        let src = self.model_sources[idx].clone();
        let cfg = self.cfg.clone();
        let opts = self.decode_opts.clone();
        let (tx, rx) = channel();
        self.model_rx = Some(rx);
        self.model_loading = true;
        self.model_desc = format!("chargement de {} ...", src.label());
        self.online_model = None;
        // Le graphe workflow affiche « chargement… » sur le nœud « Modèle ».
        self.pipeline.set_model_label(self.current_model_label());
        std::thread::spawn(move || {
            let device = candle_core::Device::Cpu;
            let (rec, desc, online) = build_recognizer(&src, &cfg, opts, &device);
            let _ = tx.send((rec, desc, online));
            ctx.request_repaint();
        });
    }

    /// Sélecteur de modèle (menu déroulant) + indicateurs (description, modèle
    /// online rten actif), affiché en bas à gauche du panneau résultat.
    fn model_selector_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let selected = if self.model_loading {
                "chargement…".to_string()
            } else {
                // Le nom du menu reflète la pile réelle : le modèle online
                // rten fait la reconnaissance, l'entrée CRNN n'est que le
                // repli image (« image · … »).
                let base = self.model_sources[self.model_index].menu_label();
                match &self.online_model {
                    Some(_) => format!("online rten + {base}"),
                    None => base,
                }
            };
            let mut new_index = self.model_index;
            egui::ComboBox::from_id_salt("model_choice")
                .width(360.0)
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    for (i, s) in self.model_sources.iter().enumerate() {
                        ui.selectable_value(&mut new_index, i, s.menu_label());
                    }
                });
            if !self.model_loading && new_index != self.model_index {
                self.model_index = new_index;
                self.start_model_load(new_index, ui.ctx().clone());
            }
            // Indicateurs à droite de la ligne : description + modèle online.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let desc_color = if self.model_loading {
                    egui::Color32::GOLD
                } else {
                    egui::Color32::GRAY
                };
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(&self.model_desc).small().color(desc_color),
                    )
                    .truncate(),
                );
                // Indicateur explicite du modèle de trajectoires (online rten)
                // actif : le desc ci-dessus est tronqué et ne le montre pas.
                let (online_txt, online_color) = match &self.online_model {
                    Some(o) if self.model_loading => {
                        ("online rten : chargement…".to_string(), egui::Color32::GOLD)
                    }
                    Some(o) => (format!("online rten : {o}"), egui::Color32::DARK_GREEN),
                    None => (
                        "sans modèle online (CRNN image seul)".to_string(),
                        egui::Color32::GRAY,
                    ),
                };
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(online_txt).small().color(online_color),
                    )
                    .truncate(),
                );
            });
        });
    }

    /// Label compact de la pile de modèles active (backend online rten ou
    /// CRNN image), affiché dans le titre du nœud « Modèle » du graphe
    /// workflow : reflète le choix du menu des modèles en temps réel.
    fn current_model_label(&self) -> String {
        if self.model_loading {
            return "chargement…".to_string();
        }
        match &self.online_model {
            Some(o) => format!("online rten · {o}"),
            None => self.model_sources[self.model_index].menu_label(),
        }
    }

    /// Backend de reconnaissance actif, déduit de la source du menu et du
    /// modèle online chargé (voir `BackendKind` pour la correspondance avec
    /// les phases réelles du graphe).
    fn compute_backend(&self) -> BackendKind {
        if matches!(self.model_sources[self.model_index], ModelSource::Digits) {
            BackendKind::Digits
        } else if self.online_model.is_some() {
            BackendKind::Online
        } else {
            BackendKind::Image
        }
    }

    /// Le classifieur de chiffres isolés est-il dans la pile active
    /// (HybridRecognizer, « +chiffres LR » dans la description) ?
    fn digits_in_pile(&self) -> bool {
        self.model_desc.contains("chiffres LR")
    }

    /// Bascule sur le modèle reçu de l'arrière-plan et re-reconnaît ce qui
    /// est à l'écran avec le nouveau modèle.
    fn apply_loaded_model(&mut self, rec: Box<dyn Recognizer>, desc: String, online: Option<String>) {
        self.model_rx = None;
        self.model_loading = false;
        eprintln!("modèle actif : {desc}");
        self.recognizer = rec;
        self.model_desc = desc;
        self.online_model = online;
        self.backend = self.compute_backend();
        // Le nouveau reconnaisseur récupère l'état courant du pipeline
        // (étapes activables/désactivables du graphe workflow).
        self.apply_pipeline_options();
        if self.strokes.len() > self.finalized {
            self.recognize_window();
        } else if !self.strokes.is_empty() {
            self.recognize_all();
        }
        // Le graphe workflow reflète le nouveau backend immédiatement, même
        // sans aucun stroke à re-reconnaître.
        self.update_pipeline_trace();
    }

    /// Ajoute un point au stroke en cours (coordonnées relatives au canvas).
    fn push_point(&mut self, p: egui::Pos2, pressure: f32, now: f64, rect: egui::Rect) {
        if let Some(stroke) = &mut self.current {
            stroke.push(Point {
                x: p.x - rect.min.x,
                y: p.y - rect.min.y,
                t: now,
                pressure,
            });
            self.last_draw_time = now;
        }
    }

    /// Termine le stroke en cours et l'archive.
    fn end_stroke(&mut self, now: f64) {
        if let Some(stroke) = self.current.take() {
            if !stroke.is_empty() {
                self.strokes.push(stroke);
                self.last_draw_time = now;
            }
        }
    }

    /// Capture du tracé souris/touch dans le canvas. On lit les événements
    /// bruts — un stylet sous Wayland arrive en `Event::Touch` avec une force
    /// (pression) et peut aussi émettre un `PointerButton` émulé.
    ///
    /// Souris et touch sont traités SÉPARÉMENT, et l'état du bouton souris est
    /// suivi nous-mêmes (`mouse_down`, bouton principal uniquement) plutôt que
    /// via `pointer.any_down()` : après un contact stylet, le release du
    /// PointerButton émulé peut ne jamais arriver, laissant `any_down()` bloqué
    /// à true — la souris traçait alors en continu en hover. Ici, un Touch
    /// Start remet `mouse_down` à false, et la perte du pointeur / du focus
    /// aussi. Un touch ou un contact evdev sans événement depuis plus d'une
    /// seconde est considéré comme terminé (Start sans End, Up manqué).
    fn handle_pointer_input(&mut self, ui: &egui::Ui, rect: egui::Rect, now: f64) {
        let (mut touch_started, mut touch_ended, mut touch_moved, mut pressure, mut touch_pos) =
            (false, false, false, 1.0f32, None);
        let (btn_pressed, btn_released, pointer_gone, pointer_pos, focused) =
            ui.input(|i| {
                let mut bp = false;
                let mut br = false;
                let mut gone = false;
                for ev in &i.events {
                    match ev {
                        egui::Event::PointerButton {
                            button, pressed, ..
                        } if *button == egui::PointerButton::Primary => {
                            if *pressed {
                                bp = true;
                            } else {
                                br = true;
                            }
                        }
                        egui::Event::PointerGone => gone = true,
                        _ => {}
                    }
                }
                (bp, br, gone, i.pointer.latest_pos(), i.focused)
            });
        ui.input(|i| {
            for ev in &i.events {
                if let egui::Event::Touch { phase, pos, force, .. } = ev {
                    match phase {
                        egui::TouchPhase::Start => {
                            touch_started = true;
                            touch_pos = Some(*pos);
                        }
                        egui::TouchPhase::Move => {
                            touch_moved = true;
                            touch_pos = Some(*pos);
                        }
                        egui::TouchPhase::End | egui::TouchPhase::Cancel => {
                            touch_ended = true;
                        }
                    }
                    if let Some(f) = force {
                        pressure = *f;
                    }
                }
            }
        });

        // --- Mise à jour de l'état touch ---
        if touch_started {
            self.touch_active = true;
            // Un contact tactile n'est pas un clic souris : sous Wayland, le
            // stylet émet parfois un PointerButton pressé dont le release
            // n'arrive jamais ; ne jamais prendre ce `down` pour la souris.
            self.mouse_down = false;
            self.last_touch_event = now;
        }
        if touch_moved || touch_ended {
            self.last_touch_event = now;
        }
        if let Some(p) = touch_pos {
            self.last_touch_pos = Some(p);
        }
        if touch_ended {
            self.touch_active = false;
            self.last_touch_pos = None;
        }
        // Sécurité : un touch sans aucun événement depuis > 1 s est un touch
        // resté bloqué (Start sans End) -> on le termine et on archive le stroke.
        if self.touch_active && now - self.last_touch_event > 1.0 {
            self.touch_active = false;
            self.last_touch_pos = None;
            if !self.mouse_down && !self.tablet_active {
                self.end_stroke(now);
            }
        }
        // Idem pour un contact tablette evdev dont le Up aurait été manqué.
        if self.tablet_active && now - self.last_tablet_event > 1.0 {
            self.tablet_active = false;
            if !self.mouse_down && !self.touch_active {
                self.end_stroke(now);
            }
        }

        // --- Mise à jour de l'état bouton principal de la souris ---
        if btn_pressed && !touch_started && !self.touch_active {
            self.mouse_down = true;
        }
        if btn_released {
            self.mouse_down = false;
        }
        // Le pointeur a quitté la fenêtre ou la fenêtre a perdu le focus : un
        // bouton encore "down" chez egui est un résidu (release hors fenêtre) ->
        // on arrête de tracer.
        if pointer_gone || !focused {
            self.mouse_down = false;
        }

        // Démarre un stroke uniquement sur un vrai début d'input (clic souris
        // ou touch start) avec le pointeur dans le canvas.
        let mouse_pressed = btn_pressed && self.mouse_down;
        let start_pos = touch_pos.or(pointer_pos);
        if (mouse_pressed || touch_started) && start_pos.map(|p| rect.contains(p)).unwrap_or(false) {
            self.current = Some(Stroke::new());
        }

        // Souris : tracer UNIQUEMENT si le bouton principal est réellement enfoncé.
        if self.mouse_down && !touch_ended {
            if let Some(p) = pointer_pos {
                if rect.contains(p) {
                    self.push_point(p, 1.0, now, rect);
                }
            }
        }
        // Touch / stylet : tracer uniquement sur les événements touch reçus
        // dans cette frame (pas de point fantôme si le touch est bloqué).
        if self.touch_active && !touch_ended {
            if let Some(p) = touch_pos {
                if rect.contains(p) {
                    self.push_point(p, pressure, now, rect);
                }
            }
        }
        // Termine le stroke sur relâchement / fin de touch, ou si plus aucun
        // input n'est actif (évite un stroke fantôme bloqué). Le contact
        // tablette lu via evdev compte aussi : winit ne lui remonte aucun
        // événement, donc mouse_down/touch_active restent faux pendant le tracé.
        if btn_released
            || touch_ended
            || (!self.mouse_down && !self.touch_active && !self.tablet_active)
        {
            self.end_stroke(now);
        }
    }

    /// Tracé au stylet lu directement via evdev (winit ne remonte pas
    /// toujours le périphérique à egui). Coordonnées normalisées 0..1 de
    /// l'écran : projetées sur le moniteur entier (points écran via
    /// `viewport.monitor_size`), puis rapportées à la position réelle de la
    /// fenêtre sur l'écran (`viewport.inner_rect`). Fenêtré : seule la zone
    /// physique couverte par la fenêtre est dessinable ; plein écran :
    /// `inner_rect.min == (0,0)`, identique à l'ancien comportement.
    fn handle_tablet_events(&mut self, ctx: &egui::Context, rect: egui::Rect, now: f64) {
        let mut tablet_events = Vec::new();
        if let Some(rx) = &self.tablet_rx {
            while let Ok(ev) = rx.try_recv() {
                tablet_events.push(ev);
            }
        }
        if tablet_events.is_empty() {
            return;
        }
        self.record_tablet(&tablet_events);
        self.last_tablet_event = now;
        let (inner_rect, monitor_size) = ctx.input(|i| {
            let vp = i.raw.viewports.get(&i.raw.viewport_id);
            (vp.and_then(|v| v.inner_rect), vp.and_then(|v| v.monitor_size))
        });
        let inner = inner_rect.unwrap_or_else(|| ctx.viewport_rect());
        let monitor = monitor_size.unwrap_or_else(|| inner.size());
        let to_ui =
            |x: f32, y: f32| egui::pos2(x * monitor.x - inner.min.x, y * monitor.y - inner.min.y);
        for ev in tablet_events {
            self.tablet_count += 1;
            match ev {
                TabletEvent::Down { x, y, pressure } => {
                    let p = to_ui(x, y);
                    if rect.contains(p) {
                        self.current = Some(Stroke::new());
                        self.tablet_active = true;
                        self.push_point(p, pressure, now, rect);
                    }
                }
                TabletEvent::Move { x, y, pressure } => {
                    let p = to_ui(x, y);
                    if rect.contains(p) {
                        self.push_point(p, pressure, now, rect);
                    }
                }
                TabletEvent::Up => {
                    self.tablet_active = false;
                    self.end_stroke(now);
                }
            }
        }
    }

    /// Reconnaissance complète (bouton) : tout est figé dans `result`.
    fn recognize_all(&mut self) {
        if self.strokes.is_empty() && self.current.is_none() {
            self.result = "( rien à reconnaître )".to_string();
            return;
        }
        match self.recognizer.recognize_strokes(&self.strokes) {
            Ok(text) => self.result = text,
            Err(e) => self.result = format!("erreur: {e:#}"),
        }
        self.update_debug();
        self.finalized = self.strokes.len();
        self.pending_text.clear();
        self.sync_export_label();
    }

    /// Texte global affiché : texte finalisé + hypothèse de la fenêtre en cours.
    fn display_text(&self) -> String {
        if self.pending_text.is_empty() {
            self.result.clone()
        } else if self.result.is_empty() {
            self.pending_text.clone()
        } else {
            format!("{} {}", self.result, self.pending_text)
        }
    }

    /// Ajoute au journal de débogage (`wintrace`) la fenêtre qui vient d'être
    /// envoyée au modèle : tranche de strokes, image envoyée, top-1 par pas de
    /// temps, top-5 du beam, texte retenu et texte global avant/après fusion.
    /// Ne trace qu'en mode debug (le `eprintln!` de `TraceLog::push`).
    fn push_window_trace(
        &mut self,
        stroke_range: (usize, usize),
        decoded: String,
        fused_before: String,
        fused_after: String,
    ) {
        if !self.debug {
            return;
        }
        let image_size = self
            .recognizer
            .last_input_image()
            .map(|g| (g.width(), g.height()));
        let top1_per_step = self
            .recognizer
            .last_logits()
            .map(|(data, t, c, charset, _blank)| {
                wintrace::top1_per_step(data, t, c, charset, 4)
            })
            .unwrap_or_default();
        let beam_top5 = self
            .recognizer
            .last_nbest()
            .map(|nb| {
                nb.iter()
                    .take(5)
                    .map(|(s, sc)| BeamHypothesis {
                        text: s.clone(),
                        score: *sc,
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.wintrace.push(WindowTrace {
            window_index: 0, // réindexé par TraceLog::push
            stroke_range,
            image_size,
            top1_per_step,
            beam_top5,
            decoded,
            fused_before,
            fused_after,
        });
    }

    /// Re-reconnaît la fenêtre glissante (strokes non finalisés) et REMPLACE
    /// l'hypothèse en cours : le texte se corrige en direct.
    fn recognize_window(&mut self) {
        let range = (self.finalized, self.strokes.len());
        let pending = &self.strokes[self.finalized..];
        if pending.is_empty() {
            self.pending_text.clear();
            return;
        }
        let before = self.display_text();
        match self.recognizer.recognize_strokes(pending) {
            Ok(text) => self.pending_text = text,
            Err(e) => self.pending_text = format!("erreur: {e:#}"),
        }
        let decoded = self.pending_text.clone();
        let after = self.display_text();
        self.push_window_trace(range, decoded, before, after);
        self.update_debug();
        self.sync_export_label();
    }

    /// Fige la fenêtre courante dans le texte finalisé, avec **fusion par plus
    /// long suffixe commun** (`wintrace::merge_overlap`) : si la fenêtre a
    /// chevauché des strokes déjà figés, le texte reconnu en double est
    /// dédoublonné au lieu d'être concaténé.
    fn finalize_window(&mut self) {
        let range = (self.finalized, self.strokes.len());
        let before = self.display_text();
        if !self.pending_text.is_empty() {
            let decoded = std::mem::take(&mut self.pending_text);
            self.result = wintrace::merge_overlap(&self.result, &decoded);
            let after = self.result.clone();
            self.push_window_trace(range, decoded, before, after);
        }
        self.finalized = self.strokes.len();
        self.pending_text.clear();
        self.sync_export_label();
    }

    /// En mode debug, récupère ce qui a été envoyé au modèle pour l'afficher :
    /// l'image (backend image) ou les features de trajectoire (modèle online).
    fn update_debug(&mut self) {
        if self.debug {
            self.debug_img = self.recognizer.last_input_image().map(|g| {
                egui::ColorImage::from_gray(
                    [g.width() as usize, g.height() as usize],
                    g.as_raw(),
                )
            });
            self.debug_feats = self
                .recognizer
                .last_input_features()
                .map(|f| f.to_vec());
            // Inspecteur de logits : derniers logits [T, C] + N-best du modèle.
            self.logits_view = LogitsView::from_recognizer(self.recognizer.as_ref());
            // Trace des sous-étapes du prétraitement image (inspecteur du pin
            // « Rendu image » ; None pour le modèle online, géré par les features).
            self.render_trace = self.recognizer.last_render_trace().cloned();
            self.update_pipeline_trace();
        }
    }

    /// Propage l'état du pipeline (étapes actives) au reconnaisseur **à chaud** :
    /// options de décodage effectives, chiffres LR, word-seg.
    fn apply_pipeline_options(&mut self) {
        let opts = self.pipeline.state.effective_decode_options(&self.decode_opts);
        self.recognizer.set_decode_options(&opts);
        self.recognizer
            .set_digits_active(self.pipeline.state.is_enabled(Step::Digits));
        self.recognizer
            .set_word_seg_active(self.pipeline.state.is_enabled(Step::WordSeg));
    }

    /// Appelé quand une étape est basculée dans le graphe workflow : propage au
    /// reconnaisseur puis re-reconnaît pour rafraîchir le texte et la trace.
    fn apply_pipeline_changes(&mut self) {
        self.apply_pipeline_options();
        if !self.strokes.is_empty() {
            if self.finalized == self.strokes.len() {
                // Tout était figé : on re-reconnaît tout et on remplace `result`.
                match self.recognizer.recognize_strokes(&self.strokes) {
                    Ok(t) => self.result = t,
                    Err(e) => self.result = format!("erreur: {e:#}"),
                }
                self.update_debug();
            } else {
                // Fenêtre glissante en cours : on re-reconnaît les strokes pending.
                self.recognize_window();
            }
        }
        self.update_pipeline_trace();
        self.sync_export_label();
    }

    /// Rafraîchit les lignes de trace affichées dans le corps des nœuds du
    /// graphe workflow (dernières E/S mesurées à la dernière reconnaissance).
    fn update_pipeline_trace(&mut self) {
        // Le titre du nœud « Modèle » suit le backend actif (menu des modèles).
        self.pipeline.set_model_label(self.current_model_label());
        let n_strokes = self.strokes.len() + usize::from(self.current.is_some());
        let img = self
            .debug_img
            .as_ref()
            .map(|ci| format!("{}×{}", ci.width(), ci.height()));
        let feats_t = self.debug_feats.as_ref().map(|f| f.len() / ink::FEATURE_F);
        let eff = self.pipeline.state.effective_decode_options(&self.decode_opts);
        let online = self.backend == BackendKind::Online;
        // Le prétraitement réel dépend du backend : features [1,T,8] pour le
        // modèle online rten (pas de rendu image), image H×W pour le CRNN.
        let preproc_out = if online {
            match feats_t {
                Some(t) => format!("features [1,{t},8]"),
                None => "features [1,T,8]".to_string(),
            }
        } else {
            img.clone().unwrap_or_else(|| "—".to_string())
        };
        let model_in = preproc_out.clone();
        let model_label = self
            .online_model
            .clone()
            .unwrap_or_else(|| self.model_desc.clone());
        let out_text = self.display_text();
        let mut out_short: String = out_text.chars().take(48).collect();
        if out_text.chars().count() > 48 {
            out_short.push('…');
        }
        let en_digits = self.pipeline.state.is_enabled(Step::Digits);
        let en_wordseg = self.pipeline.state.is_enabled(Step::WordSeg);
        let threshold = self.cfg.digits_threshold;
        let digits_in_pile = self.digits_in_pile();
        for node in self.pipeline.snarl.nodes_mut() {
            // Hors pile pour ce backend (ex. rendu image/CRNN/CTC quand le
            // backend est « chiffres isolés ») : la trace le dit explicitement.
            if step_inactive_for_backend(node.step, self.backend, digits_in_pile) {
                node.info = "hors pile pour ce backend".to_string();
                continue;
            }
            node.info = match node.step {
                Step::Input => format!(
                    "{n_strokes} strokes · {} fenêtres tracées",
                    self.wintrace.windows.len()
                ),
                Step::Digits => format!(
                    "image 28×28 → LR · seuil {threshold:.2} — {}",
                    if en_digits { "actif" } else { "désactivé" }
                ),
                Step::Render => preproc_out.clone(),
                Step::WordSeg => {
                    if en_wordseg {
                        "actif".to_string()
                    } else {
                        "désactivé".to_string()
                    }
                }
                Step::Model => format!("{model_label} · in: {model_in}"),
                Step::BeamCtc => {
                    // Le nœud Beam CTC pointe aussi vers l'inspecteur de logits.
                    let lg = self
                        .logits_view
                        .as_ref()
                        .map(|v| format!(" · logits {}×{}", v.t, v.c))
                        .unwrap_or_default();
                    format!("beam={} · nbest={}{lg}", eff.beam_size, eff.nbest)
                }
                Step::CharLm => format!("poids {:.2}", eff.char_lm_weight),
                Step::Lexicon => format!(
                    "poids {:.2} · {}",
                    eff.lm_weight,
                    if eff.lexicon.is_some() {
                        "lexique FR"
                    } else {
                        "sans lexique"
                    }
                ),
                Step::Output => out_short.clone(),
            };
        }
    }
}

impl eframe::App for InkApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.ui_inner(ui);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.flush_recorder();
    }
}

impl Drop for InkApp {
    fn drop(&mut self) {
        self.flush_recorder();
    }
}

impl InkApp {
    /// Contenu complet de la fenêtre (extrait de `eframe::App::ui` pour être
    /// appelable dans un `egui::Context` de test).
    fn ui_inner(&mut self, ui: &mut egui::Ui) {
        // --record-input : capture la frame courante avant tout traitement.
        self.record_frame(ui.ctx());

        // Modèle chargé en arrière-plan : on bascule dessus.
        let loaded = self.model_rx.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some((rec, desc, online)) = loaded {
            self.apply_loaded_model(rec, desc, online);
        }
        if self.model_loading {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
        }

        egui::Panel::top("bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("ecriture-rs");
                // Cases debug/workflow AVANT les boutons : plus faciles à cibler
                // dans les tests E2E (wayland-mcp, voir tools/e2e-wayland) —
                // ce sont les premiers widgets après le titre.
                if ui.checkbox(&mut self.debug, "debug").changed() && self.debug {
                    // Le mode debug ouvre aussi le graphe workflow.
                    self.wf_open = true;
                }
                if self.debug {
                    ui.checkbox(&mut self.wf_open, "workflow");
                }
                if ui.button("Reconnaître").clicked() {
                    self.recognize_all();
                }
                if ui.button("Effacer").clicked() {
                    self.strokes.clear();
                    self.current = None;
                    self.result.clear();
                    self.pending_text.clear();
                    self.finalized = 0;
                }
                if ui.button("Exporter InkML").clicked() {
                    self.do_export();
                }
                if !self.export_status.is_empty() {
                    let ok = self.export_status.starts_with("exporté");
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&self.export_status).small().color(if ok {
                                egui::Color32::DARK_GREEN
                            } else {
                                egui::Color32::RED
                            }),
                        )
                        .truncate(),
                    );
                }
                ui.label(format!("{} strokes", self.strokes.len()));
                // Le sélecteur de modèle est en bas à gauche (panneau résultat).
            });
        });

        // Mode debug + case « workflow » : panneau du graphe de la chaîne de
        // reconnaissance, intégré DANS l'application, sous la barre haute
        // (debug / Reconnaître / Exporter…) — pas une fenêtre flottante.
        // Chaîne en nœuds (E/S de chaque étape), étapes activables/désactivables
        // (case du header ou clic droit), annulation par Ctrl+Z / bouton.
        if self.debug && self.wf_open {
            egui::Panel::top("workflow")
                .resizable(true)
                .default_size(380.0)
                .min_size(160.0)
                .max_size(640.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let n = self.pipeline.state.undo_len();
                        if ui
                            .add_enabled(n > 0, egui::Button::new(format!("Annuler ({n})")))
                            .clicked()
                        {
                            self.pipeline.state.undo();
                        }
                        if ui.button("Tout réactiver").clicked() {
                            for s in Step::ALL {
                                if s.toggleable() && !self.pipeline.state.is_enabled(s) {
                                    self.pipeline.state.toggle(s);
                                }
                            }
                        }
                        // Case « logits » = raccourci vers l'inspecteur de logits
                        // (les autres inspecteurs de pins s'ouvrent en cliquant
                        // sur un pin « inspecter » du graphe).
                        let mut on = self.inspector == Some(PinFlow::Logits);
                        if ui.checkbox(&mut on, "logits").changed() {
                            self.inspector = if on { Some(PinFlow::Logits) } else { None };
                        }
                        if let Some(flow) = self.inspector {
                            ui.label(
                                egui::RichText::new(format!("inspecteur : {}", flow.label()))
                                    .small()
                                    .color(egui::Color32::from_rgb(0x40, 0x70, 0xff)),
                            );
                            if ui.button("fermer").clicked() {
                                self.inspector = None;
                            }
                        }
                        ui.label(
                            egui::RichText::new(
                                "Ctrl+Z = annuler · case du nœud ou clic droit = activer/désactiver · pin « inspecter » = inspecteur de flux",
                            )
                            .small()
                            .color(egui::Color32::GRAY),
                        );
                    });
                    ui.separator();
                    let ctrl_z = ui.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Z));
                    let backend = self.backend;
                    let digits_in_pile = self.digits_in_pile();
                    let inspector = &mut self.inspector;
                    let img = self.debug_img.as_ref();
                    let feats = self.debug_feats.as_deref();
                    let PipelineUi {
                        state,
                        snarl,
                        model_label,
                    } = &mut self.pipeline;
                    let model_label = model_label.clone();
                    SnarlWidget::new().show(
                        snarl,
                        &mut WorkflowViewer {
                            state,
                            model_label: &model_label,
                            backend,
                            digits_in_pile,
                            inspector,
                            img,
                            feats,
                        },
                        ui,
                    );
                    if ctrl_z {
                        state.undo();
                    }
                    // Inspecteur de pin actif, sous le graphe : ouvert en cliquant
                    // sur un pin « inspecter », via la case « logits » ou le menu
                    // d'un nœud (heatmap logits, sous-étapes du rendu, courbes de
                    // features, comparatif N-best glouton/beam/final — notes vault
                    // 10.2 et 12).
                    if let Some(flow) = *inspector {
                        ui.separator();
                        let mut final_text = self.result.clone();
                        if !self.pending_text.is_empty() {
                            if !final_text.is_empty() {
                                final_text.push(' ');
                            }
                            final_text.push_str(&self.pending_text);
                        }
                        draw_pin_inspector(
                            ui,
                            flow,
                            self.render_trace.as_ref(),
                            self.debug_img.as_ref(),
                            self.debug_feats.as_deref(),
                            self.logits_view.as_ref(),
                            &final_text,
                            &self.strokes,
                            backend,
                            self.cfg.digits_threshold,
                            self.pipeline.state.is_enabled(Step::Digits),
                        );
                    }
                });
        }

        // Panneau du texte reconnu : redimensionnable (tirer la bordure du
        // haut), taille par défaut generous, texte en grand (28 pt).
        egui::Panel::bottom("result")
            .resizable(true)
            .default_size(200.0)
            .min_size(120.0)
            .max_size(500.0)
            .show(ui, |ui| {
                // En haut du panneau bas, à gauche : menu des modèles + indicateurs.
                self.model_selector_ui(ui);
                ui.separator();
                ui.horizontal(|ui| {
                    // En mode debug, le panneau est splitté : 4/5 à gauche pour
                    // la reconnaissance (texte + vérité terrain), 1/5 à droite
                    // pour le cadre debug (ce qui est envoyé au modèle).
                    let total_w = ui.available_width();
                    let debug_w = if self.debug {
                        (total_w / 5.0).max(140.0)
                    } else {
                        0.0
                    };
                    let sep = if self.debug { 8.0 } else { 0.0 };
                    let text_w = (total_w - debug_w - sep).max(50.0);
                    // 4/5 gauche : texte reconnu.
                    ui.allocate_ui(egui::vec2(text_w, ui.available_height()), |ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Texte reconnu").strong().size(17.0));
                            ui.label(
                                egui::RichText::new(format!("modèle : {}", self.model_desc))
                                    .small()
                                    .color(egui::Color32::GRAY),
                            );
                        });
                        // Vérité terrain pour l'export InkML : pré-remplie avec le
                        // texte reconnu, corrigible à la main avant export.
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("vérité terrain :")
                                    .small()
                                    .color(egui::Color32::GRAY),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.export_label)
                                    .desired_width(ui.available_width() - 16.0)
                                    .font(egui::TextStyle::Monospace),
                            );
                        });
                        egui::ScrollArea::vertical()
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if self.result.is_empty() && self.pending_text.is_empty() {
                                    ui.label(
                                        egui::RichText::new(
                                            "(écrivez dans la zone centrale : le texte reconnu s'affiche ici)",
                                        )
                                        .monospace()
                                        .size(26.0)
                                        .color(egui::Color32::GRAY),
                                    );
                                } else {
                                    // Texte finalisé, hypothèse de la fenêtre en cours en gris.
                                    ui.label(
                                        egui::RichText::new(&self.result).monospace().size(28.0),
                                    );
                                    if !self.pending_text.is_empty() {
                                        ui.label(
                                            egui::RichText::new(&self.pending_text)
                                                .monospace()
                                                .size(24.0)
                                                .color(egui::Color32::GRAY),
                                        );
                                    }
                                }
                            });
                        if self.debug {
                            ui.label(egui::RichText::new(&self.debug_info).monospace().small());
                        }
                    });
                    // 1/5 droite : cadre debug dans la fenêtre principale.
                    if self.debug {
                        ui.allocate_ui(egui::vec2(debug_w, ui.available_height()), |ui| {
                            egui::Frame::window(ui.style()).show(ui, |ui| {
                                draw_debug_view(
                                    ui,
                                    self.debug_feats.as_deref(),
                                    self.debug_img.as_ref(),
                                );
                            });
                        });
                    }
                });
            });

        egui::CentralPanel::default().show(ui, |ui| {
            let (response, painter) =
                ui.allocate_painter(ui.available_size(), egui::Sense::drag());

            // Fond blanc du papier.
            painter.rect_filled(response.rect, 0.0, egui::Color32::WHITE);

            // Rendu des strokes terminés.
            for stroke in &self.strokes {
                draw_stroke(&painter, stroke, response.rect);
            }
            if let Some(stroke) = &self.current {
                draw_stroke(&painter, stroke, response.rect);
            }

            // Capture du tracé (souris + touch) dans le canvas.
            let now = ui.input(|i| i.time);
            let rect = response.rect;

            // Mode debug : overlay des fenêtres glissantes tracées — boîte
            // englobante de chaque paquet de strokes en couleur, avec le texte
            // reconnu de la fenêtre à côté (diagnostic « tout fini par l ou m » :
            // fenêtre qui coupe un glyphe, beam instable, ou fusion qui écrase).
            if self.debug {
                const COLORS: [egui::Color32; 6] = [
                    egui::Color32::RED,
                    egui::Color32::GREEN,
                    egui::Color32::BLUE,
                    egui::Color32::YELLOW,
                    egui::Color32::from_rgb(255, 0, 255),
                    egui::Color32::from_rgb(0, 255, 255),
                ];
                for w in &self.wintrace.windows {
                    let s = w.stroke_range.0.min(self.strokes.len());
                    let e = w.stroke_range.1.min(self.strokes.len());
                    if e <= s {
                        continue;
                    }
                    if let Some((min_x, min_y, max_x, max_y)) =
                        ink::bounding_box(&self.strokes[s..e])
                    {
                        let wrect = egui::Rect::from_min_max(
                            egui::pos2(rect.min.x + min_x, rect.min.y + min_y),
                            egui::pos2(rect.min.x + max_x, rect.min.y + max_y),
                        );
                        let col = COLORS[w.window_index % COLORS.len()];
                        painter.rect_stroke(
                            wrect,
                            2.0,
                            egui::Stroke::new(1.5, col),
                            egui::StrokeKind::Inside,
                        );
                        painter.text(
                            wrect.left_top() + egui::vec2(0.0, -14.0),
                            egui::Align2::LEFT_TOP,
                            format!("win {}: {:?}", w.window_index, w.decoded),
                            egui::FontId::monospace(11.0),
                            col,
                        );
                    }
                }
            }

            self.handle_pointer_input(ui, rect, now);

            // Tracé au stylet lu directement via evdev (winit ne remonte pas
            // toujours le périphérique à egui).
            self.handle_tablet_events(ui.ctx(), rect, now);

            // Mode debug : remonte ce que egui reçoit comme entrée.
            if self.debug {
                self.debug_info = ui.input(|i| {
                    let evs: Vec<String> = i
                        .events
                        .iter()
                        .filter_map(|ev| match ev {
                            egui::Event::PointerButton { button, pressed, pos, .. } => Some(
                                format!(
                                    "button {:?} {} @ {:.0},{:.0}",
                                    button,
                                    if *pressed { "down" } else { "up" },
                                    pos.x,
                                    pos.y
                                ),
                            ),
                            egui::Event::Touch { phase, pos, force, .. } => Some(format!(
                                "touch {:?} @ {:.0},{:.0} force={:?}",
                                phase, pos.x, pos.y, force
                            )),
                            _ => None,
                        })
                        .collect();
                    format!(
                        "down={} pressed={} released={} any_touches={} pos={:?} mouse_down={} touch_active={} tablet_active={}\n{}",
                        i.pointer.any_down(),
                        i.pointer.any_pressed(),
                        i.pointer.any_released(),
                        i.any_touches(),
                        i.pointer.latest_pos(),
                        self.mouse_down,
                        self.touch_active,
                        self.tablet_active,
                        evs.join("\n")
                    )
                });
                self.debug_info
                    .push_str(&format!("\ntablet events: {}", self.tablet_count));
            }

            // Tant qu'un stroke est ouvert, on force le repaint : avec le
            // stylet lu en evdev, aucun événement winit n'arrive à egui,
            // donc egui ne repeint pas tout seul et la trace n'apparaîtrait
            // qu'à la fin du stroke.
            if self.current.is_some() {
                ui.ctx().request_repaint();
            }
        });

        // Fenêtre glissante : après une pause de tracé, on re-reconnaît les
        // strokes non finalisés (l'hypothèse se corrige en direct) ; après une
        // pause plus longue (ou si la fenêtre dépasse WINDOW_MAX_STROKES), on
        // fige la fenêtre dans le texte finalisé.
        let now = ui.ctx().input(|i| i.time);
        let pending = self.strokes.len().saturating_sub(self.finalized);
        if pending > 0 {
            let pause = now - self.last_draw_time;
            if pause > FINALIZE_PAUSE_SECS || pending > WINDOW_MAX_STROKES {
                // fige les plus vieux strokes pour ne garder que la fenêtre
                if pending > WINDOW_MAX_STROKES {
                    // Chevauchement fixe : 30 % de la fenêtre max (au moins 1
                    // stroke) restent dans la fenêtre suivante, pour ne pas
                    // couper un glyphe en deux au moment du figement.
                    let keep = wintrace::overlap_keep(WINDOW_MAX_STROKES);
                    let split = self.strokes.len() - keep;
                    let window: Vec<Stroke> = self.strokes[..split].to_vec();
                    let before = self.display_text();
                    if let Ok(text) = self.recognizer.recognize_strokes(&window) {
                        if !text.is_empty() {
                            // Fusion par plus long suffixe commun : le texte
                            // chevauché avec la fenêtre précédente n'est pas
                            // concaténé deux fois.
                            self.result = wintrace::merge_overlap(&self.result, &text);
                            let after = self.display_text();
                            self.push_window_trace((0, split), text, before, after);
                        }
                    }
                    self.finalized = split;
                } else {
                    self.finalize_window();
                }
            } else if pause > DEBOUNCE_SECS {
                self.recognize_window();
            }
            // On reprogramme un rafraîchissement pour surveiller la pause.
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }

        // Une étape a été basculée/annulée dans le graphe : on propage au
        // reconnaisseur et on re-reconnaît pour rafraîchir la trace.
        if self.pipeline.state.take_changed() {
            self.apply_pipeline_changes();
        }
    }
}

/// Contenu du cadre debug (1/5 en bas à droite du panneau résultat) : ce qui
/// est envoyé au modèle — la trajectoire rééchantillonnée (points px,py des
/// features `[1, T, 8]`, positions normalisées) pour un modèle online rten,
/// l'image rendue pour un backend image (CRNN / chiffres isolés).
fn draw_debug_view(ui: &mut egui::Ui, feats: Option<&[f32]>, img: Option<&egui::ColorImage>) {
    let f = ecriture_rs::ink::FEATURE_F;
    if let Some(feats) = feats {
        let t = feats.len() / f;
        ui.label(
            egui::RichText::new(format!("debug : trajectoire T={t} · entrée [1,{t},{f}]"))
                .small()
                .monospace(),
        );
        let avail = ui.available_size();
        let side = avail.x.min(avail.y).max(40.0);
        draw_traj_scatter(ui, feats, f, side);
        ui.label(
            egui::RichText::new(format!("{t} pas × {f} features (px,py,dx,dy,dt,p,cos,sin)"))
                .small(),
        );
    } else if let Some(ci) = img {
        ui.label(
            egui::RichText::new(format!("debug : image modèle {}x{}", ci.width(), ci.height()))
                .small()
                .monospace(),
        );
        let tex = ui
            .ctx()
            .load_texture("debug_input", ci.clone(), egui::TextureOptions::NEAREST);
        let avail = ui.available_size();
        ui.add(egui::Image::new(&tex).max_size(avail));
    } else {
        ui.label(
            egui::RichText::new("debug : tracez d'abord — ce que le modèle recevra s'affiche ici")
                .small()
                .color(egui::Color32::GRAY),
        );
    }
}

/// Panneau de l'inspecteur de logits (note vault 10.2) : heatmap T×C + chemin
/// argmax, flags diagnostiques CTC, comparatif glouton vs N-best du beam vs
/// texte final (après rescoring lexique).
fn draw_logits_inspector(ui: &mut egui::Ui, view: Option<&LogitsView>, final_text: &str) {
    match view {
        None => {
            ui.label(
                egui::RichText::new(
                    "inspecteur de logits : pas encore de logits — tracez puis reconnaissez",
                )
                .small()
                .color(egui::Color32::GRAY),
            );
        }
        Some(v) => {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .max_height(340.0)
                .show(ui, |ui| {
                    draw_logits_heatmap(ui, v);
                    ui.separator();
                    draw_logit_flags(ui, v);
                    ui.separator();
                    draw_nbest_compare(ui, v, final_text);
                });
        }
    }
}

/// Heatmap des logits `[T, C]` : une cellule par (pas de temps, classe),
/// échelle de couleur globale (min..max), ligne du blank en gris, chemin
/// argmax en points blancs, cellules en hésitation encadrées en rouge.
/// Au survol : tooltip t/c/logit + top-k du pas de temps.
fn draw_logits_heatmap(ui: &mut egui::Ui, v: &LogitsView) {
    let blank_ch = v.charset.get(v.blank_id).copied().unwrap_or('\u{0}');
    let blank_desc = if blank_ch == '\u{0}' {
        format!("#{}", v.blank_id)
    } else {
        format!("#{} '{blank_ch}'", v.blank_id)
    };
    ui.label(
        egui::RichText::new(format!(
            "logits [{}×{}] · blank={} · glouton : \"{}\"",
            v.t, v.c, blank_desc, v.greedy_text
        ))
        .small()
        .monospace(),
    );
    let (lo, hi) = v
        .logits
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let span = (hi - lo).max(1e-6);
    let w = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 200.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, egui::Color32::BLACK);
    let cell_w = rect.width() / v.t.max(1) as f32;
    let cell_h = rect.height() / v.c.max(1) as f32;
    for t in 0..v.t {
        for c in 0..v.c {
            let x = (v.logits[t * v.c + c] - lo) / span;
            let color = if c == v.blank_id {
                egui::Color32::from_gray((40.0 + 160.0 * x) as u8)
            } else {
                // jet simplifié : froid (bleu) -> chaud (rouge)
                egui::Color32::from_rgb(
                    (x * 255.0) as u8,
                    ((1.0 - (x - 0.5).abs() * 2.0).max(0.0) * 200.0) as u8,
                    ((1.0 - x) * 255.0) as u8,
                )
            };
            painter.rect_filled(
                egui::Rect::from_min_size(
                    rect.min + egui::vec2(t as f32 * cell_w, c as f32 * cell_h),
                    egui::vec2(cell_w + 0.5, cell_h + 0.5),
                ),
                0.0,
                color,
            );
        }
    }
    // Chemin argmax (ce que voit le glouton) : un point blanc par pas de temps.
    for (t, &c) in v.argmax_path.iter().enumerate() {
        let p = rect.min + egui::vec2((t as f32 + 0.5) * cell_w, (c as f32 + 0.5) * cell_h);
        painter.circle_filled(p, (cell_w.min(cell_h) * 0.5).max(1.0), egui::Color32::WHITE);
    }
    // Hésitations top-1/top-2 : cellule encadrée en rouge.
    for f in &v.flags {
        if let logview::LogitFlag::Hesitation { t, a, .. } = f {
            let cell = egui::Rect::from_min_size(
                rect.min + egui::vec2(*t as f32 * cell_w, *a as f32 * cell_h),
                egui::vec2(cell_w, cell_h),
            );
            painter.rect_stroke(
                cell,
                0.0,
                egui::Stroke::new(1.0, egui::Color32::RED),
                egui::StrokeKind::Inside,
            );
        }
    }
    // Au survol : t, c, logit et top-k du pas de temps.
    if let Some(pos) = resp.hover_pos() {
        let t = (((pos.x - rect.left()) / cell_w).floor() as i32).clamp(0, v.t as i32 - 1) as usize;
        let c = (((pos.y - rect.top()) / cell_h).floor() as i32).clamp(0, v.c as i32 - 1) as usize;
        let logit = v.logits[t * v.c + c];
        let ch = v
            .charset
            .get(c)
            .map(|x| x.to_string())
            .unwrap_or_else(|| format!("#{c}"));
        resp.on_hover_ui_at_pointer(|ui| {
            ui.label(format!("t={t} · c={c} ({ch}) · logit={logit:.2}"));
            for (cid, l) in &v.topk[t] {
                let cc = v
                    .charset
                    .get(*cid)
                    .map(|x| x.to_string())
                    .unwrap_or_else(|| format!("#{cid}"));
                ui.label(format!("  {cc}: {l:.2}"));
            }
        });
    }
}

/// Flags diagnostiques CTC (hésitations, dédoublons, plages sans blank, beam
/// vs glouton) avec leurs compteurs exacts.
fn draw_logit_flags(ui: &mut egui::Ui, v: &LogitsView) {
    ui.label(
        egui::RichText::new(format!(
            "diagnostic CTC : {} hésitation(s) · {} dédoublonné(s) · {} plage(s) sans blank (top-3)",
            v.n_hesitation, v.n_dedup, v.n_blank_cold
        ))
        .small()
        .strong(),
    );
    for f in v.flags.iter().take(12) {
        let (txt, color) = match f {
            logview::LogitFlag::Hesitation { .. } => {
                (f.describe(&v.charset), egui::Color32::from_rgb(255, 120, 40))
            }
            logview::LogitFlag::Dedup { .. } => (f.describe(&v.charset), egui::Color32::YELLOW),
            logview::LogitFlag::BlankCold { .. } => {
                (f.describe(&v.charset), egui::Color32::LIGHT_BLUE)
            }
            logview::LogitFlag::BeamRecovered { .. } => {
                (f.describe(&v.charset), egui::Color32::LIGHT_GREEN)
            }
        };
        ui.label(egui::RichText::new(txt).small().monospace().color(color));
    }
    if v.flags.len() > 12 {
        ui.label(
            egui::RichText::new(format!("… et {} autre(s)", v.flags.len() - 12))
                .small()
                .color(egui::Color32::GRAY),
        );
    }
}

/// Deux lignes de diff préfixe/suffixe entre `a` (label_a) et `b` (label_b) :
/// préfixe/suffixe communs en couleur de texte, partie propre à `a` en rouge,
/// partie propre à `b` en vert.
fn draw_diff_pair(ui: &mut egui::Ui, label_a: &str, a: &str, label_b: &str, b: &str) {
    let text_col = ui.visuals().text_color();
    let mono = |color: egui::Color32| egui::TextFormat {
        font_id: egui::FontId::monospace(11.0),
        color,
        ..Default::default()
    };
    let (pre, ga, gb, suf) = logview::char_diff(a, b);
    let mut job_a = egui::text::LayoutJob::default();
    job_a.append(&format!("{label_a} \""), 0.0, mono(text_col));
    job_a.append(&pre, 0.0, mono(text_col));
    if !ga.is_empty() {
        job_a.append(&ga, 0.0, mono(egui::Color32::RED));
    }
    job_a.append(&suf, 0.0, mono(text_col));
    job_a.append("\"", 0.0, mono(text_col));
    ui.label(job_a);
    let mut job_b = egui::text::LayoutJob::default();
    job_b.append(&format!("{label_b} \""), 0.0, mono(text_col));
    job_b.append(&pre, 0.0, mono(text_col));
    if !gb.is_empty() {
        job_b.append(&gb, 0.0, mono(egui::Color32::GREEN));
    }
    job_b.append(&suf, 0.0, mono(text_col));
    job_b.append("\"", 0.0, mono(text_col));
    ui.label(job_b);
}

/// Comparatif **glouton vs N-best du beam vs final** : pour chaque hypothèse,
/// diff préfixe/suffixe avec le glouton (rouge = présent dans le glouton mais
/// pas dans l'hypothèse, vert = ajouté par l'hypothèse), puis le texte final
/// (après rescoring lexique) diffé contre le top-1 du beam.
fn draw_nbest_compare(ui: &mut egui::Ui, v: &LogitsView, final_text: &str) {
    ui.label(
        egui::RichText::new(format!(
            "glouton ({} car.) : \"{}\"",
            v.greedy_text.chars().count(),
            v.greedy_text
        ))
        .small()
        .monospace(),
    );
    if !v.nbest.is_empty() {
        for (i, (txt, score)) in v.nbest.iter().take(8).enumerate() {
            ui.label(
                egui::RichText::new(format!(
                    "#{} · score CTC {:+.2} · {} car.",
                    i + 1,
                    score,
                    txt.chars().count()
                ))
                .small()
                .monospace(),
            );
            draw_diff_pair(ui, "glouton", &v.greedy_text, "hyp.  ", txt);
        }
    } else {
        ui.label(
            egui::RichText::new("pas de N-best (beam = 1 ?)")
                .small()
                .color(egui::Color32::GRAY),
        );
    }
    // Texte final (après rescoring lexique) vs top-1 du beam (ou glouton).
    if !final_text.is_empty() {
        ui.separator();
        let base = v
            .nbest
            .first()
            .map(|(s, _)| s.as_str())
            .unwrap_or(&v.greedy_text);
        ui.label(
            egui::RichText::new(format!(
                "final après lexique ({} car.) : \"{final_text}\"",
                final_text.chars().count()
            ))
            .small()
            .strong(),
        );
        draw_diff_pair(ui, "beam top-1", base, "final    ", final_text);
    }
}

/// Panneau de l'**inspecteur de pin** actif (clic sur un pin « inspecter » du
/// graphe workflow, case « logits » ou menu d'un nœud) : sous-étapes du
/// prétraitement (image : miniatures + histogrammes ; online : courbes des
/// features [T,8]), heatmap des logits, comparatif N-best glouton/beam/final,
/// branche chiffres LR 28×28. Notes vault 10.2 et 12.
#[allow(clippy::too_many_arguments)]
fn draw_pin_inspector(
    ui: &mut egui::Ui,
    flow: PinFlow,
    trace: Option<&RenderTrace>,
    img: Option<&egui::ColorImage>,
    feats: Option<&[f32]>,
    logits: Option<&LogitsView>,
    final_text: &str,
    strokes: &[Stroke],
    backend: BackendKind,
    digits_threshold: f32,
    digits_on: bool,
) {
    ui.label(egui::RichText::new(flow.label()).strong().size(14.0));
    match flow {
        PinFlow::Preproc if backend == BackendKind::Online => draw_feats_inspector(ui, feats),
        PinFlow::Preproc => draw_render_trace_inspector(ui, trace, img),
        PinFlow::Logits => draw_logits_inspector(ui, logits, final_text),
        PinFlow::Nbest => draw_nbest_full(ui, logits, final_text),
        PinFlow::Digits => draw_digits_inspector(ui, strokes, digits_threshold, digits_on),
    }
}

/// Inspecteur du pin de prétraitement, backend **image** : les sous-étapes du
/// bloc « Rendu image » (rendu brut → resize → normalisation), chacune avec sa
/// miniature et son histogramme de niveaux de gris. Si le reconnaisseur
/// n'expose pas de trace (reconnaissance directe sur image), repli sur
/// l'image envoyée au modèle.
fn draw_render_trace_inspector(
    ui: &mut egui::Ui,
    trace: Option<&RenderTrace>,
    img: Option<&egui::ColorImage>,
) {
    let Some(tr) = trace else {
        // Repli : miniature + histogramme de l'image envoyée au modèle.
        match img {
            Some(ci) => {
                ui.label(
                    egui::RichText::new("image envoyée au modèle (pas de trace détaillée)")
                        .small()
                        .monospace(),
                );
                let tex = ui
                    .ctx()
                    .load_texture("wf_preproc_fallback", ci.clone(), egui::TextureOptions::NEAREST);
                ui.add(egui::Image::new(&tex).max_size(egui::vec2(240.0, 72.0)));
                draw_histogram(ui, &pintrace::histogram(ci.as_raw()), ui.available_width(), 48.0);
            }
            None => {
                ui.label(
                    egui::RichText::new(
                        "pas encore d'image — tracez puis reconnaissez (backend image)",
                    )
                    .small()
                    .color(egui::Color32::GRAY),
                );
            }
        }
        return;
    };
    ui.label(
        egui::RichText::new(format!(
            "sous-étapes du rendu image : {} étape(s)",
            tr.steps.len()
        ))
        .small()
        .strong(),
    );
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .max_height(430.0)
        .show(ui, |ui| {
            for (i, s) in tr.steps.iter().enumerate() {
                ui.label(
                    egui::RichText::new(format!("{}. {}", i + 1, s.name))
                        .small()
                        .strong(),
                );
                ui.label(
                    egui::RichText::new(&s.detail)
                        .small()
                        .monospace()
                        .color(egui::Color32::GRAY),
                );
                if let Some(g) = &s.image {
                    let ci = egui::ColorImage::from_gray(
                        [g.width() as usize, g.height() as usize],
                        g.as_raw(),
                    );
                    let tex = ui.ctx().load_texture(
                        format!("wf_step_{i}"),
                        ci,
                        egui::TextureOptions::NEAREST,
                    );
                    ui.add(egui::Image::new(&tex).max_size(egui::vec2(240.0, 72.0)));
                    draw_histogram(ui, &s.hist, ui.available_width().max(120.0), 48.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "{}×{} px · encre (gris < 128) : {:.1} %",
                            g.width(),
                            g.height(),
                            s.ink_ratio() * 100.0
                        ))
                        .small()
                        .monospace()
                        .color(egui::Color32::GRAY),
                    );
                }
                ui.separator();
            }
        });
}

/// Histogramme 256 niveaux de gris (barres bleues sur fond sombre), alloué
/// dans un rectangle de `w`×`h`.
fn draw_histogram(ui: &mut egui::Ui, hist: &[u32; 256], w: f32, h: f32) {
    let (rect, _resp) = ui.allocate_exact_size(
        egui::vec2(w.max(40.0), h.max(10.0)),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
    let max = *hist.iter().max().unwrap_or(&1) as f32;
    let bw = rect.width() / 256.0;
    let bar = egui::Color32::from_rgb(90, 140, 255);
    for (i, &n) in hist.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let bh = (n as f32 / max) * rect.height();
        painter.rect_filled(
            egui::Rect::from_min_size(
                rect.min + egui::vec2(i as f32 * bw, rect.bottom() - bh),
                egui::vec2(bw + 0.5, bh),
            ),
            0.0,
            bar,
        );
    }
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color),
        egui::StrokeKind::Inside,
    );
}

/// Inspecteur du pin de prétraitement, backend **online** : courbes des 8
/// features de trajectoire `[T, 8]` en fonction du pas de temps, stats
/// min/max par feature, et nuage de la trajectoire (px, py).
fn draw_feats_inspector(ui: &mut egui::Ui, feats: Option<&[f32]>) {
    let Some(f) = feats else {
        ui.label(
            egui::RichText::new(
                "pas encore de features — tracez puis reconnaissez (backend online rten)",
            )
            .small()
            .color(egui::Color32::GRAY),
        );
        return;
    };
    let v = FeatsView::new(f, ink::FEATURE_F);
    ui.label(
        egui::RichText::new(format!(
            "features [1, {}, {}] · {} pas de temps · {} strokes",
            v.t,
            v.f,
            v.t,
            v.t / 32.max(1) // approximation : t_per_stroke = 32 (voir online.rs)
        ))
        .small()
        .monospace(),
    );
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .max_height(430.0)
        .show(ui, |ui| {
            draw_feats_plot(ui, f, ink::FEATURE_F, ui.available_width().max(200.0), 180.0, true);
            ui.separator();
            ui.horizontal(|ui| {
                for fi in 0..v.f {
                    let (lo, hi) = v.minmax(fi);
                    let name = pintrace::FEATURE_NAMES.get(fi).copied().unwrap_or("?");
                    ui.label(
                        egui::RichText::new(format!("{name} [{lo:.2}, {hi:.2}]"))
                            .small()
                            .monospace(),
                    );
                }
            });
            ui.separator();
            ui.label(egui::RichText::new("trajectoire (px, py) :").small().strong());
            draw_traj_scatter(ui, f, ink::FEATURE_F, 140.0);
        });
}

/// Courbes des `f` features de trajectoire en fonction du pas de temps `t`
/// (une polyligne par feature, couleurs fixes), avec légende si `legend`.
/// Au survol : valeurs des features au pas de temps pointé.
fn draw_feats_plot(ui: &mut egui::Ui, feats: &[f32], f: usize, w: f32, h: f32, legend: bool) {
    const COLORS: [egui::Color32; 8] = [
        egui::Color32::from_rgb(255, 90, 90),   // px
        egui::Color32::from_rgb(255, 170, 60),  // py
        egui::Color32::from_rgb(230, 230, 90),  // dx
        egui::Color32::from_rgb(90, 220, 90),   // dy
        egui::Color32::from_rgb(90, 220, 220),  // dt
        egui::Color32::from_rgb(90, 130, 255),  // p
        egui::Color32::from_rgb(190, 110, 255), // cos
        egui::Color32::from_rgb(255, 120, 200), // sin
    ];
    let v = FeatsView::new(feats, f);
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(w.max(60.0), h.max(24.0)),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color),
        egui::StrokeKind::Inside,
    );
    if v.t >= 2 {
        for fi in 0..v.f.min(8) {
            let (lo, hi) = v.minmax(fi);
            let span = (hi - lo).max(1e-6);
            let pts: Vec<egui::Pos2> = v
                .series(fi)
                .iter()
                .enumerate()
                .map(|(t, &val)| {
                    egui::pos2(
                        rect.left() + (t as f32 / (v.t - 1) as f32) * rect.width(),
                        rect.bottom() - ((val - lo) / span) * rect.height(),
                    )
                })
                .collect();
            painter.add(egui::Shape::line(pts, egui::Stroke::new(1.2, COLORS[fi])));
        }
        // Au survol : pas de temps + valeurs des features.
        if let Some(pos) = resp.hover_pos() {
            let t = (((pos.x - rect.left()) / rect.width() * (v.t - 1) as f32).round() as i32)
                .clamp(0, v.t as i32 - 1) as usize;
            resp.on_hover_ui_at_pointer(|ui| {
                ui.label(format!("t={t}"));
                for fi in 0..v.f.min(8) {
                    let val = feats[t * v.f + fi];
                    let name = pintrace::FEATURE_NAMES.get(fi).copied().unwrap_or("?");
                    ui.label(
                        egui::RichText::new(format!("  {name} = {val:.3}"))
                            .small()
                            .monospace()
                            .color(COLORS[fi.min(7)]),
                    );
                }
            });
        }
    }
    if legend {
        ui.horizontal(|ui| {
            for fi in 0..v.f.min(8) {
                let name = pintrace::FEATURE_NAMES.get(fi).copied().unwrap_or("?");
                ui.label(egui::RichText::new(name).small().monospace().color(COLORS[fi]));
            }
        });
    }
}

/// Nuage de la trajectoire (features px, py ∈ [-1, 1]) dans un carré de
/// `side` px (y vers le haut).
fn draw_traj_scatter(ui: &mut egui::Ui, feats: &[f32], f: usize, side: f32) {
    let (rect, _resp) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color),
        egui::StrokeKind::Inside,
    );
    let pts: Vec<egui::Pos2> = feats
        .chunks_exact(f.max(1))
        .map(|c| {
            egui::pos2(
                rect.left() + (c[0] + 1.0) / 2.0 * rect.width(),
                rect.bottom() - (c[1] + 1.0) / 2.0 * rect.height(),
            )
        })
        .collect();
    if pts.len() >= 2 {
        painter.add(egui::Shape::line(
            pts,
            egui::Stroke::new(1.5, ui.visuals().strong_text_color()),
        ));
    }
}

/// Inspecteur de la branche chiffres LR : miniature du rendu 28×28 envoyé au
/// classifieur (calculé ici depuis les strokes courants), seuil et état.
fn draw_digits_inspector(ui: &mut egui::Ui, strokes: &[Stroke], threshold: f32, digits_on: bool) {
    ui.label(
        egui::RichText::new(format!(
            "classifieur LR softmax MNIST (embarqué) · seuil {threshold:.2} · {}",
            if digits_on { "actif" } else { "désactivé" }
        ))
        .small()
        .monospace(),
    );
    if strokes.is_empty() {
        ui.label(
            egui::RichText::new("tracez un glyphe isolé pour voir le rendu 28×28")
                .small()
                .color(egui::Color32::GRAY),
        );
        return;
    }
    let img28 = ecriture_rs::digits::render_strokes_28(strokes);
    let ci = egui::ColorImage::from_gray([28, 28], img28.as_raw());
    let tex = ui
        .ctx()
        .load_texture("wf_digits28", ci, egui::TextureOptions::NEAREST);
    ui.add(egui::Image::new(&tex).fit_to_exact_size(egui::vec2(112.0, 112.0)));
    ui.label(
        egui::RichText::new("rendu 28×28 envoyé au LR (affiché ×4, pixels nets)")
            .small()
            .color(egui::Color32::GRAY),
    );
}

/// Inspecteur du pin « N-best » : comparatif glouton / beam / final avec diff
/// (réutilise l'inspecteur de logits quand il y a des logits).
fn draw_nbest_full(ui: &mut egui::Ui, logits: Option<&LogitsView>, final_text: &str) {
    match logits {
        None => {
            ui.label(
                egui::RichText::new(
                    "pas encore de N-best — tracez puis reconnaissez (backend ligne)",
                )
                .small()
                .color(egui::Color32::GRAY),
            );
            if !final_text.is_empty() {
                ui.label(
                    egui::RichText::new(format!("texte final : \"{final_text}\""))
                        .small()
                        .monospace(),
                );
            }
        }
        Some(v) => {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .max_height(430.0)
                .show(ui, |ui| {
                    draw_nbest_compare(ui, v, final_text);
                    draw_beam_trace(ui, v);
                });
        }
    }
}

/// Trace pas à pas du beam CTC (journalisation du décodage, mode debug) :
/// pour chaque pas de temps échantillonné, le top-3 des hypothèses courantes
/// du beam avec leur score (log-prob CTC) — permet de voir si le top-1 oscille
/// entre « l » et « m » selon les fenêtres.
fn draw_beam_trace(ui: &mut egui::Ui, v: &LogitsView) {
    if v.beam_trace.is_empty() {
        return;
    }
    ui.separator();
    ui.label(
        egui::RichText::new(format!(
            "beam pas à pas ({} pas échantillonnés, top-3) :",
            v.beam_trace.len()
        ))
        .small()
        .monospace(),
    );
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .max_height(180.0)
        .show(ui, |ui| {
            for step in &v.beam_trace {
                let hyps: Vec<String> = step
                    .topk
                    .iter()
                    .take(3)
                    .map(|b| format!("{:?} ({:.2})", b.text, b.score))
                    .collect();
                ui.label(
                    egui::RichText::new(format!("t={:>3}  {}", step.t, hyps.join("  ")))
                        .small()
                        .monospace(),
                );
            }
        });
}

/// Rejoue un fichier d'input enregistré avec --record-input dans un
/// `egui::Context` headless (sans fenêtre) : chaque ligne `Frame` est passée
/// à `ctx.run_ui`, chaque ligne `Tablet` est envoyée dans le channel evdev de
/// l'app puis consommée par une frame. Retourne l'app résultante et le nombre
/// de frames rejouées (pour les assertions des tests).
fn replay_file(path: &str, cfg: &Config) -> anyhow::Result<(InkApp, u64)> {
    use std::io::{BufRead, BufReader};
    let file = std::fs::File::open(path).with_context(|| format!("ouverture de {path}"))?;
    let src = initial_source(cfg);
    let (tx, rx) = channel();
    let mut app = InkApp::with_tablet_rx(
        Box::new(MockRecognizer),
        format!("replay {path} (reconnaissance simulée)"),
        model_choices(&src),
        0,
        cfg.clone(),
        DecodeOptions::default(),
        Some(rx),
    );
    let ctx = egui::Context::default();
    let mut last_time = 0.0f64;
    let mut last_screen: Option<egui::Rect> = None;
    let mut n_frames = 0u64;
    for (lineno, line) in BufReader::new(file).lines().enumerate() {
        let line = line.with_context(|| format!("lecture ligne {}", lineno + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: RecordedLine =
            serde_json::from_str(&line).with_context(|| format!("parse ligne {}", lineno + 1))?;
        match rec {
            RecordedLine::Frame(raw) => {
                if let Some(t) = raw.time {
                    last_time = t;
                }
                if raw.screen_rect.is_some() {
                    last_screen = raw.screen_rect;
                }
                let mut out = ctx.run_ui(raw, |ui| app.ui_inner(ui));
                out.textures_delta.clear();
                n_frames += 1;
            }
            RecordedLine::Tablet(evs) => {
                for ev in evs {
                    let _ = tx.send(ev);
                }
                // Frame "vide" (mêmes time/screen_rect) pour consommer le channel.
                let raw = egui::RawInput {
                    screen_rect: last_screen,
                    time: Some(last_time),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw, |ui| app.ui_inner(ui));
                out.textures_delta.clear();
                n_frames += 1;
            }
        }
    }
    Ok((app, n_frames))
}

/// --replay-input : rejoue un enregistrement et affiche le résumé des strokes.
fn run_replay(path: &str, cfg: &Config) -> anyhow::Result<()> {
    let (app, n_frames) = replay_file(path, cfg)?;
    println!("replay: {n_frames} frames depuis {path}");
    println!("strokes archivés: {}", app.strokes.len());
    for (i, s) in app.strokes.iter().enumerate() {
        println!("  stroke {i}: {} points", s.points.len());
    }
    if let Some(cur) = &app.current {
        println!("stroke en cours (non archivé): {} points", cur.points.len());
    }
    println!("result: {:?}", app.result);
    println!("pending: {:?}", app.pending_text);
    Ok(())
}

/// Exporte les strokes en InkML dans `dir` (créé si besoin), avec le label
/// (vérité terrain). Retourne le chemin du fichier écrit.
fn export_inkml_to(
    dir: &std::path::Path,
    strokes: &[Stroke],
    label: &str,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("ink-{}.inkml", utc_slug()));
    std::fs::write(&path, ink::strokes_to_inkml(strokes, label))?;
    Ok(path)
}

/// Slug UTC lisible : `2026-11-25-161530` (date civile depuis l'epoch Unix).
fn utc_slug() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // Date civile depuis le nombre de jours depuis l'epoch (H. Hinnant).
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    format!("{y:04}-{mo:02}-{d:02}-{h:02}{m:02}{s:02}")
}

fn draw_stroke(painter: &egui::Painter, stroke: &Stroke, rect: egui::Rect) {
    if stroke.points.len() < 2 {
        return;
    }
    let points: Vec<egui::Pos2> = stroke
        .points
        .iter()
        .map(|p| egui::pos2(rect.min.x + p.x, rect.min.y + p.y))
        .collect();
    painter.add(egui::Shape::line(
        points,
        egui::Stroke::new(2.5, egui::Color32::BLACK),
    ));
}

/// Configuration (args CLI).
#[derive(Clone)]
struct Config {
    /// Checkpoint .pth local ; vocab.json et config.json attendus à côté.
    pth: Option<String>,
    /// URL de base (hors HF) pour télécharger weights + syms.txt PyLaIA dans
    /// le cache local ~/.cache/ecriture-rs/pylaia-rimes/ (GitHub Release, S3...).
    weights_url: Option<String>,
    /// Dossier local contenant weights.ckpt/weights.safetensors + syms.txt.
    weights_dir: Option<String>,
    /// Dépôt Hugging Face téléchargé si --pth absent (modèle par défaut).
    repo: String,
    /// Modèle de trajectoires (online) au format .onnx, lu par rten (pur Rust).
    /// `recognize_strokes` passe alors par ce modèle ; l'image reste sur le CRNN.
    online_model: Option<String>,
    /// Charset (syms.txt, format PyLaIA) du modèle online ; défaut : syms.txt
    /// à côté du fichier .onnx.
    online_syms: Option<String>,
    /// Hauteur d'entrée du modèle (défaut: image_height du config.json, ou
    /// input_shape[1] pour un modèle doctR).
    input_h: Option<u32>,
    /// Largeur d'entrée fixe pour un modèle doctR (défaut: input_shape[2] = 128).
    input_w: Option<u32>,
    norm: Norm,
    /// Périphérique tablette forcé (ex. /dev/input/event9).
    tablet_device: Option<String>,
    /// Lexique de langue pour le rescoring N-best : None = lexique français
    /// embarqué, Some("none") = désactivé, Some(path) = fichier "1 mot/ligne".
    lexicon: Option<String>,
    /// Largeur du beam CTC.
    beam: usize,
    /// Nombre d'hypothèses N-best rescorées par le lexique.
    nbest: usize,
    /// Poids du lexique dans le rescoring (0 = désactivé).
    lm_weight: f64,
    /// Poids du LM de caractères en shallow fusion pendant le beam CTC
    /// (0 = désactivé). Le LM est construit depuis le lexique actif.
    char_lm_weight: f64,
    /// Enregistre tous les événements d'input (frames egui + tablette evdev)
    /// dans un fichier JSONL, rejouable avec --replay-input.
    record_input: Option<String>,
    /// Rejoue un fichier --record-input en mode headless (sans fenêtre) et
    /// affiche le résumé des strokes produits.
    replay_input: Option<String>,
    /// Classifieur de chiffres isolés (LR softmax MNIST) : Auto = poids
    /// embarqués, Off = désactivé, Path = poids custom (.f32 brut ou .json).
    digits: DigitsMode,
    /// Seuil de confiance softmax du classifieur de chiffres pour qu'un
    /// glyphe isolé soit reconnu comme chiffre (sinon repli sur le CRNN).
    digits_threshold: f32,
    /// Backend de rendu : wgpu (Vulkan, défaut) ou glow (OpenGL, recommandé
    /// sur les vieux iGPU Intel Haswell où le support Vulkan de Mesa est
    /// incomplet -> warning + risques de crash).
    renderer: RendererChoice,
    /// Segmente la ligne en mots (scale-space, inspiré de
    /// githubharald/WordDetector) et reconnaît chaque mot séparément.
    word_seg: bool,
    /// Fusion tardive des N-best des deux branches (image CRNN + trajectoires
    /// online rten) : `recognize_strokes` fusionne alors les deux N-best au
    /// lieu de ne garder que la branche online (voir src/fusion.rs).
    fusion: bool,
    /// Poids de la branche image dans la fusion tardive.
    fusion_img_weight: f64,
    /// Poids de la branche online dans la fusion tardive.
    fusion_online_weight: f64,
}

/// Source du classifieur de chiffres isolés (régression logistique MNIST).
#[derive(Clone, Debug, PartialEq)]
enum DigitsMode {
    /// Poids embarqués dans le binaire (assets/digits-lr.f32).
    Auto,
    /// Classifieur désactivé (--digits off) : que le CRNN.
    Off,
    /// Poids chargés depuis un fichier (.f32 brut 31400 octets ou .json).
    Path(String),
}

/// Backend de rendu egui/eframe choisi en CLI.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RendererChoice {
    Wgpu,
    Glow,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            pth: None,
            weights_url: None,
            weights_dir: None,
            repo: "Sachin-0001/crnn-iam-handwriting".to_string(),
            online_model: None,
            online_syms: None,
            input_h: None,
            input_w: None,
            norm: Norm::NegOneOne,
            tablet_device: None,
            lexicon: None,
            beam: 16,
            nbest: 8,
            lm_weight: 2.0,
            char_lm_weight: 0.4,
            record_input: None,
            replay_input: None,
            digits: DigitsMode::Auto,
            digits_threshold: 0.85,
            renderer: RendererChoice::Wgpu,
            word_seg: false,
            fusion: false,
            fusion_img_weight: 1.0,
            fusion_online_weight: 1.0,
        }
    }
}

/// Source d'un modèle : dépôt Hugging Face, checkpoint local, ou URL de poids
/// custom. Détermine le modèle au démarrage (CLI) et alimente le menu déroulant
/// de l'UI pour basculer de modèle une fois l'application lancée.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ModelSource {
    /// Dépôt Hugging Face, téléchargé dans le cache HF.
    Repo(String),
    /// Checkpoint local ; le backend est détecté depuis les fichiers à côté
    /// (syms.txt -> PyLaIA, arch/vocab dans config.json -> doctR, sinon Sachin).
    Local(PathBuf),
    /// URL de base pour télécharger weights + syms.txt PyLaIA dans le cache local.
    Url(String),
    /// Classifieur de chiffres isolés 0-9 (LR softmax MNIST embarqué,
    /// src/digits.rs) : reconnaît un glyphe unique, pas une ligne de texte.
    Digits,
    /// Modèle de trajectoires online (rten, .onnx) SEUL : reconnaissance de
    /// strokes par le modèle de trajectoires, sans CRNN image (fallback = mock).
    Online,
}

impl ModelSource {
    /// Libellé affiché dans le menu déroulant de l'UI.
    fn label(&self) -> String {
        match self {
            ModelSource::Repo(r) => {
                if r.contains("pylaia-rimes") {
                    format!("{r} · PyLaIA · français (RIMES)")
                } else if r.contains("french") {
                    format!("{r} · doctR · français")
                } else if r.contains("iam") {
                    format!("{r} · CRNN · anglais (IAM)")
                } else {
                    r.clone()
                }
            }
            ModelSource::Local(p) => {
                let pylaia = p
                    .parent()
                    .map(|d| d.join("syms.txt").exists())
                    .unwrap_or(false);
                if pylaia {
                    format!("local {} · PyLaIA · français", p.display())
                } else {
                    format!("local {}", p.display())
                }
            }
            ModelSource::Url(u) => format!("poids distants {u} · PyLaIA · français"),
            ModelSource::Digits => "chiffres isolés 0-9 · LR softmax MNIST (embarqué)".to_string(),
            ModelSource::Online => "online rten · trajectoires [1,T,8] (français)".to_string(),
        }
    }

    /// Libellé affiché dans le menu déroulant de l'UI : les entrées CRNN sont
    /// des modèles IMAGE, utilisés comme repli derrière le modèle de trajectoires
    /// (online rten) qui fait la reconnaissance de strokes.
    fn menu_label(&self) -> String {
        match self {
            ModelSource::Digits | ModelSource::Online => self.label(),
            _ => format!("image · {}", self.label()),
        }
    }
}

/// Source initiale du modèle, déduite de la configuration CLI.
fn initial_source(cfg: &Config) -> ModelSource {
    if let Some(p) = &cfg.pth {
        ModelSource::Local(PathBuf::from(p))
    } else if let Some(u) = &cfg.weights_url {
        ModelSource::Url(u.clone())
    } else if let Some(d) = &cfg.weights_dir {
        let d = PathBuf::from(d);
        let w = ["weights.safetensors", "weights.ckpt", "weights.pth"]
            .iter()
            .map(|w| d.join(w))
            .find(|p| p.exists())
            .unwrap_or_else(|| d.join("weights.ckpt"));
        ModelSource::Local(w)
    } else if let Some((w, _syms)) = model::find_local_pylaia() {
        eprintln!("poids PyLaIA trouvés localement : {}", w.display());
        ModelSource::Local(w)
    } else {
        ModelSource::Repo(cfg.repo.clone())
    }
}

/// Modèles proposés dans le menu de l'UI : le modèle online rten (entrée
/// principale, reconnaissance de trajectoires), les 3 dépôts CRNN image
/// (repli), les chiffres isolés, plus la source initiale (locale) en tête si
/// elle n'en fait pas déjà partie.
fn model_choices(initial: &ModelSource) -> Vec<ModelSource> {
    let mut v = vec![
        ModelSource::Online,
        ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".to_string()),
        ModelSource::Repo("Teklia/pylaia-rimes".to_string()),
        ModelSource::Repo("Felix92/doctr-torch-crnn-mobilenet-v3-large-french".to_string()),
        ModelSource::Digits,
    ];
    if !v.contains(initial) {
        v.insert(0, initial.clone());
    }
    v
}

/// Résout les fichiers du modèle pour une source puis construit le
/// reconnaisseur CRNN (backend détecté depuis les fichiers à côté).
/// Retourne le reconnaisseur + une description affichable dans l'UI.
fn try_build_recognizer(
    src: &ModelSource,
    cfg: &Config,
    opts: DecodeOptions,
    device: &candle_core::Device,
) -> anyhow::Result<(CrnnRecognizer, String)> {
    // Priorité de résolution d'une source : local > URL (téléchargée dans le
    // cache local) > dépôt HF. Pour PyLaIA, "vocab_json"/"config_json"
    // pointent vers syms.txt (la détection du backend se fait via syms.txt).
    let (pth, vocab_json, config_json): (PathBuf, PathBuf, PathBuf) = match src {
        ModelSource::Local(p) => {
            let dir = p.parent().map(|d| d.to_path_buf()).unwrap_or_default();
            (p.clone(), dir.join("vocab.json"), dir.join("config.json"))
        }
        ModelSource::Url(base) => {
            let dir = model::cache_dir().join("pylaia-rimes");
            let paths = model::download_weights_from_url(
                base,
                &dir,
                &["weights.safetensors", "weights.ckpt", "syms.txt"],
            )
            .with_context(|| format!("téléchargement des poids depuis {base}"))?;
            let syms = dir.join("syms.txt");
            let weights = paths
                .iter()
                .find(|p| p.file_name().map(|n| n == "weights.safetensors").unwrap_or(false))
                .or_else(|| {
                    paths
                        .iter()
                        .find(|p| p.file_name().map(|n| n == "weights.ckpt").unwrap_or(false))
                })
                .cloned();
            match weights {
                Some(w) if syms.exists() => (w, syms.clone(), syms),
                _ => anyhow::bail!("{base} : fichiers téléchargés incomplets (weights + syms.txt)"),
            }
        }
        ModelSource::Repo(repo) => model::download_model_files(repo)
            .with_context(|| format!("téléchargement HF du dépôt {repo}"))?,
        // Le backend chiffres isolés n'a pas de checkpoint : géré directement
        // par build_recognizer (DigitRecognizer).
        ModelSource::Digits => anyhow::bail!("source Digits sans checkpoint (voir build_recognizer)"),
        // Le modèle online seul est géré directement par build_recognizer.
        ModelSource::Online => anyhow::bail!("source Online sans CRNN (voir build_recognizer)"),
    };
    let config_text = std::fs::read_to_string(&config_json).unwrap_or_default();
    let mconfig: model::ModelConfig = serde_json::from_str(&config_text).unwrap_or_default();
    // Backend PyLaIA si syms.txt est à côté du checkpoint (ex. Teklia/pylaia-rimes).
    let pylaia_syms = pth
        .parent()
        .map(|d| d.join("syms.txt"))
        .filter(|p| p.exists());
    // Hauteur d'entrée : --input-h > 128 (PyLaIA) > image_height (Sachin) > input_shape[1] (doctr).
    let input_h = cfg.input_h.unwrap_or_else(|| {
        if pylaia_syms.is_some() {
            128
        } else {
            mconfig
                .image_height
                .or_else(|| mconfig.input_shape.as_ref().and_then(|s| s.get(1).copied().map(|v| v as u32)))
                .unwrap_or(32)
        }
    });
    // Largeur fixe pour doctR (Sachin garde le ratio, pas de largeur fixe).
    let input_w = cfg.input_w.unwrap_or_else(|| {
        mconfig
            .input_shape
            .as_ref()
            .and_then(|s| s.get(2).copied().map(|v| v as u32))
            .unwrap_or(128)
    });
    let backend = if pylaia_syms.is_some() {
        "pylaia"
    } else if mconfig.is_doctr() {
        "doctr"
    } else {
        "sachin"
    };
    let built: anyhow::Result<CrnnRecognizer> = if let Some(syms) = &pylaia_syms {
        CrnnRecognizer::with_pylaia(&pth, syms, input_h, opts, device)
    } else if mconfig.is_doctr() {
        let dcfg: doctr::DoctrConfig = serde_json::from_str(&config_text)
            .context("config.json doctR invalide")?;
        CrnnRecognizer::with_doctr(&pth, &dcfg, 128, input_h, input_w, opts, device)
    } else {
        CrnnRecognizer::with_options(
            &pth,
            &vocab_json,
            mconfig.num_classes.unwrap_or(80),
            mconfig.hidden_size.unwrap_or(256),
            input_h,
            cfg.norm,
            opts,
            device,
        )
    };
    // Les constructeurs (with_pylaia/with_doctr/with_options) ajoutent déjà
    // un contexte avec le chemin du checkpoint.
    let recognizer = built?;
    let desc = format!(
        "{} · backend={} · h={} w={} · norm={:?}",
        src.label(),
        backend,
        input_h,
        input_w,
        cfg.norm
    );
    Ok((recognizer, desc))
}

/// Charge le classifieur de chiffres isolés selon la config CLI :
/// Auto = poids embarqués, Path = fichier custom (repli embarqué si illisible),
/// Off = None (pas de classifieur, que le CRNN).
fn load_digit_classifier(cfg: &Config) -> Option<DigitClassifier> {
    match &cfg.digits {
        DigitsMode::Off => None,
        DigitsMode::Auto => Some(DigitClassifier::embedded()),
        DigitsMode::Path(p) => match DigitClassifier::load(std::path::Path::new(p)) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("poids chiffres {p} illisibles ({e:#}) : poids embarqués (MNIST)");
                Some(DigitClassifier::embedded())
            }
        },
    }
}

/// Résout le modèle online (.onnx) : --online-model > cache
/// ~/.cache/ecriture-rs/online/model.onnx (réentraîné, prioritaire) > embarqué
/// assets/online/model.onnx du dépôt.
fn resolve_online_model(cfg: &Config) -> Option<String> {
    cfg.online_model.clone().or_else(|| {
        let p = ecriture_rs::model::cache_dir().join("online/model.onnx");
        if p.is_file() {
            return Some(p.to_string_lossy().into_owned());
        }
        ecriture_rs::online::find_embedded_online()
            .map(|(onnx, _)| onnx.to_string_lossy().into_owned())
    })
}

/// Libellé affiché dans l'UI pour un modèle online (fichier + origine).
fn online_info_label(p: &str) -> String {
    let path = std::path::Path::new(p);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string());
    let tag = if p.contains("assets/online") {
        "embarqué"
    } else if path.starts_with(ecriture_rs::model::cache_dir()) {
        "cache"
    } else {
        "custom"
    };
    format!("{name} ({tag})")
}

/// syms.txt associé à un .onnx online : --online-syms > à côté du .onnx > cache
/// > dérivé du nom du .onnx.
fn online_syms_path(cfg: &Config, onnx_path: &std::path::Path) -> String {
    if let Some(s) = &cfg.online_syms {
        return s.clone();
    }
    if let Some(dir) = onnx_path.parent() {
        let s = dir.join("syms.txt");
        if s.is_file() {
            return s.to_string_lossy().into_owned();
        }
    }
    let def = ecriture_rs::model::cache_dir().join("online/syms.txt");
    if def.is_file() {
        def.to_string_lossy().into_owned()
    } else {
        onnx_path
            .with_extension("")
            .with_extension("syms.txt")
            .to_string_lossy()
            .into_owned()
    }
}

/// Construit le reconnaisseur d'une source ; en cas d'échec, repli sur le
/// MockRecognizer et la description contient l'erreur. La source `Digits`
/// construit un `DigitRecognizer` (chiffres isolés) ; les autres sources CRNN
/// sont enveloppées dans un `HybridRecognizer` qui route les glyphes isolés
/// vers le classifieur LR-MNIST quand il est actif (--digits).
/// Retourne (reconnaisseur, description, modèle online actif) : le 3e élément
/// vaut `Some("model.onnx (embarqué|cache|custom)")` quand un modèle de
/// trajectoires rten est chargé par-dessus, None sinon (affiché dans l'UI).
fn build_recognizer(
    src: &ModelSource,
    cfg: &Config,
    opts: DecodeOptions,
    device: &candle_core::Device,
) -> (Box<dyn Recognizer>, String, Option<String>) {
    // 0) Source Online : modèle de trajectoires SEUL (fallback image = mock).
    if matches!(src, ModelSource::Online) {
        let Some(onnx) = resolve_online_model(cfg) else {
            return (
                Box::new(MockRecognizer),
                "online rten · aucun modèle .onnx trouvé (--online-model, cache ou embarqué)"
                    .to_string(),
                None,
            );
        };
        let info = online_info_label(&onnx);
        let onnx_path = std::path::PathBuf::from(&onnx);
        let syms = online_syms_path(cfg, &onnx_path);
        let lex_on = opts.lexicon.is_some() && opts.lm_weight > 0.0;
        let lm_on = opts.char_lm_weight > 0.0 && opts.lexicon.is_some();
        return match ecriture_rs::online::OnlineRecognizer::prepare(
            &onnx_path,
            std::path::Path::new(&syms),
            opts,
        ) {
            Ok(parts) => {
                let mut desc = format!("online rten {onnx}");
                if lex_on {
                    desc.push_str(" · rescoring lexique");
                }
                if lm_on {
                    desc.push_str(" · LM char");
                }
                (
                    Box::new(ecriture_rs::online::OnlineRecognizer::new(
                        parts,
                        Box::new(MockRecognizer),
                    )),
                    desc,
                    Some(info),
                )
            }
            Err(e) => (
                Box::new(MockRecognizer),
                format!("online rten {onnx} · ERREUR ({e:#}) → reconnaissance simulée"),
                None,
            ),
        };
    }
    // 1) Reconnaisseur de base, identique quel que soit le choix du menu :
    //    Digits (LR 28x28) ou CRNN (+ hybrid chiffres + word-seg), avec repli
    //    sur Mock si le chargement du checkpoint échoue.
    let is_digits = matches!(src, ModelSource::Digits);
    let (rec, mut desc): (Box<dyn Recognizer>, String) = if is_digits {
        match load_digit_classifier(cfg) {
            Some(clf) => (Box::new(DigitRecognizer::new(clf)), src.label()),
            None => (
                Box::new(MockRecognizer),
                format!("{} · désactivé (--digits off) → reconnaissance simulée", src.label()),
            ),
        }
    } else {
        let digits = load_digit_classifier(cfg);
        // opts est cloné pour le CRNN : le modèle online reçoit les mêmes
        // options de décodage (beam, N-best, rescoring lexique, LM char).
        match try_build_recognizer(src, cfg, opts.clone(), device) {
            Ok((r, mut d)) => {
                let inner: Box<dyn Recognizer> = match digits {
                    Some(clf) => {
                        d.push_str(&format!(
                            " · +chiffres LR-MNIST seuil {:.2}",
                            cfg.digits_threshold
                        ));
                        Box::new(HybridRecognizer::new(
                            Box::new(r),
                            Some(clf),
                            cfg.digits_threshold,
                        ))
                    }
                    None => Box::new(r),
                };
                let rec: Box<dyn Recognizer> = if cfg.word_seg {
                    d.push_str(" · mots: scale-space (inspiré de githubharald/WordDetector)");
                    let render_h = cfg.input_h.unwrap_or(32).max(32) * 2;
                    Box::new(WordSegRecognizer::new(inner, render_h))
                } else {
                    inner
                };
                (rec, d)
            }
            Err(e) => (
                Box::new(MockRecognizer),
                format!("{} · ERREUR ({e:#}) → reconnaissance simulée", src.label()),
            ),
        }
    };
    // 2) Modèle de trajectoires (online rten) par-dessus, pour TOUT choix du
    //    menu sauf Digits (le backend chiffres isolés reste sur le LR 28x28) —
    //    y compris si le CRNN a échoué : le modèle online suffit pour
    //    recognize_strokes, le fallback image reste `rec`. Cohérence : la pile
    //    est toujours [online] sur [base], et une erreur online dégrade en
    //    [base] seul (jamais tout le mock à cause du .onnx).
    //    Sans --online-model : 1) cache ~/.cache/ecriture-rs/online/model.onnx
    //    (réentraîné, prioritaire), 2) embarqué assets/online/model.onnx.
    if is_digits {
        return (rec, desc, None);
    }
    let Some(onnx) = resolve_online_model(cfg) else {
        return (rec, desc, None);
    };
    let online_info = Some(online_info_label(&onnx));
    let onnx_path = std::path::PathBuf::from(&onnx);
    let syms = online_syms_path(cfg, &onnx_path);
    // Le chemin online utilise les mêmes options de décodage que le CRNN :
    // rescoring lexique (--lm-weight, --lexicon) et LM de caractères en
    // shallow fusion (--char-lm-weight).
    let lex_on = opts.lexicon.is_some() && opts.lm_weight > 0.0;
    let lm_on = opts.char_lm_weight > 0.0 && opts.lexicon.is_some();
    // --fusion : fusion tardive des N-best branche image (rec) + branche
    // online (rten) ; sans --fusion, la pile reste [online] sur [rec] et
    // recognize_strokes ne passe que par le modèle de trajectoires.
    let fusion_weights = ecriture_rs::fusion::FusionWeights {
        image: cfg.fusion_img_weight,
        online: cfg.fusion_online_weight,
        ..Default::default()
    };
    match ecriture_rs::online::OnlineRecognizer::prepare(
        &onnx_path,
        std::path::Path::new(&syms),
        opts.clone(),
    ) {
        Ok(parts) => {
            desc.push_str(&format!(" · online rten {onnx}"));
            if lex_on {
                desc.push_str(" · rescoring lexique");
            }
            if lm_on {
                desc.push_str(" · LM char");
            }
            if cfg.fusion {
                desc.push_str(&format!(
                    " · FUSION tardive (image×{} + online×{})",
                    cfg.fusion_img_weight, cfg.fusion_online_weight
                ));
                (
                    Box::new(ecriture_rs::fusion::FusionRecognizer::new(
                        rec,
                        Box::new(ecriture_rs::online::OnlineRecognizer::new(
                            parts,
                            Box::new(MockRecognizer),
                        )),
                        opts,
                        fusion_weights,
                    )),
                    desc,
                    online_info,
                )
            } else {
                (
                    Box::new(ecriture_rs::online::OnlineRecognizer::new(parts, rec)),
                    desc,
                    online_info,
                )
            }
        }
        Err(e) => {
            // .onnx illisible : on garde le reconnaisseur de base (CRNN/mock)
            desc.push_str(&format!(" · ERREUR online ({e:#}) → sans modèle de trajectoires"));
            (rec, desc, None)
        }
    }
}

fn usage_exit() -> ! {
    eprintln!(
        "usage: ecriture-rs [--pth FICHIER] [--repo owner/name] [--input-h N] [--input-w N]\n\
         \x20         [--norm 01|neg1] [--tablet-device /dev/input/eventN]\n\
         \x20         [--lexicon PATH|none] [--beam N] [--nbest N] [--lm-weight F] [--char-lm-weight F]\n\
         --char-lm-weight F : poids du LM de caractères (uni/bigrammes, construit depuis\n\
         \x20         le lexique) en shallow fusion PENDANT le beam CTC, inspiré de\n\
         \x20         githubharald/CTCDecoder ; 0 = désactivé (défaut 0.4).\n\
         \x20         [--digits auto|off|PATH] [--digits-threshold F]\n\
         \x20         [--word-seg]\n\
         \x20         [--record-input events.jsonl] [--replay-input events.jsonl]\n\
         --word-seg : segmente la ligne en mots (scale-space, inspiré de\n\
         \x20         githubharald/WordDetector) et reconnaît chaque mot séparément,\n\
         \x20         joint par des espaces ; repli ligne entière si 1 seul mot.\n\
         --online-model MODELE.onnx [--online-syms syms.txt] : modèle de\n\
         \x20         trajectoires (online) lu par rten (pur Rust) pour recognize_strokes ;\n\
         \x20         sans option : ~/.cache/ecriture-rs/online/model.onnx (réentraîné,\n\
         \x20         prioritaire) puis assets/online/model.onnx embarqué dans le dépôt ;\n\
         \x20         syms.txt par défaut à côté du .onnx ; l'image reste sur le CRNN.\n\
         --fusion : fusion tardive des N-best des deux branches (image CRNN +\n\
         \x20         trajectoires online) au lieu de la seule branche online pour\n\
         \x20         recognize_strokes (src/fusion.rs) ; nécessite un modèle online.\n\
         --fusion-img-weight F : poids de la branche image dans la fusion (défaut 1.0).\n\
         --fusion-online-weight F : poids de la branche online (défaut 1.0).\n\
         --digits auto|off|PATH : classifieur de chiffres isolés (LR softmax MNIST,\n\
         \x20         poids embarqués assets/digits-lr.f32) ; un glyphe isolé dont la\n\
         \x20         confiance >= --digits-threshold (défaut 0.85) est reconnu comme\n\
         \x20         chiffre 0-9, sinon repli sur le CRNN. off = désactivé,\n\
         \x20         PATH = poids custom (.f32 brut ou .json). Le backend \"chiffres\n\
         \x20         isolés\" du menu déroulant reconnaît un glyphe unique avec ce LR.\n\
         --record-input FICHIER : enregistre tous les événements d'input (souris,\n\
         \x20         touch, tablette evdev) en JSONL pendant la session.\n\
         --replay-input FICHIER : rejoue un enregistrement en headless (sans fenêtre,\n\
         \x20         modèle simulé) et affiche les strokes produits (rejouer un bug en CI).\n\
         --renderer glow|wgpu : backend de rendu (défaut wgpu/Vulkan ; glow=OpenGL,\n\
         \x20         recommandé sur vieux iGPU Intel Haswell où Mesa Vulkan est\n\
         \x20         incomplet -> warning + crashs ; env ECRITURE_RENDERER=glow).\n\
         défauts: --repo Sachin-0001/crnn-iam-handwriting (téléchargé via Hugging Face),\n\
         \x20         --input-h depuis config.json, --norm neg1, --lexicon embarqué (français),\n\
         \x20         --beam 16, --nbest 8, --lm-weight 2.0, --char-lm-weight 0.4,\n\
         \x20         tablette: auto-détection (ou ECRITURE_TABLET_DEVICE)\n\
         \n\
         --pth FICHIER : checkpoint local, format détecté depuis les fichiers à côté :\n\
         \x20         - syms.txt présent -> PyLaIA (ex. modèle FR Teklia/pylaia-rimes) :\n\
         \x20           cargo run --release -- --pth ~/modeles/pylaia-rimes/weights.ckpt\n\
         \x20         - config.json avec arch/vocab -> doctR (pytorch_model.bin + config.json)\n\
         \x20         - sinon Sachin-0001 (model.pth + vocab.json + config.json)\n\
         --repo owner/name : téléchargé depuis Hugging Face (cache auto), format détecté :\n\
         \x20         - syms.txt dans le dépôt -> PyLaIA : --repo Teklia/pylaia-rimes (FR, weights.ckpt auto)\n\
         \x20         - config.json arch/vocab -> doctR : --repo Felix92/doctr-torch-crnn-mobilenet-v3-large-french\n\
         \x20         - sinon Sachin-0001/crnn-iam-handwriting (défaut, anglais)\n\
         \n\
         Partage des poids PyLaIA hors HF (modèle non distribué sur HF en Rust) :\n\
         \x20 --weights-url BASE  : télécharge BASE/weights.ckpt + BASE/syms.txt (ou\n\
         \x20                       weights.safetensors) dans ~/.cache/ecriture-rs/pylaia-rimes/\n\
         \x20                       (GitHub Release, S3, serveur perso...) au 1er lancement\n\
         \x20 --weights-dir DIR   : dossier local contenant weights.* + syms.txt\n\
         \x20 sans option           : cherche weights.* + syms.txt à côté du binaire,\n\
         \x20                       dans ./ et dans le cache local (zip distribué avec les poids)\n\
         Priorité : --pth > --weights-url > --weights-dir > auto-local > --repo"
    );
    std::process::exit(2)
}

fn parse_args() -> Config {
    parse_args_from(std::env::args().skip(1))
}

/// Parse une séquence d'arguments (sans le nom du programme) ; extrait de
/// `parse_args` pour être testable.
fn parse_args_from(args: impl Iterator<Item = String>) -> Config {
    let mut cfg = Config::default();
    let mut renderer_set = false;
    let mut args = args;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pth" => cfg.pth = Some(args.next().unwrap_or_else(|| usage_exit())),
            "--weights-url" => cfg.weights_url = Some(args.next().unwrap_or_else(|| usage_exit())),
            "--weights-dir" => cfg.weights_dir = Some(args.next().unwrap_or_else(|| usage_exit())),
            "--repo" => cfg.repo = args.next().unwrap_or_else(|| usage_exit()),
            "--online-model" => {
                cfg.online_model = Some(args.next().unwrap_or_else(|| usage_exit()))
            }
            "--online-syms" => {
                cfg.online_syms = Some(args.next().unwrap_or_else(|| usage_exit()))
            }
            "--input-h" => {
                cfg.input_h = Some(
                    args.next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| usage_exit()),
                )
            }
            "--input-w" => {
                cfg.input_w = Some(
                    args.next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| usage_exit()),
                )
            }
            "--norm" => {
                cfg.norm = match args.next().as_deref() {
                    Some("neg1") => Norm::NegOneOne,
                    Some("01") => Norm::ZeroOne,
                    _ => usage_exit(),
                }
            }
            "--tablet-device" => {
                cfg.tablet_device = Some(args.next().unwrap_or_else(|| usage_exit()))
            }
            "--lexicon" => cfg.lexicon = Some(args.next().unwrap_or_else(|| usage_exit())),
            "--beam" => {
                cfg.beam = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage_exit())
            }
            "--nbest" => {
                cfg.nbest = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage_exit())
            }
            "--lm-weight" => {
                cfg.lm_weight = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage_exit())
            }
            "--char-lm-weight" => {
                cfg.char_lm_weight = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage_exit())
            }
            "--record-input" => {
                cfg.record_input = Some(args.next().unwrap_or_else(|| usage_exit()))
            }
            "--replay-input" => {
                cfg.replay_input = Some(args.next().unwrap_or_else(|| usage_exit()))
            }
            "--digits" => {
                cfg.digits = match args.next().as_deref() {
                    Some("auto") => DigitsMode::Auto,
                    Some("off") | Some("none") => DigitsMode::Off,
                    Some(p) => DigitsMode::Path(p.to_string()),
                    None => usage_exit(),
                }
            }
            "--digits-threshold" => {
                cfg.digits_threshold = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage_exit())
            }
            "--word-seg" => cfg.word_seg = true,
            "--fusion" => cfg.fusion = true,
            "--fusion-img-weight" => {
                cfg.fusion_img_weight = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage_exit())
            }
            "--fusion-online-weight" => {
                cfg.fusion_online_weight = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage_exit())
            }
            "--renderer" => {
                cfg.renderer = match args.next().as_deref() {
                    Some("glow") => RendererChoice::Glow,
                    Some("wgpu") => RendererChoice::Wgpu,
                    _ => usage_exit(),
                };
                renderer_set = true;
            }
            "-h" | "--help" => usage_exit(),
            other => {
                eprintln!("argument inconnu: {other}");
                usage_exit();
            }
        }
    }
    // --renderer a priorité ; sinon variable d'env ECRITURE_RENDERER=glow|wgpu.
    if !renderer_set {
        if let Ok(r) = std::env::var("ECRITURE_RENDERER") {
            match r.as_str() {
                "glow" => cfg.renderer = RendererChoice::Glow,
                "wgpu" => cfg.renderer = RendererChoice::Wgpu,
                _ => eprintln!("ECRITURE_RENDERER={r} invalide (glow|wgpu), ignoré"),
            }
        }
    }
    cfg
}

fn main() -> eframe::Result<()> {
    let cfg = parse_args();

    // --replay-input : rejoue un enregistrement d'input en headless et quitte
    // (pas de fenêtre, pas de modèle téléchargé : reconnaissance simulée).
    if let Some(path) = &cfg.replay_input {
        return run_replay(path, &cfg)
            .map_err(|e| eframe::Error::AppCreation(format!("{e:#}").into()));
    }

    // Lexique de langue pour le rescoring N-best : embarqué (français) par
    // défaut, fichier local avec --lexicon PATH, désactivé avec --lexicon none.
    let lexicon = match &cfg.lexicon {
        None => Some(lexicon::Lexicon::embedded_fr()),
        Some(p) if p == "none" || p == "-" => None,
        Some(p) => match lexicon::Lexicon::load(std::path::Path::new(p)) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("lexique {p} illisible ({e}) : lexique embarqué (français)");
                Some(lexicon::Lexicon::embedded_fr())
            }
        },
    };
    let lex_info = match &lexicon {
        Some(l) => format!("{} mots", l.len()),
        None => "désactivé".to_string(),
    };
    eprintln!(
        "config: repo={} pth={:?} input_h={:?} input_w={:?} norm={:?} tablet_device={:?} beam={} nbest={} lm_weight={} char_lm_weight={} lexique={} digits={:?} digits_threshold={}",
        cfg.repo,
        cfg.pth,
        cfg.input_h,
        cfg.input_w,
        cfg.norm,
        cfg.tablet_device,
        cfg.beam,
        cfg.nbest,
        cfg.lm_weight,
        cfg.char_lm_weight,
        lex_info,
        cfg.digits,
        cfg.digits_threshold,
    );
    if cfg.fusion {
        eprintln!(
            "fusion tardive: image={} online={}",
            cfg.fusion_img_weight, cfg.fusion_online_weight
        );
    }
    let decode_opts = DecodeOptions {
        beam_size: cfg.beam,
        nbest: cfg.nbest,
        lm_weight: cfg.lm_weight,
        lexicon,
        char_lm_weight: cfg.char_lm_weight,
        char_lm: None, // construit depuis le lexique au chargement du modèle
    };

    // Source du modèle (priorité : --pth > --weights-url > --weights-dir >
    // auto-local > --repo HF) puis construction, avec repli sur le mock.
    let src = initial_source(&cfg);
    eprintln!("source modèle : {}", src.label());
    let device = candle_core::Device::Cpu;
    let (recognizer, model_desc, online_model) = build_recognizer(&src, &cfg, decode_opts.clone(), &device);
    eprintln!("modèle actif : {model_desc}");
    let model_sources = model_choices(&src);
    let model_index = model_sources.iter().position(|s| s == &src).unwrap_or(0);

    // Backend de rendu : wgpu (Vulkan) par défaut ; glow (OpenGL) sur les vieux
    // iGPU Intel (Haswell) où Mesa Vulkan est incomplet (--renderer glow ou
    // ECRITURE_RENDERER=glow).
    let renderer = match cfg.renderer {
        RendererChoice::Wgpu => eframe::Renderer::Wgpu,
        RendererChoice::Glow => eframe::Renderer::Glow,
    };
    eprintln!("renderer: {}", renderer);
    let options = eframe::NativeOptions {
        renderer,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1100.0, 800.0])
            .with_min_inner_size([720.0, 520.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ecriture-rs",
        options,
        Box::new(|cc| {
            Ok(Box::new(InkApp::new(
                recognizer,
                model_desc,
                online_model,
                model_sources,
                model_index,
                cfg.clone(),
                decode_opts,
                cfg.tablet_device.clone(),
                cc.egui_ctx.clone(),
            )))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_ui_construit_le_graphe_complet() {
        // Sans --word-seg : 8 nœuds, 8 wires (Entrée→Rendu→Modèle→Beam→Lexique→Sortie,
        // Entrée→Chiffres→Sortie, LM→Beam).
        let p = PipelineUi::new(false);
        assert_eq!(p.snarl.node_ids().count(), 8);
        assert_eq!(p.snarl.wires().count(), 8);
        assert!(!p.state.has_word_seg);
        // Avec --word-seg : 9 nœuds, 9 wires (Rendu→Word-seg→Modèle en plus).
        let p = PipelineUi::new(true);
        assert_eq!(p.snarl.node_ids().count(), 9);
        assert_eq!(p.snarl.wires().count(), 9);
        assert!(p.state.has_word_seg);
    }

    #[test]
    fn workflow_debug_panneau_toggle_et_undo_ne_paniquent_pas() {
        let ctx = egui::Context::default();
        let mut app = app_test();
        app.debug = true;
        app.wf_open = true;
        // Deux frames avec un tracé souris : le panneau workflow (snarl, sous
        // la barre haute) est rendu à chaque frame sans panique.
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
                ptr_button(egui::pos2(400.0, 300.0), true),
            ],
        );
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(450.0, 320.0)),
                ptr_button(egui::pos2(450.0, 320.0), false),
            ],
        );
        run_frame(&mut app, &ctx, vec![]);
        // Bascule d'une étape (comme la case du nœud dans le graphe) puis
        // application à chaud : re-reconnaissance sans panique.
        assert!(app.pipeline.state.toggle(Step::BeamCtc).is_some());
        assert!(app.pipeline.state.take_changed());
        app.apply_pipeline_changes();
        assert!(!app.pipeline.state.is_enabled(Step::BeamCtc));
        // Undo restaure l'étape.
        assert!(app.pipeline.state.undo().is_some());
        assert!(app.pipeline.state.is_enabled(Step::BeamCtc));
        // La trace des nœuds a été remplie (ex. nœud Entrée : « 1 strokes »).
        run_frame(&mut app, &ctx, vec![]);
        assert!(app.pipeline.snarl.nodes().any(|n| !n.info.is_empty()));
    }

    /// Reconnaisseur bouchon exposant des logits `[T, C]` + N-best fixés, pour
    /// tester l'inspecteur de logits (note vault 10.2).
    struct StubLogits {
        logits: Vec<f32>,
        charset: Vec<char>,
        nbest: Vec<(String, f64)>,
    }

    impl Recognizer for StubLogits {
        fn recognize(&mut self, _img: &image::GrayImage) -> anyhow::Result<String> {
            Ok("ab".to_string())
        }
        fn recognize_strokes(&mut self, _strokes: &[Stroke]) -> anyhow::Result<String> {
            Ok("ab".to_string())
        }
        fn last_logits(&self) -> Option<(&[f32], usize, usize, &[char], usize)> {
            Some((&self.logits, 4, 4, &self.charset, 0))
        }
        fn last_nbest(&self) -> Option<&[(String, f64)]> {
            Some(&self.nbest)
        }
    }

    /// L'inspecteur de logits se remplit à la reconnaissance (via
    /// `Recognizer::last_logits`/`last_nbest`) et le panneau workflow le rend
    /// sans panique (heatmap, flags, comparatif greedy/beam).
    #[test]
    fn inspecteur_logits_se_remplit_et_rend_sans_panique() {
        let ctx = egui::Context::default();
        // Logits [4, 4] : chemin argmax a, a, blank, b -> glouton "ab",
        // dédoublonnage de 'a' au t=1.
        let mut logits = vec![-5.0f32; 16];
        logits[0 * 4 + 1] = 5.0;
        logits[1 * 4 + 1] = 5.0;
        logits[2 * 4 + 0] = 5.0;
        logits[3 * 4 + 2] = 5.0;
        let stub = StubLogits {
            logits,
            charset: vec!['\u{0}', 'a', 'b', 'c'],
            nbest: vec![("ab".to_string(), -1.0), ("ac".to_string(), -2.0)],
        };
        let src = ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into());
        let mut app = InkApp::with_tablet_rx(
            Box::new(stub),
            "stub logits".to_string(),
            model_choices(&src),
            0,
            Config::default(),
            DecodeOptions::default(),
            None,
        );
        app.debug = true;
        app.wf_open = true;
        app.inspector = Some(PinFlow::Logits);
        // Trace un stroke à la souris puis reconnaît : l'inspecteur se remplit.
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(300.0, 300.0)),
                ptr_button(egui::pos2(300.0, 300.0), true),
            ],
        );
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(360.0, 330.0)),
                ptr_button(egui::pos2(360.0, 330.0), false),
            ],
        );
        app.recognize_all();
        let v = app.logits_view.as_ref().expect("logits_view rempli après reco");
        assert_eq!((v.t, v.c), (4, 4));
        assert_eq!(v.greedy_text, "ab");
        assert_eq!(v.argmax_path, vec![1, 1, 0, 2]);
        assert_eq!(v.nbest.len(), 2);
        assert!(v.n_dedup >= 1, "'a' répété au t=1 -> dédoublonné");
        // Le panneau workflow + l'inspecteur rendent sans panique, y compris
        // avec un survol au-dessus de la heatmap (tooltip top-k).
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(egui::pos2(500.0, 180.0))]);
        run_frame(&mut app, &ctx, vec![]);
        // Le nœud « Beam CTC » affiche les dims des logits dans sa trace.
        assert!(app
            .pipeline
            .snarl
            .nodes()
            .any(|n| n.step == Step::BeamCtc && n.info.contains("logits 4×4")));
    }

    #[test]
    fn pin_flow_couvre_les_pins_des_flux() {
        assert_eq!(pin_flow(Step::Input, true, 0), Some(PinFlow::Preproc));
        assert_eq!(pin_flow(Step::Input, true, 1), Some(PinFlow::Digits));
        assert_eq!(pin_flow(Step::Render, true, 0), Some(PinFlow::Preproc));
        assert_eq!(pin_flow(Step::Render, false, 0), Some(PinFlow::Preproc));
        assert_eq!(pin_flow(Step::Model, true, 0), Some(PinFlow::Logits));
        assert_eq!(pin_flow(Step::BeamCtc, false, 0), Some(PinFlow::Logits));
        assert_eq!(pin_flow(Step::BeamCtc, true, 0), Some(PinFlow::Nbest));
        assert_eq!(pin_flow(Step::Lexicon, true, 0), Some(PinFlow::Nbest));
        assert_eq!(pin_flow(Step::Lexicon, false, 0), Some(PinFlow::Nbest));
        assert_eq!(pin_flow(Step::Output, false, 0), Some(PinFlow::Nbest));
        assert_eq!(pin_flow(Step::Digits, true, 0), Some(PinFlow::Digits));
        assert_eq!(pin_flow(Step::Output, false, 1), Some(PinFlow::Digits));
        // pas de flux inspectable sur l'entrée du nœud d'entrée / sortie de sortie
        assert_eq!(pin_flow(Step::Input, false, 0), None);
        assert_eq!(pin_flow(Step::Output, true, 0), None);
    }

    /// Stub qui expose tous les flux debug : image d'entrée + trace du
    /// prétraitement (sous-étapes), features [T,8], logits + N-best.
    struct StubPinTrace {
        img: image::GrayImage,
        trace: RenderTrace,
        feats: Vec<f32>,
        logits: Vec<f32>,
        charset: Vec<char>,
        nbest: Vec<(String, f64)>,
    }

    impl StubPinTrace {
        fn new() -> Self {
            let mut raw = image::GrayImage::from_raw(8, 4, vec![255u8; 32]).unwrap();
            raw.put_pixel(2, 1, image::Luma([0]));
            raw.put_pixel(3, 1, image::Luma([0]));
            raw.put_pixel(5, 2, image::Luma([80]));
            let resized = image::GrayImage::from_raw(16, 8, vec![200u8; 128]).unwrap();
            let trace = RenderTrace {
                steps: vec![
                    pintrace::RenderStep::new(
                        "rendu strokes → image brute",
                        "bbox 10×5 px · échelle ×0.8".into(),
                        Some(raw),
                    ),
                    pintrace::RenderStep::new(
                        "resize → entrée modèle",
                        "Triangle · 8×4 → 8×16".into(),
                        Some(resized),
                    ),
                    pintrace::RenderStep::new("normalisation", "-1..1 (p/127.5 - 1)".into(), None),
                ],
            };
            let mut feats = vec![0.0f32; 16 * 8];
            for t in 0..16 {
                feats[t * 8] = (t as f32 / 15.0) * 2.0 - 1.0; // px croît
                feats[t * 8 + 1] = ((t as f32) / 5.0).sin(); // py sinusoïde
            }
            let mut logits = vec![-5.0f32; 16];
            logits[0 * 4 + 1] = 5.0;
            logits[1 * 4 + 1] = 5.0;
            logits[2 * 4 + 0] = 5.0;
            logits[3 * 4 + 2] = 5.0;
            Self {
                img: image::GrayImage::from_raw(8, 4, vec![255u8; 32]).unwrap(),
                trace,
                feats,
                logits,
                charset: vec!['\u{0}', 'a', 'b', 'c'],
                nbest: vec![("ab".to_string(), -1.0), ("ac".to_string(), -2.0)],
            }
        }
    }

    impl Recognizer for StubPinTrace {
        fn recognize(&mut self, _img: &image::GrayImage) -> anyhow::Result<String> {
            Ok("ab".to_string())
        }
        fn recognize_strokes(&mut self, _strokes: &[Stroke]) -> anyhow::Result<String> {
            Ok("ab".to_string())
        }
        fn last_input_image(&self) -> Option<&image::GrayImage> {
            Some(&self.img)
        }
        fn last_input_features(&self) -> Option<&[f32]> {
            Some(&self.feats)
        }
        fn last_logits(&self) -> Option<(&[f32], usize, usize, &[char], usize)> {
            Some((&self.logits, 4, 4, &self.charset, 0))
        }
        fn last_nbest(&self) -> Option<&[(String, f64)]> {
            Some(&self.nbest)
        }
        fn last_render_trace(&self) -> Option<&RenderTrace> {
            Some(&self.trace)
        }
    }

    /// Les inspecteurs de pins (prétraitement image/online, logits, N-best,
    /// chiffres) se remplissent à la reconnaissance et rendent sans panique
    /// dans le panneau workflow, y compris l'aperçu inline du nœud « Rendu ».
    #[test]
    fn inspecteurs_pins_rendent_sans_panique() {
        let ctx = egui::Context::default();
        let src = ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into());
        let mut app = InkApp::with_tablet_rx(
            Box::new(StubPinTrace::new()),
            "stub pins".to_string(),
            model_choices(&src),
            0,
            Config::default(),
            DecodeOptions::default(),
            None,
        );
        app.debug = true;
        app.wf_open = true;
        // Trace un stroke à la souris puis reconnaît : les inspecteurs se remplissent.
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(300.0, 300.0)),
                ptr_button(egui::pos2(300.0, 300.0), true),
            ],
        );
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(360.0, 330.0)),
                ptr_button(egui::pos2(360.0, 330.0), false),
            ],
        );
        app.recognize_all();
        // La trace du prétraitement est bien récupérée du reconnaisseur.
        let tr = app.render_trace.as_ref().expect("render_trace remplie");
        assert_eq!(tr.steps.len(), 3);
        assert!(tr.steps[0].image.is_some());
        assert!(tr.steps[0].hist.iter().sum::<u32>() > 0);
        assert!(tr.steps[2].image.is_none());
        // Backend image : les 4 inspecteurs de pins rendent sans panique.
        assert_eq!(app.backend, BackendKind::Image);
        for flow in [
            PinFlow::Preproc,
            PinFlow::Logits,
            PinFlow::Nbest,
            PinFlow::Digits,
        ] {
            app.inspector = Some(flow);
            run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(egui::pos2(500.0, 200.0))]);
            run_frame(&mut app, &ctx, vec![]);
        }
        // Backend online : l'inspecteur de prétraitement montre les courbes [T,8].
        app.backend = BackendKind::Online;
        app.update_pipeline_trace();
        app.inspector = Some(PinFlow::Preproc);
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(egui::pos2(500.0, 260.0))]);
        run_frame(&mut app, &ctx, vec![]);
        // Le nœud « Rendu » affiche la trace (features [1,16,8] en backend online).
        assert!(app
            .pipeline
            .snarl
            .nodes()
            .any(|n| n.step == Step::Render && n.info.contains("features")));
    }

    #[test]
    fn titre_noeud_modele_reflete_le_backend_actif() {
        // Sans label : titre par défaut.
        assert_eq!(model_node_title(""), "Modèle");
        // Backend online rten : le titre du nœud le montre.
        let t = model_node_title("online rten · model.onnx (embarqué)");
        assert!(t.starts_with("Modèle · "), "t={t}");
        assert!(t.contains("model.onnx (embarqué)"), "t={t}");
        // Label long tronqué à 48 caractères + « … ».
        let t = model_node_title(&"x".repeat(100));
        assert!(t.ends_with('…'), "t={t}");
        assert!(t.chars().count() <= "Modèle · ".chars().count() + 48 + 1, "t={t}");
    }

    #[test]
    fn changement_de_backend_met_a_jour_le_graphe_workflow() {
        let mut app = app_test();
        // Backend online rten actif (comme après chargement du .onnx embarqué).
        app.apply_loaded_model(
            Box::new(MockRecognizer),
            "mock · online rten model.onnx".to_string(),
            Some("model.onnx (embarqué)".to_string()),
        );
        assert!(
            app.pipeline.model_label.contains("online rten")
                && app.pipeline.model_label.contains("model.onnx"),
            "label={}",
            app.pipeline.model_label
        );
        // Le nœud « Modèle » du graphe a une trace remplie avec ce label, même
        // sans aucun stroke à l'écran.
        let infos: Vec<String> = app.pipeline.snarl.nodes().map(|n| n.info.clone()).collect();
        assert!(
            infos.iter().any(|i| i.contains("model.onnx")),
            "infos={infos:?}"
        );
        // Retour à un backend image seul : le label du nœud suit le menu.
        app.apply_loaded_model(Box::new(MockRecognizer), "mock image".to_string(), None);
        assert_eq!(
            app.pipeline.model_label,
            app.model_sources[app.model_index].menu_label()
        );
        // Pendant un chargement, le graphe affiche « chargement… ».
        app.model_loading = true;
        app.pipeline.set_model_label(app.current_model_label());
        assert_eq!(app.pipeline.model_label, "chargement…");
    }

    #[test]
    fn pretraitement_et_phases_refletent_le_backend() {
        // Online rten : on travaille sur les trajectoires, pas sur une image.
        assert_eq!(preproc_title(true), "Features [1,T,8]");
        assert_eq!(preproc_out_desc(true), "features [1,T,8]");
        // CRNN image : rendu image.
        assert_eq!(preproc_title(false), "Rendu image");
        assert_eq!(preproc_out_desc(false), "image H×W");
        // Backend « chiffres isolés » : les phases image/CRNN/CTC sont hors pile.
        assert!(step_inactive_for_backend(Step::Render, BackendKind::Digits, true));
        assert!(step_inactive_for_backend(Step::Model, BackendKind::Digits, true));
        assert!(step_inactive_for_backend(Step::BeamCtc, BackendKind::Digits, true));
        assert!(!step_inactive_for_backend(Step::Digits, BackendKind::Digits, true));
        // Backend online/image : la branche chiffres n'existe que si le LR
        // est dans la pile (HybridRecognizer).
        assert!(!step_inactive_for_backend(Step::Model, BackendKind::Online, true));
        assert!(step_inactive_for_backend(Step::Digits, BackendKind::Online, false));
        assert!(!step_inactive_for_backend(Step::Digits, BackendKind::Online, true));
    }

    #[test]
    fn graphe_grise_les_phases_hors_pile_selon_le_backend() {
        let mut app = app_test();
        // Backend « chiffres isolés » (dernière entrée du menu).
        let idx = app
            .model_sources
            .iter()
            .position(|s| matches!(s, ModelSource::Digits))
            .unwrap();
        app.model_index = idx;
        app.apply_loaded_model(
            Box::new(MockRecognizer),
            "chiffres isolés 0-9 · LR softmax MNIST (embarqué)".to_string(),
            None,
        );
        assert_eq!(app.backend, BackendKind::Digits);
        let infos: Vec<(Step, String)> = app
            .pipeline
            .snarl
            .nodes()
            .map(|n| (n.step, n.info.clone()))
            .collect();
        let model_info = &infos.iter().find(|(s, _)| *s == Step::Model).unwrap().1;
        assert!(model_info.contains("hors pile"), "info={model_info}");
        // Backend online : prétraitement = features, nœud Modèle actif.
        app.model_index = 0; // « online rten » (première entrée du menu)
        app.apply_loaded_model(
            Box::new(MockRecognizer),
            "mock · +chiffres LR-MNIST seuil 0.85".to_string(),
            Some("model.onnx (embarqué)".to_string()),
        );
        assert_eq!(app.backend, BackendKind::Online);
        let infos: Vec<(Step, String)> = app
            .pipeline
            .snarl
            .nodes()
            .map(|n| (n.step, n.info.clone()))
            .collect();
        let render = &infos.iter().find(|(s, _)| *s == Step::Render).unwrap().1;
        assert!(render.contains("features"), "render={render}");
        let model_info = &infos.iter().find(|(s, _)| *s == Step::Model).unwrap().1;
        assert!(!model_info.contains("hors pile"), "info={model_info}");
    }

    #[test]
    fn choix_modeles_inclut_repos_connus_et_source_initiale() {
        let local = ModelSource::Local(PathBuf::from("/tmp/mon-modele/model.pth"));
        let v = model_choices(&local);
        assert_eq!(v[0], local);
        assert!(v.contains(&ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into())));
        assert!(v.contains(&ModelSource::Repo("Teklia/pylaia-rimes".into())));
        assert!(v.contains(&ModelSource::Repo(
            "Felix92/doctr-torch-crnn-mobilenet-v3-large-french".into()
        )));
        // Le backend chiffres isolés (LR MNIST) est proposé dans le menu.
        assert!(v.contains(&ModelSource::Digits));
        assert!(ModelSource::Digits.label().contains("LR softmax MNIST"));
        // Le modèle online rten est proposé en entrée de menu.
        assert!(v.contains(&ModelSource::Online));
        assert!(ModelSource::Online.label().contains("online rten"));
        assert!(ModelSource::Online.menu_label().contains("online rten"));
        // Pas de doublon si la source initiale est déjà un dépôt connu.
        let rimes = ModelSource::Repo("Teklia/pylaia-rimes".into());
        let v2 = model_choices(&rimes);
        assert_eq!(v2.iter().filter(|s| **s == rimes).count(), 1);
        assert_eq!(v2.len(), 5); // Online + 3 repos + Digits
    }

    #[test]
    fn parse_args_digit_options() {
        // défaut : auto + seuil 0.85
        let cfg = parse_args_from([].into_iter());
        assert_eq!(cfg.digits, DigitsMode::Auto);
        assert!((cfg.digits_threshold - 0.85).abs() < 1e-6);
        // --digits off / --digits PATH / --digits-threshold
        let cfg = parse_args_from(["--digits".into(), "off".into()].into_iter());
        assert_eq!(cfg.digits, DigitsMode::Off);
        let cfg = parse_args_from(["--digits".into(), "/tmp/mes-poids.f32".into()].into_iter());
        assert_eq!(cfg.digits, DigitsMode::Path("/tmp/mes-poids.f32".into()));
        let cfg = parse_args_from(
            ["--digits-threshold".into(), "0.5".into(), "--digits".into(), "auto".into()]
                .into_iter(),
        );
        assert!((cfg.digits_threshold - 0.5).abs() < 1e-6);
        assert_eq!(cfg.digits, DigitsMode::Auto);
    }

    #[test]
    fn parse_args_char_lm_weight() {
        let cfg = parse_args_from([].into_iter());
        assert!((cfg.char_lm_weight - 0.4).abs() < 1e-9);
        let cfg = parse_args_from(["--char-lm-weight".into(), "0".into()].into_iter());
        assert_eq!(cfg.char_lm_weight, 0.0);
        let cfg = parse_args_from(["--char-lm-weight".into(), "1.5".into()].into_iter());
        assert!((cfg.char_lm_weight - 1.5).abs() < 1e-9);
    }

    #[test]
    fn parse_args_fusion() {
        // défaut : fusion désactivée, poids 1.0/1.0
        let cfg = parse_args_from([].into_iter());
        assert!(!cfg.fusion);
        assert_eq!(cfg.fusion_img_weight, 1.0);
        assert_eq!(cfg.fusion_online_weight, 1.0);
        let cfg = parse_args_from(
            [
                "--fusion".into(),
                "--fusion-img-weight".into(),
                "0.5".into(),
                "--fusion-online-weight".into(),
                "2.0".into(),
            ]
            .into_iter(),
        );
        assert!(cfg.fusion);
        assert!((cfg.fusion_img_weight - 0.5).abs() < 1e-9);
        assert!((cfg.fusion_online_weight - 2.0).abs() < 1e-9);
    }

    /// --fusion : la pile devient FusionRecognizer (branche image + branche
    /// online rten) ; même avec un CRNN illisible (mock en branche image),
    /// recognize_strokes fusionne les N-best des deux branches sans erreur.
    #[test]
    fn build_recognizer_fusion_tardive() {
        let mut cfg = Config::default();
        cfg.fusion = true;
        let src = ModelSource::Local(PathBuf::from("/nonexistent/model.pth"));
        let (mut rec, desc, online) =
            build_recognizer(&src, &cfg, DecodeOptions::default(), &candle_core::Device::Cpu);
        assert!(online.is_some(), "online embarqué actif malgré l'erreur CRNN");
        assert!(desc.contains("FUSION"), "desc={desc}");
        assert_eq!(rec.recognize_strokes(&[]).unwrap(), "");
        // Un stroke : les deux branches tournent (mock image + online rten).
        use ecriture_rs::ink::Point;
        let mut s = ecriture_rs::ink::Stroke::new();
        for i in 0..10 {
            s.push(Point {
                x: i as f32 * 5.0,
                y: 10.0,
                t: i as f64 * 0.016,
                pressure: 0.8,
            });
        }
        let out = rec.recognize_strokes(&[s.clone()]).unwrap();
        let out2 = rec.recognize_strokes(&[s]).unwrap();
        assert_eq!(out, out2, "fusion déterministe");
        // Options propagées à chaud (graphe workflow du mode debug).
        rec.set_decode_options(&DecodeOptions::default());
    }

    #[test]
    fn load_digit_classifier_selon_mode() {
        let mut cfg = Config::default();
        assert!(load_digit_classifier(&cfg).is_some()); // Auto -> embarqué
        cfg.digits = DigitsMode::Off;
        assert!(load_digit_classifier(&cfg).is_none());
        // Path illisible -> repli sur l'embarqué avec un warning
        cfg.digits = DigitsMode::Path("/nonexistent/digits.f32".into());
        assert!(load_digit_classifier(&cfg).is_some());
    }

    #[test]
    fn build_recognizer_digits_construit_digit_recognizer() {
        let cfg = Config::default();
        let (mut rec, desc, online) = build_recognizer(
            &ModelSource::Digits,
            &cfg,
            DecodeOptions::default(),
            &candle_core::Device::Cpu,
        );
        assert!(online.is_none()); // la source Digits n'embarque pas le modèle online
        assert!(desc.contains("LR softmax MNIST"), "desc={desc}");
        // Un glyphe isolé -> un chiffre 0-9 (pas le mock).
        use ecriture_rs::ink::Point;
        let mut s = ecriture_rs::ink::Stroke::new();
        for i in 0..=20 {
            let r = i as f32 / 20.0;
            s.push(Point {
                x: 50.0,
                y: 10.0 + r * 80.0,
                t: r as f64,
                pressure: 0.8,
            });
        }
        let out = rec.recognize_strokes(&[s]).unwrap();
        assert_eq!(out.chars().count(), 1);
        assert!(out.chars().next().unwrap().is_ascii_digit(), "reçu {out:?}");
    }

    #[test]
    fn source_initiale_suit_la_config() {
        let mut cfg = Config::default();
        if model::find_local_pylaia().is_none() {
            assert_eq!(
                initial_source(&cfg),
                ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into())
            );
        }
        cfg.pth = Some("/tmp/x/model.pth".into());
        assert_eq!(
            initial_source(&cfg),
            ModelSource::Local(PathBuf::from("/tmp/x/model.pth"))
        );
        cfg.pth = None;
        cfg.weights_dir = Some("/tmp/mes-poids".into());
        // weights.ckpt par défaut si aucun weights.* présent dans le dossier
        assert_eq!(
            initial_source(&cfg),
            ModelSource::Local(PathBuf::from("/tmp/mes-poids/weights.ckpt"))
        );
    }

    #[test]
    fn build_recognizer_repli_sur_mock_si_fichier_absent() {
        let cfg = Config::default();
        let src = ModelSource::Local(PathBuf::from("/nonexistent/model.pth"));
        let (mut rec, desc, online) =
            build_recognizer(&src, &cfg, DecodeOptions::default(), &candle_core::Device::Cpu);
        assert!(desc.contains("ERREUR"), "desc={desc}");
        // Cohérence : même si le CRNN échoue, le modèle online embarqué reste
        // actif au-dessus du mock (reconnaissance de trajectoires disponible).
        assert!(online.is_some(), "online embarqué actif malgré l'erreur CRNN");
        assert!(desc.contains("online rten"), "desc={desc}");
        assert_eq!(rec.recognize_strokes(&[]).unwrap(), "");
    }

    /// Entrée de menu « online rten » : modèle de trajectoires seul (fallback
    /// image = mock), modèle embarqué trouvé et chargé.
    #[test]
    fn build_recognizer_online_seul() {
        let cfg = Config::default();
        let (mut rec, desc, online) =
            build_recognizer(&ModelSource::Online, &cfg, DecodeOptions::default(), &candle_core::Device::Cpu);
        assert!(desc.contains("online rten"), "desc={desc}");
        // modèle trouvé (cache sur cette machine, embarqué sinon)
        let info = online.expect("modèle online trouvé (cache ou embarqué)");
        assert!(info.contains("cache") || info.contains("embarqué"), "info={info}");
        assert_eq!(rec.recognize_strokes(&[]).unwrap(), "");
    }

    /// Si le .onnx online est illisible, on dégrade sur le reconnaisseur de
    /// base seul (pas de mock global) : pile cohérente [base] sans online.
    #[test]
    fn build_recognizer_degrade_sans_online_si_onnx_illisible() {
        let mut cfg = Config::default();
        cfg.online_model = Some("/nonexistent/model.onnx".into());
        cfg.online_syms = Some("/nonexistent/syms.txt".into());
        let src = ModelSource::Digits; // base = LR chiffres, pas de CRNN
        let (rec, desc, online) =
            build_recognizer(&src, &cfg, DecodeOptions::default(), &candle_core::Device::Cpu);
        // Digits ne prend pas le modèle online : pas d'erreur online non plus
        assert!(online.is_none());
        assert!(!desc.contains("ERREUR online"), "desc={desc}");
        let _ = rec;
    }

    /// Test réel (à lancer explicitement) : construit le reconnaisseur depuis
    /// le modèle PyLaIA local si présent.
    /// `cargo test --release --bin ecriture-rs -- --ignored --nocapture modele_local_pylaia`
    #[test]
    #[ignore]
    fn modele_local_pylaia_se_charge() {
        let home = std::env::var("HOME").unwrap();
        let ckpt = PathBuf::from(&home).join("modeles/pylaia-rimes/weights.ckpt");
        if !ckpt.exists() {
            eprintln!("skip: {} absent", ckpt.display());
            return;
        }
        let cfg = Config::default();
        let src = ModelSource::Local(ckpt);
        let (mut r, desc) = try_build_recognizer(
            &src,
            &cfg,
            DecodeOptions::default(),
            &candle_core::Device::Cpu,
        )
        .unwrap();
        assert!(desc.contains("backend=pylaia"), "desc={desc}");
        assert!(desc.contains("h=128"), "desc={desc}");
        let s = Stroke::new();
        assert!(r.recognize_strokes(&[s]).is_ok());
    }

    // ---- Simulation d'input egui (capture souris/touch du canvas) ----

    fn app_test() -> InkApp {
        let src = ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into());
        InkApp::with_tablet_rx(
            Box::new(MockRecognizer),
            "mock".to_string(),
            model_choices(&src),
            0,
            Config::default(),
            DecodeOptions::default(),
            None,
        )
    }

    /// Simule une frame egui avec les événements d'input donnés, comme le
    /// fait le CentralPanel de l'app.
    fn run_frame(app: &mut InkApp, ctx: &egui::Context, events: Vec<egui::Event>) {
        run_frame_t(app, ctx, 1.0, events);
    }

    /// Idem avec un temps explicite (les timeouts touch/tablette dépendent du temps).
    fn run_frame_t(app: &mut InkApp, ctx: &egui::Context, time: f64, events: Vec<egui::Event>) {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(time),
            events,
            ..Default::default()
        };
        let mut output = ctx.run_ui(raw, |ui| {
            let (response, _painter) =
                ui.allocate_painter(ui.available_size(), egui::Sense::drag());
            let now = ui.input(|i| i.time);
            let rect = response.rect;
            app.handle_pointer_input(ui, rect, now);
            app.handle_tablet_events(ui.ctx(), rect, now);
        });
        // Hors écran, personne n'applique les deltas de textures (fonts...) :
        // on les vide pour éviter le panic au drop.
        output.textures_delta.clear();
    }

    fn ptr_button(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        }
    }

    fn touch_event(phase: egui::TouchPhase, pos: egui::Pos2) -> egui::Event {
        egui::Event::Touch {
            device_id: egui::TouchDeviceId(0),
            id: egui::TouchId(1),
            phase,
            pos,
            force: Some(1.0),
        }
    }

    #[test]
    fn hover_souris_seul_ne_trace_pas() {
        let ctx = egui::Context::default();
        let mut app = app_test();
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(egui::pos2(400.0, 300.0))]);
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(egui::pos2(500.0, 400.0))]);
        assert!(app.current.is_none(), "un stroke a été créé en hover");
        assert!(app.strokes.is_empty());
    }

    /// Régression « la souris trace sans clic » : après un clic-maintient-relâche
    /// DANS le canvas, un simple mouvement de souris (hover) ne doit ni rouvrir
    /// un stroke ni ajouter de points au stroke archivé.
    #[test]
    fn hover_apres_clic_dans_le_canvas_ne_trace_pas() {
        let ctx = egui::Context::default();
        let mut app = app_test();
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
                ptr_button(egui::pos2(400.0, 300.0), true),
            ],
        );
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(egui::pos2(450.0, 320.0))],
        );
        run_frame(
            &mut app,
            &ctx,
            vec![ptr_button(egui::pos2(450.0, 320.0), false)],
        );
        assert_eq!(app.strokes.len(), 1, "le clic doit archiver exactement 1 stroke");
        let n = app.strokes[0].points.len();
        // hover après le release
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(egui::pos2(500.0, 350.0))]);
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(egui::pos2(550.0, 370.0))]);
        assert!(app.current.is_none(), "le hover a rouvert un stroke");
        assert_eq!(app.strokes.len(), 1);
        assert_eq!(app.strokes[0].points.len(), n, "le hover a ajouté des points au stroke archivé");
    }

    #[test]
    fn clic_maintenu_puis_release_archive_un_stroke() {
        let ctx = egui::Context::default();
        let mut app = app_test();
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
                ptr_button(egui::pos2(400.0, 300.0), true),
            ],
        );
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(egui::pos2(450.0, 320.0))],
        );
        assert!(app.current.is_some(), "pas de stroke en cours pendant le clic");
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(460.0, 330.0)),
                ptr_button(egui::pos2(460.0, 330.0), false),
            ],
        );
        assert!(app.current.is_none(), "stroke non terminé au release");
        assert_eq!(app.strokes.len(), 1);
        assert!(app.strokes[0].points.len() >= 2);
    }

    #[test]
    fn touch_actif_ne_fait_pas_tracer_la_souris_en_hover() {
        // Un Touch Start est reçu (contact tactile) ; puis la SOURIS bouge en
        // hover (aucun bouton enfoncé) : elle ne doit rien ajouter au stroke.
        let ctx = egui::Context::default();
        let mut app = app_test();
        run_frame(
            &mut app,
            &ctx,
            vec![touch_event(egui::TouchPhase::Start, egui::pos2(400.0, 300.0))],
        );
        assert!(app.current.is_some(), "le touch start doit créer un stroke");
        let p0 = app.current.as_ref().unwrap().points[0];
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(egui::pos2(700.0, 550.0))],
        );
        let cur = app.current.as_ref().expect("stroke touch en cours");
        let last = *cur.points.last().unwrap();
        assert!(
            (last.x - p0.x).abs() < 0.5 && (last.y - p0.y).abs() < 0.5,
            "la souris a tracé en hover pendant un touch actif: p0={p0:?} last={last:?}"
        );
    }

    #[test]
    fn utc_slug_format_date_heure() {
        let s = utc_slug();
        // "2026-11-25-161530" : 17 caractères, tirets en 4, 7, 10
        assert_eq!(s.len(), 17, "slug={s}");
        assert!(
            s.chars().enumerate().all(|(i, c)| i == 4 || i == 7 || i == 10 || c.is_ascii_digit()),
            "slug={s}"
        );
    }

    #[test]
    fn export_inkml_ecrit_un_fichier_valide() {
        let dir = std::path::Path::new("/tmp/ecriture-rs-test-export");
        let _ = std::fs::remove_dir_all(dir);
        let mut s = Stroke::new();
        s.push(Point { x: 1.0, y: 2.0, t: 0.5, pressure: 0.7 });
        s.push(Point { x: 3.0, y: 4.0, t: 0.6, pressure: 0.9 });
        let path = export_inkml_to(dir, &[s], "héllo <monde>").unwrap();
        assert!(path.exists());
        assert!(path.file_name().unwrap().to_string_lossy().starts_with("ink-"));
        assert!(path.to_string_lossy().ends_with(".inkml"));
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("<trace id=\"0\">1 2 0.5 0.7, 3 4 0.6 0.9</trace>"));
        assert!(content.contains("label=\"héllo &lt;monde&gt;\""));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Écrit un InkML de démo dans /tmp/ecriture-rs-demo (validation externe
    /// du XML, ex. avec un parser InkML).
    /// `cargo test --bin ecriture-rs -- --ignored export_inkml_demo`
    #[test]
    #[ignore]
    fn export_inkml_demo_dans_tmp() {
        let mut s = Stroke::new();
        for i in 0..20 {
            s.push(Point {
                x: i as f32 * 4.0,
                y: 40.0 + (i as f32 * 0.3).sin() * 20.0,
                t: i as f64 * 0.016,
                pressure: 0.8,
            });
        }
        let path =
            export_inkml_to(std::path::Path::new("/tmp/ecriture-rs-demo"), &[s], "démo & <test>")
                .unwrap();
        eprintln!("inkml demo -> {}", path.display());
    }

    /// Bug réel (Wayland) : après un contact stylet, winit envoie Touch Start
    /// (+ parfois un PointerButton pressé émulé) mais le End / le release
    /// peuvent ne jamais arriver. `pointer.any_down()` reste alors bloqué à
    /// true et la souris traçait en continu en hover. Le tracé souris doit
    /// reposer sur un vrai clic (press) de la souris, et le touch bloqué doit
    /// être terminé automatiquement.
    #[test]
    fn apres_stylet_la_souris_ne_trace_plus_en_hover() {
        let ctx = egui::Context::default();
        let mut app = app_test();
        // Frame 1 (t=1.0) : le stylet touche l'écran -> Touch Start + PointerButton
        // pressé émulé dans la même frame.
        run_frame_t(
            &mut app,
            &ctx,
            1.0,
            vec![
                touch_event(egui::TouchPhase::Start, egui::pos2(400.0, 300.0)),
                ptr_button(egui::pos2(400.0, 300.0), true),
            ],
        );
        assert!(app.current.is_some(), "le touch start doit créer un stroke");
        assert!(
            !app.mouse_down,
            "le contact stylet ne doit pas activer le tracé souris"
        );
        // Frame 2 (t=1.1) : le release du stylet n'arrive jamais ; la souris
        // bouge en hover -> aucun point ne doit être ajouté au stroke.
        run_frame_t(
            &mut app,
            &ctx,
            1.1,
            vec![egui::Event::PointerMoved(egui::pos2(600.0, 500.0))],
        );
        let n = app.current.as_ref().map(|s| s.points.len()).unwrap_or(0);
        assert_eq!(
            n, 1,
            "la souris a tracé en hover après le stylet (points={n})"
        );
        // Frame 3 (t=3.0) : le touch bloqué est périmé (> 1 s sans événement),
        // puis un vrai clic souris démarre un nouveau stroke.
        run_frame_t(
            &mut app,
            &ctx,
            3.0,
            vec![
                egui::Event::PointerMoved(egui::pos2(500.0, 400.0)),
                ptr_button(egui::pos2(500.0, 400.0), true),
            ],
        );
        assert!(app.mouse_down, "le vrai clic souris doit activer mouse_down");
        assert!(!app.touch_active, "le touch bloqué doit être terminé");
        assert_eq!(app.strokes.len(), 1, "le stroke du stylet doit être archivé");
        // Frame 4 : maintient du clic, la souris trace.
        run_frame_t(
            &mut app,
            &ctx,
            3.1,
            vec![egui::Event::PointerMoved(egui::pos2(550.0, 420.0))],
        );
        let pts = app.current.as_ref().map(|s| s.points.len());
        assert!(
            pts.unwrap_or(0) >= 2,
            "pas de tracé pendant le clic-maintient (points={pts:?})"
        );
        // Frame 5 : relâchement -> le stroke souris est archivé.
        run_frame_t(
            &mut app,
            &ctx,
            3.2,
            vec![ptr_button(egui::pos2(550.0, 420.0), false)],
        );
        assert!(app.current.is_none(), "le stroke doit être fermé au release");
        assert_eq!(app.strokes.len(), 2);
        // Frame 6 : hover après le relâchement -> rien ne se passe.
        run_frame_t(
            &mut app,
            &ctx,
            3.3,
            vec![egui::Event::PointerMoved(egui::pos2(700.0, 550.0))],
        );
        assert!(app.current.is_none() && app.strokes.len() == 2);
    }

    /// Le pointeur quitte la fenêtre avec le bouton enfoncé (release hors
    /// fenêtre, non reçu) : au retour en hover, la souris ne doit pas tracer.
    #[test]
    fn release_hors_fenetre_ne_laisse_pas_de_trace_continue() {
        let ctx = egui::Context::default();
        let mut app = app_test();
        run_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
                ptr_button(egui::pos2(400.0, 300.0), true),
            ],
        );
        assert!(app.mouse_down && app.current.is_some());
        // Le curseur quitte la fenêtre (bouton encore enfoncé) : egui ne voit
        // pas le release, any_down() reste true, mais on coupe mouse_down.
        run_frame(&mut app, &ctx, vec![egui::Event::PointerGone]);
        assert!(!app.mouse_down, "PointerGone doit couper mouse_down");
        // Retour en hover dans le canvas : aucun point ajouté.
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(egui::pos2(500.0, 400.0))],
        );
        assert!(app.current.is_none(), "le stroke aurait dû être fermé");
        assert!(app.strokes.len() <= 1);
    }

    #[test]
    fn touch_start_puis_end_ne_laisse_pas_de_stroke_bloque() {
        let ctx = egui::Context::default();
        let mut app = app_test();
        run_frame(
            &mut app,
            &ctx,
            vec![touch_event(egui::TouchPhase::Start, egui::pos2(400.0, 300.0))],
        );
        run_frame(
            &mut app,
            &ctx,
            vec![touch_event(egui::TouchPhase::End, egui::pos2(400.0, 300.0))],
        );
        assert!(app.current.is_none());
        assert_eq!(app.strokes.len(), 1);
        // Après le End, un hover souris ne doit rien créer de plus.
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(egui::pos2(600.0, 500.0))],
        );
        assert!(app.current.is_none() && app.strokes.len() == 1);
    }

    // ---- Simulation du stylet lu via evdev (channel tablette) ----

    /// Reproduit le flux réel du stylet evdev : le thread de lecture envoie
    /// Down/Move/Up dans le channel entre les frames egui, et AUCUN événement
    /// winit n'arrive à egui pendant le tracé (d'où down=false et
    /// touch_active=false à chaque frame). Le stroke doit rester ouvert entre
    /// les frames et n'être archivé qu'au Up.
    #[test]
    fn stylet_evdev_trace_un_stroke_complet_entre_les_frames() {
        let ctx = egui::Context::default();
        let (tx, rx) = channel();
        let src = ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into());
        let mut app = InkApp::with_tablet_rx(
            Box::new(MockRecognizer),
            "mock".to_string(),
            model_choices(&src),
            0,
            Config::default(),
            DecodeOptions::default(),
            Some(rx),
        );
        // Frame 1 : Down au centre du canvas 800x600 -> (400, 300).
        tx.send(TabletEvent::Down {
            x: 0.5,
            y: 0.5,
            pressure: 1.0,
        })
        .unwrap();
        run_frame(&mut app, &ctx, vec![]);
        assert!(app.current.is_some(), "le Down doit ouvrir un stroke");
        assert!(app.tablet_active);
        // Frame 2 : Move, sans aucun événement egui (stylet evdev seul).
        tx.send(TabletEvent::Move {
            x: 0.55,
            y: 0.5,
            pressure: 1.0,
        })
        .unwrap();
        run_frame(&mut app, &ctx, vec![]);
        let n = app.current.as_ref().map(|s| s.points.len());
        assert!(
            n.unwrap_or(0) >= 2,
            "le stroke a été fermé prématurément après le Down (points={n:?})"
        );
        // Frame 3 : Move puis Up -> le stroke est archivé avec tous ses points.
        tx.send(TabletEvent::Move {
            x: 0.6,
            y: 0.55,
            pressure: 1.0,
        })
        .unwrap();
        tx.send(TabletEvent::Up).unwrap();
        run_frame(&mut app, &ctx, vec![]);
        assert!(app.current.is_none(), "le Up doit fermer le stroke");
        assert!(!app.tablet_active);
        assert_eq!(app.strokes.len(), 1);
        assert!(
            app.strokes[0].points.len() >= 3,
            "points={}",
            app.strokes[0].points.len()
        );
    }

    /// Test d'intégration : fait tourner le VRAI ui complet de l'app
    /// (`ui_inner`) dans un egui::Context, avec un channel tablette alimenté
    /// entre les frames (Down/Move/Up) et aucun événement winit — comme avec
    /// un vrai stylet lu en evdev. Vérifie que la trace est réellement rendue
    /// (lignes noires dans les shapes de sortie) pendant ET après le stroke.
    #[test]
    fn ui_complete_rend_la_trace_du_stylet_evdev() {
        let ctx = egui::Context::default();
        let (tx, rx) = channel();
        let src = ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into());
        let mut app = InkApp::with_tablet_rx(
            Box::new(MockRecognizer),
            "mock".to_string(),
            model_choices(&src),
            0,
            Config::default(),
            DecodeOptions::default(),
            Some(rx),
        );
        let raw = |t: f64| egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(t),
            ..Default::default()
        };
        let lignes_noires = |out: &egui::FullOutput| {
            out.shapes
                .iter()
                .filter(|cs| {
                    matches!(&cs.shape, egui::Shape::Path(p) if p.stroke.color == egui::epaint::ColorMode::Solid(egui::Color32::BLACK))
                })
                .count()
        };

        // Frame 1 : Down au centre (0.5, 0.5) -> (400, 300) dans le canvas.
        tx.send(TabletEvent::Down {
            x: 0.5,
            y: 0.5,
            pressure: 1.0,
        })
        .unwrap();
        let mut out = ctx.run_ui(raw(1.0), |ui| app.ui_inner(ui));
        out.textures_delta.clear();

        // Frame 2 : une série de Moves, sans aucun événement egui (stylet evdev).
        for i in 1..=10 {
            tx.send(TabletEvent::Move {
                x: 0.5 + 0.02 * i as f32,
                y: 0.5,
                pressure: 1.0,
            })
            .unwrap();
        }
        let mut out = ctx.run_ui(raw(1.1), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        let pts = app.current.as_ref().map(|s| s.points.len());
        assert!(
            pts.unwrap_or(0) >= 10,
            "le stroke en cours a perdu des points (points={pts:?})"
        );

        // Frame 3 : aucun nouvel événement -> le rendu affiche enfin les points
        // reçus à la frame 2 (le dessin précède le traitement de l'input).
        let mut out = ctx.run_ui(raw(1.2), |ui| app.ui_inner(ui));
        let n = lignes_noires(&out);
        out.textures_delta.clear();
        assert!(
            n >= 1,
            "aucune ligne noire rendue pendant le tracé stylet (n={n})"
        );

        // Frame 4 : Up -> le stroke est archivé mais la trace reste affichée.
        tx.send(TabletEvent::Up).unwrap();
        let mut out = ctx.run_ui(raw(1.3), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        let mut out = ctx.run_ui(raw(1.4), |ui| app.ui_inner(ui));
        let n = lignes_noires(&out);
        out.textures_delta.clear();
        assert!(n >= 1, "la trace doit rester affichée après le Up (n={n})");
        assert_eq!(app.strokes.len(), 1);
        assert!(
            app.strokes[0].points.len() >= 10,
            "points={}",
            app.strokes[0].points.len()
        );
    }

    /// Fenêtré : le stylet ne doit capturer que la zone physique de l'écran
    /// couverte par la fenêtre, pas l'écran entier. On simule un moniteur
    /// 2560x1440 et une fenêtre 800x600 posée en (1000, 200) sur l'écran.
    #[test]
    fn tablette_fenetre_ne_capture_que_la_zone_physique_de_la_fenetre() {
        let ctx = egui::Context::default();
        let (tx, rx) = channel();
        let src = ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into());
        let mut app = InkApp::with_tablet_rx(
            Box::new(MockRecognizer),
            "mock".to_string(),
            model_choices(&src),
            0,
            Config::default(),
            DecodeOptions::default(),
            Some(rx),
        );
        // Fenêtre 800x600 (points UI) posée à (1000, 200) sur un moniteur 2560x1440.
        let raw = |t: f64| egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            viewports: [(
                egui::ViewportId::ROOT,
                egui::ViewportInfo {
                    inner_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(1000.0, 200.0),
                        egui::vec2(800.0, 600.0),
                    )),
                    monitor_size: Some(egui::vec2(2560.0, 1440.0)),
                    ..Default::default()
                },
            )]
            .into_iter()
            .collect(),
            time: Some(t),
            ..Default::default()
        };

        // Hors de la fenêtre physique : x=0.1 -> 256 px écran < 1000 -> ignoré.
        tx.send(TabletEvent::Down {
            x: 0.1,
            y: 0.5,
            pressure: 1.0,
        })
        .unwrap();
        let mut out = ctx.run_ui(raw(1.0), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        assert!(
            app.current.is_none(),
            "hors fenêtre : aucun stroke ne doit s'ouvrir"
        );
        tx.send(TabletEvent::Up).unwrap();
        let mut out = ctx.run_ui(raw(1.1), |ui| app.ui_inner(ui));
        out.textures_delta.clear();

        // Dans la fenêtre : x=0.5 -> 1280 px écran -> UI x = 280 ;
        // y=0.3 -> 432 px écran -> UI y = 232 (dans le canvas central).
        tx.send(TabletEvent::Down {
            x: 0.5,
            y: 0.3,
            pressure: 1.0,
        })
        .unwrap();
        let mut out = ctx.run_ui(raw(1.2), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        assert!(
            app.current.is_some(),
            "dans la fenêtre : le stroke doit s'ouvrir"
        );
        tx.send(TabletEvent::Move {
            x: 0.55,
            y: 0.3,
            pressure: 1.0,
        })
        .unwrap();
        let mut out = ctx.run_ui(raw(1.3), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        tx.send(TabletEvent::Up).unwrap();
        let mut out = ctx.run_ui(raw(1.4), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        assert_eq!(app.strokes.len(), 1);
        let pts = &app.strokes[0].points;
        assert!(pts.len() >= 2, "points={}", pts.len());
        // Coordonnées relatives au canvas (rect.min = (8, 34) dans ce layout) :
        // x attendu = 280 - 8 = 272, y attendu = 232 - 34 = 198.
        assert!(
            (pts[0].x - 272.0).abs() < 1.0,
            "x canvas attendu 272, eu {}",
            pts[0].x
        );
        assert!(
            (pts[0].y - 198.0).abs() < 1.0,
            "y canvas attendu 198, eu {}",
            pts[0].y
        );
    }

    // ---- Record / replay d'input (--record-input / --replay-input) ----

    fn raw_frame(t: f64, events: Vec<egui::Event>) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(t),
            events,
            ..Default::default()
        }
    }

    fn tmp_record_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("ecriture-rs-{tag}-{}.jsonl", std::process::id()))
    }

    /// Un scénario souris enregistré via ui_inner (clic-maintient-relâche)
    /// doit produire exactement le même stroke en replay headless.
    #[test]
    fn record_puis_replay_reproduit_les_strokes_souris() {
        // Sanity : un RawInput avec des événements se sérialise bien en JSONL.
        let raw = raw_frame(
            1.0,
            vec![egui::Event::PointerMoved(egui::pos2(10.0, 20.0))],
        );
        let line = serde_json::to_string(&RecordedLine::Frame(raw)).expect("serialize RawInput");
        let back: RecordedLine = serde_json::from_str(&line).expect("deserialize RawInput");
        match back {
            RecordedLine::Frame(r) => assert_eq!(r.events.len(), 1),
            _ => panic!("mauvaise variante"),
        }

        let ctx = egui::Context::default();
        let path = tmp_record_path("souris");
        let _ = std::fs::remove_file(&path);
        let mut app = app_test();
        app.recorder = Some(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()));
        for (t, evs) in [
            (
                1.0,
                vec![
                    egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
                    ptr_button(egui::pos2(400.0, 300.0), true),
                ],
            ),
            (1.05, vec![egui::Event::PointerMoved(egui::pos2(450.0, 320.0))]),
            (
                1.1,
                vec![
                    egui::Event::PointerMoved(egui::pos2(460.0, 330.0)),
                    ptr_button(egui::pos2(460.0, 330.0), false),
                ],
            ),
        ] {
            let mut out = ctx.run_ui(raw_frame(t, evs), |ui| app.ui_inner(ui));
            out.textures_delta.clear();
        }
        app.flush_recorder();
        drop(app);
        let (app2, n) = replay_file(path.to_str().unwrap(), &Config::default()).unwrap();
        assert_eq!(n, 3, "3 frames enregistrées");
        assert_eq!(app2.strokes.len(), 1, "un stroke archivé après le clic");
        assert!(app2.strokes[0].points.len() >= 2);
        assert!(app2.current.is_none());
        let _ = std::fs::remove_file(&path);
    }

    /// Écrit un enregistrement de démo (clic-maintient-relâche) dans
    /// /tmp/ecriture-rs-demo-input.jsonl pour tester le CLI :
    /// `cargo test --bin ecriture-rs -- --ignored record_input_demo_dans_tmp`
    /// puis `cargo run -- --replay-input /tmp/ecriture-rs-demo-input.jsonl`
    #[test]
    #[ignore]
    fn record_input_demo_dans_tmp() {
        let ctx = egui::Context::default();
        let path = std::path::PathBuf::from("/tmp/ecriture-rs-demo-input.jsonl");
        let mut app = app_test();
        app.recorder = Some(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()));
        for (t, evs) in [
            (
                1.0,
                vec![
                    egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
                    ptr_button(egui::pos2(400.0, 300.0), true),
                ],
            ),
            (1.05, vec![egui::Event::PointerMoved(egui::pos2(450.0, 320.0))]),
            (
                1.1,
                vec![
                    egui::Event::PointerMoved(egui::pos2(460.0, 330.0)),
                    ptr_button(egui::pos2(460.0, 330.0), false),
                ],
            ),
        ] {
            let mut out = ctx.run_ui(raw_frame(t, evs), |ui| app.ui_inner(ui));
            out.textures_delta.clear();
        }
        app.flush_recorder();
        eprintln!("record demo -> {}", path.display());
    }

    /// Les événements tablette evdev (qui ne passent pas par winit) doivent
    /// aussi être enregistrés (lignes Tablet) et rejoués via le channel.
    #[test]
    fn record_puis_replay_reproduit_les_strokes_tablette() {
        let ctx = egui::Context::default();
        let path = tmp_record_path("tablette");
        let _ = std::fs::remove_file(&path);
        let (tx, rx) = channel();
        let src = ModelSource::Repo("Sachin-0001/crnn-iam-handwriting".into());
        let mut app = InkApp::with_tablet_rx(
            Box::new(MockRecognizer),
            "mock".to_string(),
            model_choices(&src),
            0,
            Config::default(),
            DecodeOptions::default(),
            Some(rx),
        );
        app.recorder = Some(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()));
        tx.send(TabletEvent::Down {
            x: 0.5,
            y: 0.5,
            pressure: 1.0,
        })
        .unwrap();
        let mut out = ctx.run_ui(raw_frame(1.0, vec![]), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        tx.send(TabletEvent::Move {
            x: 0.6,
            y: 0.5,
            pressure: 1.0,
        })
        .unwrap();
        let mut out = ctx.run_ui(raw_frame(1.1, vec![]), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        tx.send(TabletEvent::Up).unwrap();
        let mut out = ctx.run_ui(raw_frame(1.2, vec![]), |ui| app.ui_inner(ui));
        out.textures_delta.clear();
        app.flush_recorder();
        drop(app);
        let (app2, n) = replay_file(path.to_str().unwrap(), &Config::default()).unwrap();
        assert_eq!(n, 6, "3 frames egui + 3 batches tablette");
        assert_eq!(app2.strokes.len(), 1, "le stroke stylet doit être archivé");
        assert!(
            app2.strokes[0].points.len() >= 2,
            "points={}",
            app2.strokes[0].points.len()
        );
        let _ = std::fs::remove_file(&path);
    }
}
