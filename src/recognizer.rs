//! Inférence de reconnaissance d'écriture, 100 % locale et 100 % Rust :
//! le CRNN est chargé depuis un checkpoint PyTorch .pth (voir model.rs).

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use image::GrayImage;

use crate::model::Crnn;

/// Normalisation des pixels en entrée du modèle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Norm {
    /// 0..1, fond blanc = 1.0.
    ZeroOne,
    /// -1..1, encre noire = -1.0, fond blanc = 1.0.
    NegOneOne,
}

impl Norm {
    fn apply(self, v: f32) -> f32 {
        match self {
            Norm::ZeroOne => v,
            Norm::NegOneOne => v * 2.0 - 1.0,
        }
    }

    /// Nom lisible pour la trace du prétraitement (mode debug).
    pub fn name(self) -> &'static str {
        match self {
            Norm::ZeroOne => "0..1 (p/255)",
            Norm::NegOneOne => "-1..1 (p/127.5 - 1)",
        }
    }

    /// Plage de sortie de la normalisation.
    pub fn range(self) -> (f32, f32) {
        match self {
            Norm::ZeroOne => (0.0, 1.0),
            Norm::NegOneOne => (-1.0, 1.0),
        }
    }
}

/// `Send` : l'UI charge un autre modèle dans un thread d'arrière-plan et
/// renvoie le reconnaisseur via un channel.
pub trait Recognizer: Send {
    fn recognize(&mut self, img: &GrayImage) -> Result<String>;

    /// Dernière image effectivement envoyée au modèle (après redimensionnement
    /// à `input_h`), pour l'affichage debug. `None` pour le mock.
    fn last_input_image(&self) -> Option<&GrayImage> {
        None
    }

    /// Dernières features de trajectoire `[T, FEATURE_F]` effectivement
    /// envoyées au modèle online (positions normalisées px,py en tête), pour
    /// l'affichage debug. `None` pour les modèles image (aucune trajectoire).
    fn last_input_features(&self) -> Option<&[f32]> {
        None
    }

    /// Derniers logits `[T, C]` produits par le modèle à la dernière
    /// reconnaissance, avec le charset et l'index du blank — pour l'inspecteur
    /// de heatmap (mode debug, `logview::LogitsView`). Retourne
    /// `(data, T, C, charset, blank_id)`. `None` par défaut (mock, LR chiffres…).
    fn last_logits(&self) -> Option<(&[f32], usize, usize, &[char], usize)> {
        None
    }

    /// Dernier N-best décodé (hypothèses du beam CTC avant rescoring lexique ;
    /// `[(greedy, 0.0)]` en mode glouton) — pour la comparaison greedy/beam de
    /// l'inspecteur de logits. `None` par défaut.
    fn last_nbest(&self) -> Option<&[(String, f64)]> {
        None
    }

    /// Trace pas à pas du dernier beam CTC décodé (top-k à pas de temps
    /// échantillonnés, `wintrace::BeamStepTrace`) — journalisation du décodage
    /// pour le mode debug. `None` par défaut (mock, mode glouton…).
    fn last_beam_trace(&self) -> Option<&[crate::wintrace::BeamStepTrace]> {
        None
    }

    /// Trace des **sous-étapes** du prétraitement image (rendu brut → resize →
    /// normalisation, avec miniatures + histogrammes) à la dernière
    /// reconnaissance — pour l'inspecteur du pin « Rendu image » du graphe
    /// workflow (mode debug, `pintrace::RenderTrace`). `None` par défaut
    /// (modèles online : pas d'image, voir `last_input_features`).
    fn last_render_trace(&self) -> Option<&crate::pintrace::RenderTrace> {
        None
    }

    /// Reconnaissance de trajectoires (online). Par défaut : rendu en image
    /// puis `recognize` (baseline CRNN). Un modèle de séquences (LRU/transformer
    /// sur features [1, T, F]) surchargera cette méthode.
    fn recognize_strokes(&mut self, strokes: &[crate::ink::Stroke]) -> Result<String> {
        let img = crate::ink::render_to_image(strokes, 64);
        self.recognize(&img)
    }

    /// N-best (texte, log-probabilité CTC) pour des strokes, **avant** rescoring
    /// lexique — utilisé par la fusion tardive de plusieurs branches
    /// (`fusion::FusionRecognizer`). Par défaut : une seule hypothèse, le
    /// résultat de `recognize_strokes` avec un score nul (branche non scorée).
    /// Les modèles qui décodent en beam surchargent cette méthode pour
    /// exposer leur vraie liste N-best.
    fn recognize_strokes_nbest(&mut self, strokes: &[crate::ink::Stroke]) -> Result<Vec<(String, f64)>> {
        Ok(vec![(self.recognize_strokes(strokes)?, 0.0)])
    }

    /// Remplace les options de décodage **à chaud** (graphe workflow du mode
    /// debug : étapes activables/désactivables). Par défaut : ignoré.
    fn set_decode_options(&mut self, _opts: &DecodeOptions) {}

    /// Active/désactive le classifieur de chiffres isolés (reconnaissance
    /// hybride). Par défaut : ignoré.
    fn set_digits_active(&mut self, _on: bool) {}

    /// Active/désactive la segmentation en mots. Par défaut : ignoré.
    fn set_word_seg_active(&mut self, _on: bool) {}
}

/// Décodage glouton CTC : argmax par pas de temps, dédoublonnage,
/// suppression du blank (`blank`, index 0 pour le CRNN IAM, dernier pour doctR).
pub fn ctc_greedy_decode(
    logits: &[f32],
    width: usize,
    height: usize,
    charset: &[char],
    blank: usize,
) -> String {
    let mut out = String::new();
    let mut prev = blank;
    for t in 0..width {
        let mut best = blank;
        let mut best_v = f32::MIN;
        for c in 0..height {
            let v = logits[t * height + c];
            if v > best_v {
                best_v = v;
                best = c;
            }
        }
        if best != blank && best != prev {
            if let Some(&ch) = charset.get(best) {
                out.push(ch);
            }
        }
        prev = best;
    }
    out
}

/// `logaddexp(a, b) = ln(e^a + e^b)`, stable (indispensable en log-space).
fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Décodage CTC par beam search (prefix beam) sur des log-probabilités
/// [T, C] (sortie log_softmax du modèle). Retourne les `nbest` meilleures
/// hypothèses (texte, log-probabilité CTC totale) triées par score décroissant.
/// Le beam interne garde au moins `max(beam_size, nbest)` préfixes.
pub fn ctc_beam_decode_nbest(
    logits: &[f32],
    width: usize,
    height: usize,
    charset: &[char],
    beam_size: usize,
    nbest: usize,
    blank: usize,
) -> Vec<(String, f64)> {
    ctc_beam_decode_nbest_lm(logits, width, height, charset, beam_size, nbest, blank, None)
}

/// Beam search CTC (prefix beam, Hwang/Graves) en **log-space**, avec
/// **shallow fusion d'un LM de caractères** optionnel — reprend
/// githubharald/CTCDecoder (`beam_search` + `apply_lm`) : chaque extension de
/// préfixe par un caractère `c` ajoute `lm_weight * ln P(c | dernier char)` au
/// score du beam ; en fin de beam, le score LM est normalisé par la longueur
/// du préfixe (`BeamList.normalize` de CTCDecoder) pour le classement final
/// des N-best. Le score retourné reste la log-probabilité CTC pure
/// (`logaddexp(pb, pnb)`), pour rester compatible avec `rescore_nbest`.
///
/// Pendant le beam, le tri se fait sur `logaddexp(pb, pnb) + lm` (brut, comme
/// CTCDecoder) ; en fin, sur `logaddexp(pb, pnb) + lm / len`.
pub fn ctc_beam_decode_nbest_lm(
    logits: &[f32],
    width: usize,
    height: usize,
    charset: &[char],
    beam_size: usize,
    nbest: usize,
    blank: usize,
    lm: Option<(&crate::charlm::CharLm, f64)>,
) -> Vec<(String, f64)> {
    beam_impl(logits, width, height, charset, beam_size, nbest, blank, lm, None)
}

/// Variante **tracée** de [`ctc_beam_decode_nbest_lm`] : journalise en plus le
/// top-k du beam à pas de temps échantillonnés (tous les `trace_every` pas et
/// au dernier), pour le débogage du décodage CTC (voir
/// `wintrace::BeamStepTrace`). Retourne `(N-best, trace pas à pas)` ; le N-best
/// est strictement identique à la version non tracée.
pub fn ctc_beam_decode_nbest_lm_traced(
    logits: &[f32],
    width: usize,
    height: usize,
    charset: &[char],
    beam_size: usize,
    nbest: usize,
    blank: usize,
    lm: Option<(&crate::charlm::CharLm, f64)>,
    trace_every: usize,
) -> (Vec<(String, f64)>, Vec<crate::wintrace::BeamStepTrace>) {
    let mut trace = Vec::new();
    let out = beam_impl(
        logits,
        width,
        height,
        charset,
        beam_size,
        nbest,
        blank,
        lm,
        Some((&mut trace, trace_every.max(1))),
    );
    (out, trace)
}

fn beam_impl(
    logits: &[f32],
    width: usize,
    height: usize,
    charset: &[char],
    beam_size: usize,
    nbest: usize,
    blank: usize,
    lm: Option<(&crate::charlm::CharLm, f64)>,
    mut trace: Option<(&mut Vec<crate::wintrace::BeamStepTrace>, usize)>,
) -> Vec<(String, f64)> {
    use std::collections::HashMap;
    // Entrée de beam en log-space : pb = chemins se terminant par blank,
    // pnb = chemins se terminant par un non-blank, lm = score LM accumulé.
    #[derive(Clone, Copy)]
    struct BE {
        pb: f64,
        pnb: f64,
        lm: f64,
    }
    let neg = f64::NEG_INFINITY;
    let beam_w = beam_size.max(nbest).max(1);
    let mut beam: HashMap<Vec<usize>, BE> = HashMap::new();
    beam.insert(Vec::new(), BE { pb: 0.0, pnb: neg, lm: 0.0 });
    for t in 0..width {
        let mut next: HashMap<Vec<usize>, BE> = HashMap::new();
        for (prefix, &e) in &beam {
            // blank -> préfixe inchangé
            let lp = logits[t * height + blank] as f64;
            if lp > -40.0 {
                let cur = next
                    .entry(prefix.clone())
                    .or_insert(BE { pb: neg, pnb: neg, lm: e.lm });
                cur.pb = logaddexp(cur.pb, logaddexp(e.pb, e.pnb) + lp);
            }
            for c in 0..height {
                if c == blank {
                    continue;
                }
                let lp = logits[t * height + c] as f64;
                if lp < -30.0 {
                    continue; // classe quasi impossible à ce pas de temps
                }
                let prev_char = prefix.last().and_then(|&i| charset.get(i).copied());
                let new_char = charset.get(c).copied();
                let lm_add = match (lm, new_char) {
                    (Some((l, w)), Some(ch)) => w * l.logp(prev_char, ch),
                    _ => 0.0,
                };
                if prefix.last() == Some(&c) {
                    // c identique au dernier caractère du préfixe : s'il était
                    // précédé d'un blank (pb), il forme un nouveau caractère
                    // identique (séparé par le blank) -> on étend (avec LM) ;
                    // sinon il est collé au précédent et absorbé -> préfixe
                    // inchangé (pas de nouveau caractère, pas de LM).
                    let mut ext = prefix.clone();
                    ext.push(c);
                    let cur = next
                        .entry(ext)
                        .or_insert(BE { pb: neg, pnb: neg, lm: e.lm + lm_add });
                    cur.pnb = logaddexp(cur.pnb, e.pb + lp);
                    let cur = next
                        .entry(prefix.clone())
                        .or_insert(BE { pb: neg, pnb: neg, lm: e.lm });
                    cur.pnb = logaddexp(cur.pnb, e.pnb + lp);
                } else {
                    let mut ext = prefix.clone();
                    ext.push(c);
                    let cur = next
                        .entry(ext)
                        .or_insert(BE { pb: neg, pnb: neg, lm: e.lm + lm_add });
                    cur.pnb = logaddexp(cur.pnb, logaddexp(e.pb, e.pnb) + lp);
                }
            }
        }
        // Tri intermédiaire : score brut CTC + LM (non normalisé), comme
        // CTCDecoder qui trie sur pr_total + pr_text à chaque pas de temps.
        let mut v: Vec<(Vec<usize>, BE)> = next.into_iter().collect();
        v.sort_by(|a, b| {
            let sa = logaddexp(a.1.pb, a.1.pnb) + a.1.lm;
            let sb = logaddexp(b.1.pb, b.1.pnb) + b.1.lm;
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        // Journalisation pas à pas du beam (mode debug) : top-k à ce pas de
        // temps, échantillonné tous les `every` pas + au dernier pas.
        if let Some((tr, every)) = trace.as_mut() {
            if t % *every == 0 || t + 1 == width {
                tr.push(crate::wintrace::BeamStepTrace {
                    t,
                    topk: v
                        .iter()
                        .take(5)
                        .map(|(p, e)| crate::wintrace::BeamHypothesis {
                            text: p.iter().filter_map(|&i| charset.get(i)).collect(),
                            score: logaddexp(e.pb, e.pnb),
                        })
                        .collect(),
                });
            }
        }
        beam = v.into_iter().take(beam_w).collect();
    }
    // Classement final des N-best : LM normalisé par la longueur du préfixe.
    let mut v: Vec<(Vec<usize>, BE)> = beam.into_iter().collect();
    v.sort_by(|a, b| {
        let sa = logaddexp(a.1.pb, a.1.pnb) + a.1.lm / a.0.len().max(1) as f64;
        let sb = logaddexp(b.1.pb, b.1.pnb) + b.1.lm / b.0.len().max(1) as f64;
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    v.truncate(nbest.max(1));
    v.into_iter()
        .map(|(p, e)| {
            let text = p.iter().filter_map(|&i| charset.get(i)).collect::<String>();
            (text, logaddexp(e.pb, e.pnb))
        })
        .collect()
}

/// Décodage CTC beam à une seule hypothèse (meilleur préfixe).
pub fn ctc_beam_decode(
    logits: &[f32],
    width: usize,
    height: usize,
    charset: &[char],
    beam_size: usize,
    blank: usize,
) -> String {
    ctc_beam_decode_nbest(logits, width, height, charset, beam_size, 1, blank)
        .into_iter()
        .next()
        .map(|(s, _)| s)
        .unwrap_or_default()
}

/// Rescoring N-best par un lexique (shallow fusion) : pour chaque hypothèse,
/// `score = logp_ctc / longueur + lm_weight * couverture_lexicale`, et on
/// renvoie la meilleure. `logp_ctc` est une somme de log-probabilités sur T
/// (toujours négative) ; diviser par la longueur de l'hypothèse compense les
/// différences de longueur entre candidats. La couverture lexicale vaut 0..1.
pub fn rescore_nbest(nbest: &[(String, f64)], lexicon: &crate::lexicon::Lexicon, lm_weight: f64) -> String {
    let mut best_text = nbest.first().map(|(s, _)| s.clone()).unwrap_or_default();
    let mut best_score = f64::MIN;
    for (text, ctc_logp) in nbest {
        let n = text.chars().count().max(1) as f64;
        let score = ctc_logp / n + lm_weight * lexicon.coverage(text);
        if score > best_score {
            best_score = score;
            best_text = text.clone();
        }
    }
    best_text
}

/// Options de décodage CTC + rescoring par lexique.
#[derive(Clone)]
pub struct DecodeOptions {
    /// Largeur du beam CTC (1 = décodage glouton).
    pub beam_size: usize,
    /// Nombre d'hypothèses N-best rescorées par le lexique.
    pub nbest: usize,
    /// Poids du lexique dans le rescoring (0.0 = lexique désactivé).
    pub lm_weight: f64,
    /// Lexique de langue ; `None` = pas de rescoring.
    pub lexicon: Option<crate::lexicon::Lexicon>,
    /// Poids du LM de caractères (shallow fusion pendant le beam CTC,
    /// inspiré de githubharald/CTCDecoder) ; 0.0 = désactivé.
    pub char_lm_weight: f64,
    /// LM de caractères ; `None` = construit depuis le lexique actif (si
    /// `char_lm_weight > 0`) au chargement du reconnaisseur.
    pub char_lm: Option<crate::charlm::CharLm>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            beam_size: 16,
            nbest: 8,
            lm_weight: 2.0,
            lexicon: Some(crate::lexicon::Lexicon::embedded_fr()),
            char_lm_weight: 0.4,
            char_lm: None,
        }
    }
}

/// Si `char_lm_weight > 0` et pas de LM fourni, construit le LM de caractères
/// depuis le lexique actif, restreint au charset du modèle.
pub(crate) fn ensure_char_lm(opts: &mut DecodeOptions, charset: &[char]) {
    if opts.char_lm.is_none() && opts.char_lm_weight > 0.0 {
        opts.char_lm = opts
            .lexicon
            .as_ref()
            .map(|lex| crate::charlm::CharLm::from_lexicon(lex, charset));
    }
}

/// Backend de modèle supporté.
pub enum Backend {
    /// CRNN "Sachin-0001" (CNN 7 convs + BiLSTM 256) : entrée [1, 1, H, W],
    /// hauteur fixe en gardant le ratio, norm 0..1 ou -1..1, blank = index 0.
    Sachin(Crnn),
    /// CRNN doctR mobilenet_v3_large : entrée [1, 3, H, W] à taille FIXE
    /// (resize sans garder le ratio), normalisation (x - mean) / std,
    /// blank = dernier index.
    Doctr {
        model: crate::doctr::DoctrCrnn,
        mean: [f32; 3],
        std: [f32; 3],
        input_w: u32,
    },
    /// PyLaIA LaiaCRNN (ex. Teklia/pylaia-rimes) : entrée [1, 1, 128, W],
    /// hauteur fixe 128 en gardant le ratio, image INVERSÉE puis /255
    /// (fond 0, encre 1), blank = index 0 (`<ctc>`).
    Pylaia(crate::pylaia::PylaiaCrnn),
}

/// Description textuelle de l'étape de rendu des strokes (pour la trace du
/// prétraitement en mode debug) : bbox, échelle, épaisseur du trait, image.
fn render_detail(strokes: &[crate::ink::Stroke], height: u32) -> String {
    let p = crate::ink::render_params(strokes, height);
    format!(
        "bbox {:.0}×{:.0} px · échelle ×{:.3} (ligne à 75 % de H={}) · trait {:.1} px (H/10) · lissage fenêtre 5 · image {}×{}",
        p.bbox.2 - p.bbox.0,
        p.bbox.3 - p.bbox.1,
        p.scale,
        height,
        p.thickness,
        p.width,
        p.height
    )
}

/// Reconnaissance via un CRNN chargé depuis un checkpoint torch.
/// Entrée : image grayscale prétraitée selon le backend. Sortie : logits [1, T, C].
pub struct CrnnRecognizer {
    backend: Backend,
    /// Index de la classe blank CTC (0 pour Sachin, num_classes-1 pour doctR).
    blank_id: usize,
    charset: Vec<char>,
    device: Device,
    input_h: u32,
    norm: Norm,
    opts: DecodeOptions,
    /// Image envoyée au modèle lors du dernier appel (après resize), pour le debug.
    last_input: Option<GrayImage>,
    /// Derniers logits `[T*C]` + dims produits par le modèle (inspecteur de
    /// logits en mode debug, `logview::LogitsView`).
    last_logits: Vec<f32>,
    last_t: usize,
    last_c: usize,
    /// Dernier N-best décodé (avant rescoring lexique ; `[(greedy, 0.0)]` en
    /// mode glouton) — comparaison greedy/beam de l'inspecteur.
    last_nbest: Vec<(String, f64)>,
    /// Image rendue brute (avant resize vers `input_h`) à la dernière
    /// reconnaissance — 1re sous-étape de la trace de prétraitement.
    last_raw: Option<GrayImage>,
    /// Détail de l'étape de rendu (bbox, échelle, trait) posé par
    /// `recognize_strokes` via `ink::render_params`.
    last_render_detail: String,
    /// Trace des sous-étapes du prétraitement (rendu → resize → normalisation)
    /// — inspecteur du pin « Rendu image » (`pintrace::RenderTrace`).
    last_trace: Option<crate::pintrace::RenderTrace>,
    /// Trace pas à pas du dernier beam CTC décodé (top-k échantillonné) —
    /// journalisation du décodage (`wintrace::BeamStepTrace`, mode debug).
    last_beam_trace: Vec<crate::wintrace::BeamStepTrace>,
}

impl CrnnRecognizer {
    /// Modèle "Sachin-0001" (IAM) depuis un .pth + vocab.json, options par défaut.
    pub fn new(
        pth_path: &Path,
        vocab_path: &Path,
        num_classes: usize,
        hidden_size: usize,
        input_h: u32,
        norm: Norm,
        device: &Device,
    ) -> Result<Self> {
        Self::with_options(
            pth_path,
            vocab_path,
            num_classes,
            hidden_size,
            input_h,
            norm,
            DecodeOptions::default(),
            device,
        )
    }

    /// Modèle "Sachin-0001" avec options de décodage explicites.
    pub fn with_options(
        pth_path: &Path,
        vocab_path: &Path,
        num_classes: usize,
        hidden_size: usize,
        input_h: u32,
        norm: Norm,
        opts: DecodeOptions,
        device: &Device,
    ) -> Result<Self> {
        let model = Crnn::load(pth_path, num_classes, hidden_size, device)
            .with_context(|| format!("chargement du modèle {}", pth_path.display()))?;
        let charset = crate::model::load_charset(vocab_path)?;
        if charset.len() != num_classes {
            anyhow::bail!(
                "vocab ({} classes) != num_classes du modèle ({})",
                charset.len(),
                num_classes
            );
        }
        let mut opts = opts;
        ensure_char_lm(&mut opts, &charset);
        Ok(Self {
            backend: Backend::Sachin(model),
            blank_id: 0,
            charset,
            device: device.clone(),
            input_h,
            norm,
            opts,
            last_input: None,
            last_logits: Vec::new(),
            last_t: 0,
            last_c: 0,
            last_nbest: Vec::new(),
            last_raw: None,
            last_render_detail: String::new(),
            last_trace: None,
            last_beam_trace: Vec::new(),
        })
    }

    /// Modèle doctR (ex. crnn_mobilenet_v3_large français) depuis un
    /// pytorch_model.bin + config.json doctR.
    pub fn with_doctr(
        pth_path: &Path,
        cfg: &crate::doctr::DoctrConfig,
        hidden_size: usize,
        input_h: u32,
        input_w: u32,
        opts: DecodeOptions,
        device: &Device,
    ) -> Result<Self> {
        let num_classes = cfg.vocab.chars().count() + 1; // + blank (dernier)
        let model = crate::doctr::DoctrCrnn::load(pth_path, num_classes, hidden_size, device)
            .with_context(|| format!("chargement du modèle doctR {}", pth_path.display()))?;
        let (charset, blank_id) = crate::doctr::doctr_charset(&cfg.vocab, num_classes);
        let mut opts = opts;
        ensure_char_lm(&mut opts, &charset);
        let mean = [
            cfg.mean.first().copied().unwrap_or(0.5),
            cfg.mean.get(1).copied().unwrap_or(0.5),
            cfg.mean.get(2).copied().unwrap_or(0.5),
        ];
        let std = [
            cfg.std.first().copied().unwrap_or(1.0),
            cfg.std.get(1).copied().unwrap_or(1.0),
            cfg.std.get(2).copied().unwrap_or(1.0),
        ];
        Ok(Self {
            backend: Backend::Doctr { model, mean, std, input_w },
            blank_id,
            charset,
            device: device.clone(),
            input_h,
            norm: Norm::NegOneOne, // inutilisé pour doctR
            opts,
            last_input: None,
            last_logits: Vec::new(),
            last_t: 0,
            last_c: 0,
            last_nbest: Vec::new(),
            last_raw: None,
            last_render_detail: String::new(),
            last_trace: None,
            last_beam_trace: Vec::new(),
        })
    }

    /// Modèle PyLaIA (ex. Teklia/pylaia-rimes) depuis un weights.ckpt +
    /// syms.txt. Hauteur d'entrée fixe (128 par défaut).
    pub fn with_pylaia(
        pth_path: &Path,
        syms_path: &Path,
        input_h: u32,
        opts: DecodeOptions,
        device: &Device,
    ) -> Result<Self> {
        let (charset, blank_id) = crate::pylaia::pylaia_charset(syms_path)?;
        let num_classes = charset.len();
        let model = crate::pylaia::PylaiaCrnn::load(pth_path, num_classes, 256, 3, device)
            .with_context(|| format!("chargement du modèle PyLaIA {}", pth_path.display()))?;
        let mut opts = opts;
        ensure_char_lm(&mut opts, &charset);
        Ok(Self {
            backend: Backend::Pylaia(model),
            blank_id,
            charset,
            device: device.clone(),
            input_h,
            norm: Norm::ZeroOne, // inutilisé pour pylaia
            opts,
            last_input: None,
            last_logits: Vec::new(),
            last_t: 0,
            last_c: 0,
            last_nbest: Vec::new(),
            last_raw: None,
            last_render_detail: String::new(),
            last_trace: None,
            last_beam_trace: Vec::new(),
        })
    }

    /// N-best brut (avant rescoring lexique) d'une séquence de log-probabilités
    /// [T, C] : beam CTC avec shallow fusion du LM de caractères si activé.
    /// Les scores retournés sont les log-probabilités CTC pures. Utilisé par la
    /// fusion tardive (`recognize_strokes_nbest`) ; le beam vaut au moins 1 pour
    /// que le score soit une vraie log-prob même en mode glouton.
    fn decode_nbest(&mut self, flat: &[f32], t: usize, c: usize) -> Vec<(String, f64)> {
        let lm = self
            .opts
            .char_lm
            .as_ref()
            .map(|l| (l, self.opts.char_lm_weight));
        if self.opts.beam_size > 1 {
            // Beam tracée : journalise le top-k du beam par pas de temps
            // échantillonnés pour le mode debug (`last_beam_trace`).
            let (nbest, trace) = ctc_beam_decode_nbest_lm_traced(
                flat,
                t,
                c,
                &self.charset,
                self.opts.beam_size.max(1),
                self.opts.nbest.max(1),
                self.blank_id,
                lm,
                4,
            );
            self.last_beam_trace = trace;
            nbest
        } else {
            self.last_beam_trace.clear();
            ctc_beam_decode_nbest_lm(
                flat,
                t,
                c,
                &self.charset,
                1,
                self.opts.nbest.max(1),
                self.blank_id,
                lm,
            )
        }
    }

    /// Décodage d'une séquence de log-probabilités [T, C] : beam CTC N-best
    /// (avec shallow fusion du LM de caractères si activé) puis rescoring
    /// par le lexique de mots si activé. Mémorise le N-best décodé
    /// (`last_nbest`) pour l'inspecteur de logits (debug).
    fn decode(&mut self, flat: &[f32], t: usize, c: usize) -> String {
        if self.opts.beam_size <= 1 {
            let g = ctc_greedy_decode(flat, t, c, &self.charset, self.blank_id);
            self.last_nbest = vec![(g.clone(), 0.0)];
            self.last_beam_trace.clear();
            return g;
        }
        let nbest = self.decode_nbest(flat, t, c);
        self.last_nbest = nbest.clone();
        match &self.opts.lexicon {
            Some(lex) if self.opts.lm_weight > 0.0 && nbest.len() > 1 => {
                rescore_nbest(&nbest, lex, self.opts.lm_weight)
            }
            _ => nbest.into_iter().next().map(|(s, _)| s).unwrap_or_default(),
        }
    }

    /// Mémorise la trace du prétraitement (sous-étapes rendu → resize →
    /// normalisation, avec miniatures + histogrammes) pour l'inspecteur du
    /// pin « Rendu image » du graphe workflow (mode debug,
    /// `pintrace::RenderTrace`).
    fn record_preproc(
        &mut self,
        raw: &GrayImage,
        resized: &GrayImage,
        resize_desc: String,
        norm_desc: String,
        data: &[f32],
    ) {
        use crate::pintrace::{RenderStep, RenderTrace};
        self.last_raw = Some(raw.clone());
        let (lo, hi, moy) = crate::pintrace::f32_stats(data);
        self.last_trace = Some(RenderTrace {
            steps: vec![
                RenderStep::new(
                    "rendu strokes → image brute",
                    self.last_render_detail.clone(),
                    self.last_raw.clone(),
                ),
                RenderStep::new("resize → entrée modèle", resize_desc, Some(resized.clone())),
                RenderStep::new(
                    "normalisation",
                    format!("{norm_desc} · tenseur: min {lo:.3} · max {hi:.3} · moy {moy:.3}"),
                    None,
                ),
            ],
        });
    }

    /// Prétraitement + inférence sur une image : logits aplatis [T*C] + (T, C).
    /// Mémorise les logits (`last_logits`) pour l'inspecteur de heatmap (debug).
    fn forward_image(&mut self, img: &GrayImage) -> Result<(Vec<f32>, usize, usize)> {
        let input = self.image_to_tensor(img)?;
        let logits = match &self.backend {
            Backend::Sachin(m) => m.forward(&input).context("inférence CRNN")?,
            Backend::Doctr { model, .. } => model.forward(&input).context("inférence doctR")?,
            Backend::Pylaia(m) => m.forward(&input).context("inférence PyLaIA")?,
        };
        // logits [1, T, C]
        let dims = logits.dims();
        let (t, c) = (dims[1], dims[2]);
        let flat = logits
            .flatten_all()
            .context("aplatissement des logits")?
            .to_vec1::<f32>()
            .context("conversion f32")?;
        self.last_logits = flat.clone();
        self.last_t = t;
        self.last_c = c;
        Ok((flat, t, c))
    }

    fn image_to_tensor(&mut self, img: &GrayImage) -> Result<Tensor> {
        match &self.backend {
            Backend::Sachin(_) => {
                // Redimensionne à hauteur fixe en gardant les proportions, comme
                // le prétraitement officiel du modèle (PIL BILINEAR + round).
                // Filtre bilinéaire (Triangle) : Lanczos3 créait des artefacts
                // de ringing sur les bords nets noir/blanc du rendu de strokes.
                let ratio = self.input_h as f32 / img.height() as f32;
                let w = ((img.width() as f32 * ratio).round() as u32).max(1);
                let resized = image::imageops::resize(
                    img,
                    w,
                    self.input_h,
                    image::imageops::FilterType::Triangle,
                );
                let mut data = vec![0f32; (w * self.input_h) as usize];
                for (i, p) in resized.pixels().enumerate() {
                    data[i] = self.norm.apply(p.0[0] as f32 / 255.0);
                }
                self.last_input = Some(resized.clone());
                self.record_preproc(
                    img,
                    &resized,
                    format!(
                        "Triangle (bilinéaire) · {}×{} → {}×{} (ratio conservé, PIL BILINEAR)",
                        img.width(),
                        img.height(),
                        self.input_h,
                        w
                    ),
                    format!("{} · plage {:?}", self.norm.name(), self.norm.range()),
                    &data,
                );
                Tensor::from_vec(
                    data,
                    (1, 1, self.input_h as usize, w as usize),
                    &self.device,
                )
                .context("construction du tenseur d'entrée")
            }
            Backend::Doctr { mean, std, input_w, .. } => {
                // doctR : resize à taille FIXE (H, W) sans garder le ratio
                // (c'est ainsi que le modèle a été entraîné), 3 canaux
                // (gris répliqué), normalisation (x/255 - mean) / std.
                let (w, h) = (*input_w, self.input_h);
                let resized = image::imageops::resize(
                    img,
                    w,
                    h,
                    image::imageops::FilterType::Triangle, // torchvision Resize = BILINEAR
                );
                let hw = (w * h) as usize;
                let mut data = vec![0f32; 3 * hw];
                for (i, p) in resized.pixels().enumerate() {
                    let v = p.0[0] as f32 / 255.0;
                    for c in 0..3 {
                        data[c * hw + i] = (v - mean[c]) / std[c];
                    }
                }
                self.last_input = Some(resized.clone());
                self.record_preproc(
                    img,
                    &resized,
                    format!(
                        "Triangle (bilinéaire) · {}×{} → {}×{} (taille FIXE, 3 canaux gris répliqué)",
                        img.width(),
                        img.height(),
                        h,
                        w
                    ),
                    format!("(p/255 - mean)/std · mean {mean:?} · std {std:?}"),
                    &data,
                );
                Tensor::from_vec(data, (1, 3, h as usize, w as usize), &self.device)
                    .context("construction du tenseur d'entrée")
            }
            Backend::Pylaia(_) => {
                // PyLaIA : resize hauteur fixe en gardant le ratio (LANCZOS),
                // image INVERSÉE (fond 0, encre 1) puis /255 -> [0, 1].
                let ratio = self.input_h as f32 / img.height() as f32;
                let w = ((img.width() as f32 * ratio).round() as u32).max(1);
                let resized = image::imageops::resize(
                    img,
                    w,
                    self.input_h,
                    image::imageops::FilterType::Lanczos3,
                );
                let mut data = vec![0f32; (w * self.input_h) as usize];
                for (i, p) in resized.pixels().enumerate() {
                    data[i] = (255 - p.0[0]) as f32 / 255.0;
                }
                self.last_input = Some(resized.clone());
                self.record_preproc(
                    img,
                    &resized,
                    format!(
                        "Lanczos3 · {}×{} → {}×{} (ratio conservé)",
                        img.width(),
                        img.height(),
                        self.input_h,
                        w
                    ),
                    "inversion (255 - p)/255 · plage (0.0, 1.0) · fond 0, encre 1".to_string(),
                    &data,
                );
                Tensor::from_vec(
                    data,
                    (1, 1, self.input_h as usize, w as usize),
                    &self.device,
                )
                .context("construction du tenseur d'entrée")
            }
        }
    }
}

impl Recognizer for CrnnRecognizer {
    fn recognize(&mut self, img: &GrayImage) -> Result<String> {
        let (flat, t, c) = self.forward_image(img)?;
        Ok(self.decode(&flat, t, c))
    }

    fn recognize_strokes(&mut self, strokes: &[crate::ink::Stroke]) -> Result<String> {
        // Rendu à 2x la hauteur d'entrée : le resize bilinéaire final dans
        // image_to_tensor fait alors un vrai anti-aliasing (comme une image
        // scannée), au lieu d'un double rééchantillonnage dur 64 -> 32.
        let h = self.input_h * 2;
        self.last_render_detail = render_detail(strokes, h);
        let img = crate::ink::render_to_image(strokes, h);
        self.recognize(&img)
    }

    fn recognize_strokes_nbest(&mut self, strokes: &[crate::ink::Stroke]) -> Result<Vec<(String, f64)>> {
        // Même rendu que `recognize_strokes`, mais on récupère le N-best brut
        // (avant rescoring lexique) pour la fusion tardive.
        let h = self.input_h * 2;
        self.last_render_detail = render_detail(strokes, h);
        let img = crate::ink::render_to_image(strokes, h);
        let (flat, t, c) = self.forward_image(&img)?;
        Ok(self.decode_nbest(&flat, t, c))
    }

    fn last_input_image(&self) -> Option<&GrayImage> {
        self.last_input.as_ref()
    }

    fn last_render_trace(&self) -> Option<&crate::pintrace::RenderTrace> {
        self.last_trace.as_ref()
    }

    fn last_logits(&self) -> Option<(&[f32], usize, usize, &[char], usize)> {
        if self.last_logits.is_empty() {
            None
        } else {
            Some((
                &self.last_logits,
                self.last_t,
                self.last_c,
                &self.charset,
                self.blank_id,
            ))
        }
    }

    fn last_nbest(&self) -> Option<&[(String, f64)]> {
        if self.last_nbest.is_empty() {
            None
        } else {
            Some(&self.last_nbest)
        }
    }

    fn last_beam_trace(&self) -> Option<&[crate::wintrace::BeamStepTrace]> {
        if self.last_beam_trace.is_empty() {
            None
        } else {
            Some(&self.last_beam_trace)
        }
    }

    fn set_decode_options(&mut self, opts: &DecodeOptions) {
        let mut o = opts.clone();
        // Garde le LM de caractères déjà construit (restreint au charset) si
        // les nouvelles options n'en fournissent pas.
        if o.char_lm.is_none() {
            o.char_lm = self.opts.char_lm.clone();
        }
        ensure_char_lm(&mut o, &self.charset);
        self.opts = o;
    }
}

/// Bouchon pour faire tourner l'UI sans modèle (renvoie une chaîne factice).
pub struct MockRecognizer;

impl Recognizer for MockRecognizer {
    fn recognize(&mut self, _img: &GrayImage) -> Result<String> {
        Ok("[reconnaissance simulée]".to_string())
    }
}

/// Reconnaissance d'un chiffre isolé (0-9) par le classifieur de régression
/// logistique softmax entraîné sur MNIST (src/digits.rs, inspiré de
/// sktan888/handwriting_recognition_logistic_regression). Backend autonome,
/// sélectionnable dans le menu de l'UI : l'entrée est rendue (ou redimensionnée)
/// en 28x28.
pub struct DigitRecognizer {
    clf: crate::digits::DigitClassifier,
    /// Dernière image 28x28 envoyée au classifieur (debug UI).
    last_input: Option<GrayImage>,
}

impl DigitRecognizer {
    pub fn new(clf: crate::digits::DigitClassifier) -> Self {
        Self {
            clf,
            last_input: None,
        }
    }

    /// Classifieur embarqué (`assets/digits-lr.f32`).
    pub fn embedded() -> Self {
        Self::new(crate::digits::DigitClassifier::embedded())
    }
}

impl Recognizer for DigitRecognizer {
    fn recognize(&mut self, img: &GrayImage) -> Result<String> {
        let small = image::imageops::resize(
            img,
            crate::digits::MNIST_SIZE,
            crate::digits::MNIST_SIZE,
            image::imageops::FilterType::Triangle,
        );
        self.last_input = Some(small.clone());
        let (d, _proba, _all) = self.clf.predict(&small);
        Ok(d.to_string())
    }

    fn recognize_strokes(&mut self, strokes: &[crate::ink::Stroke]) -> Result<String> {
        let img = crate::digits::render_strokes_28(strokes);
        self.last_input = Some(img.clone());
        let (d, _proba, _all) = self.clf.predict(&img);
        Ok(d.to_string())
    }

    fn last_input_image(&self) -> Option<&GrayImage> {
        self.last_input.as_ref()
    }
}

/// Reconnaissance hybride CRNN + classifieur de chiffres isolés : quand les
/// strokes forment un seul glyphe compact (`digits::looks_like_single_glyph`),
/// le LR-MNIST prédit un chiffre ; si sa confiance softmax >= `digit_threshold`,
/// c'est le résultat, sinon on retombe sur le reconnaisseur interne (CRNN,
/// lignes de texte). Améliore la détection des chiffres isolés (dates,
/// montants, numéros) où le CRNN confond 1/l, 0/O, 5/S...
pub struct HybridRecognizer {
    inner: Box<dyn Recognizer>,
    digits: Option<crate::digits::DigitClassifier>,
    digit_threshold: f32,
    /// Chiffres activables/désactivables à chaud (graphe workflow du mode debug).
    digits_on: bool,
}

impl HybridRecognizer {
    pub fn new(
        inner: Box<dyn Recognizer>,
        digits: Option<crate::digits::DigitClassifier>,
        digit_threshold: f32,
    ) -> Self {
        Self {
            inner,
            digits,
            digit_threshold,
            digits_on: true,
        }
    }

    /// Le classifieur de chiffres est-il actif ?
    pub fn digits_active(&self) -> bool {
        self.digits.is_some() && self.digits_on
    }

    pub fn digit_threshold(&self) -> f32 {
        self.digit_threshold
    }
}

impl Recognizer for HybridRecognizer {
    fn recognize(&mut self, img: &GrayImage) -> Result<String> {
        // Image fournie telle quelle (ligne de texte) : pas d'heuristique de
        // glyphe possible -> le reconnaisseur interne.
        self.inner.recognize(img)
    }

    fn recognize_strokes(&mut self, strokes: &[crate::ink::Stroke]) -> Result<String> {
        if self.digits_on {
            if let Some(clf) = &self.digits {
                if crate::digits::looks_like_single_glyph(strokes) {
                    let img = crate::digits::render_strokes_28(strokes);
                    let (digit, proba, _all) = clf.predict(&img);
                    if proba >= self.digit_threshold {
                        return Ok(digit.to_string());
                    }
                }
            }
        }
        self.inner.recognize_strokes(strokes)
    }

    fn recognize_strokes_nbest(&mut self, strokes: &[crate::ink::Stroke]) -> Result<Vec<(String, f64)>> {
        // En fusion tardive, la branche image doit exposer le N-best du modèle
        // de ligne (CRNN), pas le routage glyphe isolé -> chiffres LR.
        self.inner.recognize_strokes_nbest(strokes)
    }

    fn last_input_image(&self) -> Option<&GrayImage> {
        self.inner.last_input_image()
    }

    fn last_input_features(&self) -> Option<&[f32]> {
        self.inner.last_input_features()
    }

    fn last_logits(&self) -> Option<(&[f32], usize, usize, &[char], usize)> {
        self.inner.last_logits()
    }

    fn last_nbest(&self) -> Option<&[(String, f64)]> {
        self.inner.last_nbest()
    }

    fn last_beam_trace(&self) -> Option<&[crate::wintrace::BeamStepTrace]> {
        self.inner.last_beam_trace()
    }

    fn last_render_trace(&self) -> Option<&crate::pintrace::RenderTrace> {
        self.inner.last_render_trace()
    }

    fn set_decode_options(&mut self, opts: &DecodeOptions) {
        self.inner.set_decode_options(opts);
    }

    fn set_digits_active(&mut self, on: bool) {
        self.digits_on = on;
    }

    fn set_word_seg_active(&mut self, on: bool) {
        self.inner.set_word_seg_active(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Construit des logits [T, C] où chaque pas de temps favorise un classe.
    fn logits_from_path(path: &[usize], n_classes: usize) -> Vec<f32> {
        let mut v = vec![-10.0f32; path.len() * n_classes];
        for (t, &c) in path.iter().enumerate() {
            v[t * n_classes + c] = 10.0;
        }
        v
    }

    #[test]
    fn ctc_decode_regles_blank_et_repetition() {
        // charset: 0=blank, 1='a', 2='b'
        let charset: Vec<char> = vec!['\u{0}', 'a', 'b'];
        // [a, a] -> "a" (répétition sans blank entre = 1 seul caractère en CTC)
        let l = logits_from_path(&[1, 1, 1], 3);
        assert_eq!(ctc_greedy_decode(&l, 3, 3, &charset, 0), "a");
        // [a, blank, a] -> "aa" (le blank sépare les deux 'a')
        let l = logits_from_path(&[1, 0, 1], 3);
        assert_eq!(ctc_greedy_decode(&l, 3, 3, &charset, 0), "aa");
        // [a, b, a] -> "aba"
        let l = logits_from_path(&[1, 2, 1], 3);
        assert_eq!(ctc_greedy_decode(&l, 3, 3, &charset, 0), "aba");
        // tout blank -> ""
        let l = logits_from_path(&[0, 0, 0], 3);
        assert_eq!(ctc_greedy_decode(&l, 3, 3, &charset, 0), "");
        // [b, blank, blank, a] -> "ba"
        let l = logits_from_path(&[2, 0, 0, 1], 3);
        assert_eq!(ctc_greedy_decode(&l, 4, 3, &charset, 0), "ba");
    }

    #[test]
    fn ctc_beam_decode_meme_regles_que_greedy() {
        let charset: Vec<char> = vec!['\u{0}', 'a', 'b'];
        // [a, a] -> "a" ; [a, blank, a] -> "aa" ; [a, b, a] -> "aba"
        for (path, attendu) in [
            (vec![1usize, 1, 1], "a"),
            (vec![1, 0, 1], "aa"),
            (vec![1, 2, 1], "aba"),
            (vec![0, 0, 0], ""),
        ] {
            let l = logits_from_path(&path, 3);
            assert_eq!(ctc_beam_decode(&l, path.len(), 3, &charset, 8, 0), attendu);
        }
    }

    #[test]
    fn logaddexp_stable() {
        assert_eq!(logaddexp(f64::NEG_INFINITY, 3.0), 3.0);
        assert_eq!(logaddexp(3.0, f64::NEG_INFINITY), 3.0);
        assert!((logaddexp(0.0, 0.0) - 2f64.ln()).abs() < 1e-12);
        // pas de sous-flux avec de très petits log-probs
        assert!((logaddexp(-1000.0, -1001.0) - (-1000.0 + (1.0 + (-1f64).exp()).ln())).abs() < 1e-9);
    }

    #[test]
    fn beam_lm_char_fait_pencher_vers_le_bigram_vu() {
        // charset: 0=blank, 1='a', 2='b', 3='c'
        let charset: Vec<char> = vec!['\u{0}', 'a', 'b', 'c'];
        // LM jouet : seul "ab" a été vu -> P(b|a) = 1, P(c|a) = backoff faible.
        let lm = crate::charlm::CharLm::from_words(&["ab".to_string()], &charset);
        // t0: 'a' fort ; t1: 'c' un peu plus fort que 'b' en CTC pur ; t2: blank.
        let (t, c) = (3usize, 4usize);
        let mut l = vec![-10.0f32; t * c];
        l[0 * c + 1] = 0.0;
        l[1 * c + 3] = 0.0;
        l[1 * c + 2] = -0.1;
        l[2 * c + 0] = 0.0;
        // Sans LM : le CTC pur gagne -> "ac".
        let nbest = ctc_beam_decode_nbest_lm(&l, t, c, &charset, 8, 4, 0, None);
        assert_eq!(nbest[0].0, "ac");
        // Avec un LM suffisant : le bigram a->b vu fait gagner "ab".
        let nbest = ctc_beam_decode_nbest_lm(&l, t, c, &charset, 8, 4, 0, Some((&lm, 2.0)));
        assert_eq!(nbest[0].0, "ab");
        // Le score retourné reste la log-prob CTC pure (rescore_nbest inchangé).
        assert!(nbest[0].1 <= 0.0);
    }

    #[test]
    fn ensure_char_lm_construit_depuis_le_lexique() {
        let charset: Vec<char> = vec!['\u{0}', 'a', 'c', 'e', 'h', 'l', 't', ' '];
        let mut opts = DecodeOptions {
            char_lm_weight: 0.4,
            lexicon: Some(crate::lexicon::Lexicon::from_text("le\nchat\nle\n")),
            ..Default::default()
        };
        ensure_char_lm(&mut opts, &charset);
        let lm = opts.char_lm.as_ref().expect("LM construit depuis le lexique");
        assert!(lm.logp(Some('l'), 'e') > lm.logp(Some('l'), 'c'));
        // poids 0 -> pas de LM
        let mut opts2 = DecodeOptions { char_lm_weight: 0.0, ..opts.clone() };
        opts2.char_lm = None;
        ensure_char_lm(&mut opts2, &charset);
        assert!(opts2.char_lm.is_none());
        // pas de lexique -> pas de LM
        let mut opts3 = DecodeOptions { lexicon: None, ..opts.clone() };
        opts3.char_lm = None;
        ensure_char_lm(&mut opts3, &charset);
        assert!(opts3.char_lm.is_none());
    }

    #[test]
    fn ctc_beam_prefere_la_sequence_la_plus_probable() {
        // Deux hypothèses proches : "ab" (fort à t0/t1, faible à t2) vs "aab".
        // Le beam doit choisir "ab".
        let charset: Vec<char> = vec!['\u{0}', 'a', 'b'];
        let t = 3;
        let c = 3;
        let mut l = vec![-10.0f32; t * c];
        // t0: a fort
        l[0 * c + 1] = 0.0;
        // t1: b fort
        l[1 * c + 2] = 0.0;
        // t2: blank
        l[2 * c + 0] = 0.0;
        let s = ctc_beam_decode(&l, t, c, &charset, 8, 0);
        assert_eq!(s, "ab");
    }

    #[test]
    fn beam_trace_logue_les_topk_par_pas_sans_changer_le_nbest() {
        // charset: 0=blank, 1='a', 2='b' ; T=9 ; 'a' fort partout sauf t=4 ('b').
        let charset: Vec<char> = vec!['\u{0}', 'a', 'b'];
        let (t, c) = (9usize, 3usize);
        let mut l = vec![-10.0f32; t * c];
        for tt in 0..t {
            l[tt * c + 1] = 5.0;
        }
        l[4 * c + 2] = 6.0;
        let (nb_traced, trace) = ctc_beam_decode_nbest_lm_traced(&l, t, c, &charset, 8, 4, 0, None, 4);
        let nb_plain = ctc_beam_decode_nbest_lm(&l, t, c, &charset, 8, 4, 0, None);
        // la trace ne change pas le résultat du beam : mêmes textes, scores à
        // 1e-4 près (l'ordre d'itération du HashMap interne varie entre appels)
        assert_eq!(nb_traced.len(), nb_plain.len());
        for (a, b) in nb_traced.iter().zip(nb_plain.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-4, "scores {} vs {}", a.1, b.1);
        }
        // 'a' fort à chaque pas, 'b' fort à t=4 -> CTC "aba"
        assert_eq!(nb_traced[0].0, "aba");
        // trace aux pas échantillonnés 0, 4, 8 (tous les 4 + dernier)
        assert_eq!(trace.len(), 3);
        assert_eq!(trace[0].t, 0);
        assert_eq!(trace[1].t, 4);
        assert_eq!(trace[2].t, 8);
        // au pas 0 le top-1 est "a", au pas 4 (où 'b' domine) c'est "ab"
        assert_eq!(trace[0].topk[0].text, "a");
        assert_eq!(trace[1].topk[0].text, "ab");
        // topk trié par score décroissant (log-prob CTC)
        for step in &trace {
            assert!(step.topk.len() <= 5);
            for w in step.topk.windows(2) {
                assert!(w[0].score >= w[1].score);
            }
        }
    }

    #[test]
    fn rescore_nbest_prefere_le_mot_du_lexique() {
        let lex = crate::lexicon::Lexicon::from_text("le\nchat\nmange\n");
        // "le chot" a une meilleure log-prob CTC, mais "chat" est dans le
        // lexique : avec un poids LM suffisant, "le chat" gagne.
        let nbest = vec![
            ("le chot mange".to_string(), -4.0f64),
            ("le chat mange".to_string(), -4.5f64),
        ];
        assert_eq!(rescore_nbest(&nbest, &lex, 0.0), "le chot mange"); // LM off -> meilleur CTC
        assert_eq!(rescore_nbest(&nbest, &lex, 5.0), "le chat mange"); // LM on -> mot connu
    }

    #[test]
    fn rescore_nbest_sans_lexique_renvoie_le_top1() {
        let lex = crate::lexicon::Lexicon::from_text("");
        let nbest = vec![("abc".to_string(), -1.0), ("abd".to_string(), -2.0)];
        assert_eq!(rescore_nbest(&nbest, &lex, 10.0), "abc");
    }

    #[test]
    fn norm_neg1_bornes() {
        // blanc (255) -> +1.0, noir (0) -> -1.0, comme p/127.5 - 1 du handler officiel.
        assert_eq!(Norm::NegOneOne.apply(1.0), 1.0);
        assert_eq!(Norm::NegOneOne.apply(0.0), -1.0);
        assert_eq!(Norm::ZeroOne.apply(0.5), 0.5);
    }

    /// Stroke "1" : trait vertical isolé.
    fn stroke_vertical() -> Vec<crate::ink::Stroke> {
        use crate::ink::Point;
        let mut s = crate::ink::Stroke::new();
        for i in 0..=20 {
            let r = i as f32 / 20.0;
            s.push(Point {
                x: 50.0 + r * 4.0,
                y: 10.0 + r * 80.0,
                t: r as f64,
                pressure: 0.8,
            });
        }
        vec![s]
    }

    /// Stroke "mot" : longue ligne horizontale (plusieurs glyphes).
    fn stroke_mot() -> Vec<crate::ink::Stroke> {
        use crate::ink::Point;
        let mut s = crate::ink::Stroke::new();
        for i in 0..=40 {
            let r = i as f32 / 40.0;
            s.push(Point {
                x: 10.0 + r * 300.0,
                y: 50.0 + (r * 8.0).sin() * 5.0,
                t: r as f64,
                pressure: 0.8,
            });
        }
        vec![s]
    }

    #[test]
    fn hybride_glyphe_isole_passe_par_le_lr_mot_par_le_crnn() {
        // Seuil très bas : même avec des poids nuls (proba uniforme 0.1), le
        // LR répond un chiffre pour un glyphe isolé.
        let clf = crate::digits::DigitClassifier::embedded();
        let mut rec = HybridRecognizer::new(Box::new(MockRecognizer), Some(clf), 0.05);
        assert!(rec.digits_active());
        let out = rec.recognize_strokes(&stroke_vertical()).unwrap();
        assert_eq!(out.chars().count(), 1);
        assert!(out.chars().next().unwrap().is_ascii_digit(), "attendu un chiffre, reçu {out:?}");
        // Un "mot" (ligne longue) reste délégué au CRNN/mock.
        assert_eq!(rec.recognize_strokes(&stroke_mot()).unwrap(), "[reconnaissance simulée]");
    }

    #[test]
    fn hybride_sans_classifieur_delegue_toujours() {
        let mut rec = HybridRecognizer::new(Box::new(MockRecognizer), None, 0.85);
        assert!(!rec.digits_active());
        assert_eq!(rec.recognize_strokes(&stroke_vertical()).unwrap(), "[reconnaissance simulée]");
    }

    #[test]
    fn nbest_par_defaut_enveloppe_le_resultat_unique() {
        // Implémentation par défaut du trait : une seule hypothèse (score 0.0)
        // = le texte de `recognize_strokes`.
        let mut rec = MockRecognizer;
        let nb = rec.recognize_strokes_nbest(&stroke_vertical()).unwrap();
        assert_eq!(nb, vec![("[reconnaissance simulée]".to_string(), 0.0)]);
        // HybridRecognizer forward le N-best vers le reconnaisseur interne
        // (pas le routage glyphe isolé -> chiffres LR).
        let mut h = HybridRecognizer::new(Box::new(MockRecognizer), None, 0.85);
        let nb = h.recognize_strokes_nbest(&stroke_mot()).unwrap();
        assert_eq!(nb.len(), 1);
        assert_eq!(nb[0].0, "[reconnaissance simulée]");
    }

    #[test]
    fn digit_recognizer_reconnait_echantillons_mnist() {
        let mut rec = DigitRecognizer::embedded();
        let samples = crate::digits::embedded_samples();
        assert!(samples.len() >= 50);
        let mut ok = 0;
        for (label, px) in &samples {
            let img = GrayImage::from_fn(crate::digits::MNIST_SIZE, crate::digits::MNIST_SIZE, |x, y| {
                image::Luma([px[(y * crate::digits::MNIST_SIZE + x) as usize]])
            });
            if rec.recognize(&img).unwrap() == label.to_string() {
                ok += 1;
            }
        }
        let acc = ok as f32 / samples.len() as f32;
        assert!(acc >= 0.80, "accuracy DigitRecognizer {acc} < 0.80");
        // last_input_image exposé pour le debug
        assert!(rec.last_input_image().is_some());
    }

    fn levenshtein(a: &[char], b: &[char]) -> usize {
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        let mut cur = vec![0usize; b.len() + 1];
        for (i, &ca) in a.iter().enumerate() {
            cur[0] = i + 1;
            for (j, &cb) in b.iter().enumerate() {
                cur[j + 1] = (prev[j] + if ca == cb { 0 } else { 1 })
                    .min(prev[j + 1] + 1)
                    .min(cur[j] + 1);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        prev[b.len()]
    }

    /// Bench réel (à lancer explicitement) : évalue le pipeline complet
    /// (image -> resize bilinéaire h=32 -> norm [-1,1] -> CRNN -> CTC greedy)
    /// sur des échantillons IAM extraits dans /tmp/iam_samples (voir meta.json).
    /// Le modèle annonce CER ~ 0.126 sur le test set IAM-line.
    /// `cargo test -- --ignored --nocapture bench_iam`
    #[test]
    #[ignore]
    fn bench_iam_echantillons_reels() {
        let dir = std::path::Path::new("/tmp/iam_samples");
        if !dir.join("meta.json").exists() {
            eprintln!("skip: /tmp/iam_samples/meta.json absent");
            return;
        }
        let device = Device::Cpu;
        let (pth, vocab, config_json) =
            crate::model::download_model_files("Sachin-0001/crnn-iam-handwriting").unwrap();
        let mconfig: crate::model::ModelConfig =
            serde_json::from_str(&std::fs::read_to_string(config_json).unwrap()).unwrap();
        // Lexique anglais de calibration si dispo (les labels IAM sont en
        // anglais ; le lexique embarqué par défaut est français).
        let lex_en = std::path::Path::new("/tmp/lex20k.txt")
            .exists()
            .then(|| crate::lexicon::Lexicon::load(std::path::Path::new("/tmp/lex20k.txt")).unwrap());
        let mk = |opts: DecodeOptions| {
            CrnnRecognizer::with_options(
                &pth,
                &vocab,
                mconfig.num_classes.unwrap_or(80),
                mconfig.hidden_size.unwrap_or(256),
                mconfig.image_height.unwrap_or(32),
                Norm::NegOneOne,
                opts,
                &device,
            )
            .unwrap()
        };
        let mut rec_greedy = mk(DecodeOptions {
            beam_size: 1,
            nbest: 1,
            lm_weight: 0.0,
            lexicon: None,
            char_lm_weight: 0.0,
            char_lm: None,
        });
        let mut rec_beam = mk(DecodeOptions {
            beam_size: 16,
            nbest: 8,
            lm_weight: 0.0,
            lexicon: None,
            char_lm_weight: 0.0,
            char_lm: None,
        });
        // Calibration du poids LM sur plusieurs valeurs (lexique anglais, les
        // labels IAM étant en anglais).
        let weights = [0.5f64, 1.0, 2.0, 4.0, 8.0, 16.0];
        let mut recs_lm: Vec<(f64, CrnnRecognizer)> = weights
            .iter()
            .map(|&w| {
                (
                    w,
                    mk(DecodeOptions {
                        beam_size: 16,
                        nbest: 8,
                        lm_weight: w,
                        lexicon: lex_en.clone(),
                        char_lm_weight: 0.0,
                        char_lm: None,
                    }),
                )
            })
            .collect();
        let meta: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap())
                .unwrap();
        let mut cer_g = 0.0f64;
        let mut cer_b = 0.0f64;
        let mut cer_lm = vec![0.0f64; weights.len()];
        let mut n = 0usize;
        for m in &meta {
            let file = m["file"].as_str().unwrap();
            let label = m["label"].as_str().unwrap();
            let img = image::open(dir.join(file)).unwrap().to_luma8();
            let pred_g = rec_greedy.recognize(&img).unwrap();
            let pred_b = rec_beam.recognize(&img).unwrap();
            let lc: Vec<char> = label.chars().collect();
            let cer = |p: &str| {
                let pc: Vec<char> = p.chars().collect();
                levenshtein(&pc, &lc) as f64 / lc.len().max(1) as f64
            };
            let mut line = format!(
                "{file} greedy={:.3} beam={:.3}",
                cer(&pred_g),
                cer(&pred_b)
            );
            for (i, (_, rec)) in recs_lm.iter_mut().enumerate() {
                let p = rec.recognize(&img).unwrap();
                cer_lm[i] += cer(&p);
                line.push_str(&format!(" lm{}={:.3}", weights[i], cer(&p)));
            }
            println!("{line}\n  label: {label}\n  beam : {pred_b}");
            cer_g += cer(&pred_g);
            cer_b += cer(&pred_b);
            n += 1;
        }
        print!("CER moyen sur {n} échantillons: greedy={:.4} beam={:.4}", cer_g / n as f64, cer_b / n as f64);
        for (i, &w) in weights.iter().enumerate() {
            print!(" lm(w={w})={:.4}", cer_lm[i] / n as f64);
        }
        println!();
    }

    /// Bench FR réel (à lancer explicitement) : modèle PyLaIA français
    /// (~/modeles/pylaia-rimes/weights.ckpt, Teklia/pylaia-rimes) sur des
    /// lignes RIMES-2011 extraites dans /tmp/rimes_samples.
    /// Compare beam pur vs beam+lexique FR. Le modèle annonce CER ~4.5%.
    /// `cargo test --release -- --ignored --nocapture bench_rimes`
    #[test]
    #[ignore]
    fn bench_rimes_francais() {
        let dir = std::path::Path::new("/tmp/rimes_samples");
        let model_dir = std::path::Path::new("/home/lbonnier/modeles/pylaia-rimes");
        if !dir.join("meta.json").exists() || !model_dir.join("weights.ckpt").exists() {
            eprintln!("skip: /tmp/rimes_samples ou ~/modeles/pylaia-rimes absent");
            return;
        }
        let device = Device::Cpu;
        let mk = |lm_weight: f64| {
            CrnnRecognizer::with_pylaia(
                &model_dir.join("weights.ckpt"),
                &model_dir.join("syms.txt"),
                128,
                DecodeOptions {
                    beam_size: 16,
                    nbest: 8,
                    lm_weight,
                    lexicon: Some(crate::lexicon::Lexicon::embedded_fr()),
                    char_lm_weight: 0.0,
                    char_lm: None,
                },
                &device,
            )
            .unwrap()
        };
        let mut rec_beam = mk(0.0);
        let mut rec_lm = mk(2.0);
        let meta: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap())
                .unwrap();
        let mut cer_b = 0.0f64;
        let mut cer_lm = 0.0f64;
        let mut n = 0usize;
        for m in &meta {
            let file = m["file"].as_str().unwrap();
            let label = m["label"].as_str().unwrap();
            let img = image::open(dir.join(file)).unwrap().to_luma8();
            let pred_b = rec_beam.recognize(&img).unwrap();
            let pred_lm = rec_lm.recognize(&img).unwrap();
            let lc: Vec<char> = label.chars().collect();
            let cer = |p: &str| {
                let pc: Vec<char> = p.chars().collect();
                levenshtein(&pc, &lc) as f64 / lc.len().max(1) as f64
            };
            println!(
                "{file} beam={:.3} beam+lm={:.3}\n  label: {label}\n  beam : {pred_b}\n  lm   : {pred_lm}",
                cer(&pred_b),
                cer(&pred_lm),
            );
            cer_b += cer(&pred_b);
            cer_lm += cer(&pred_lm);
            n += 1;
        }
        println!(
            "CER moyen RIMES sur {n} lignes: beam={:.4} beam+lexiqueFR={:.4}",
            cer_b / n as f64,
            cer_lm / n as f64
        );
    }

    /// Demo visuelle (à lancer explicitement) : reconnaît des strokes
    /// synthétiques "IN" et sauve l'image exacte envoyée au modèle.
    /// `cargo test --release -- --ignored --nocapture dump_input_modele`
    #[test]
    #[ignore]
    fn dump_input_modele() {
        use crate::ink::{Point, Stroke};
        fn line(x0: f32, y0: f32, x1: f32, y1: f32, t0: f64) -> Stroke {
            let mut s = Stroke::new();
            for i in 0..=40 {
                let r = i as f32 / 40.0;
                s.push(Point {
                    x: x0 + r * (x1 - x0),
                    y: y0 + r * (y1 - y0),
                    t: t0 + r as f64 * 0.5,
                    pressure: 0.8,
                });
            }
            s
        }
        let strokes = vec![
            line(20.0, 10.0, 20.0, 70.0, 0.0),
            line(60.0, 70.0, 60.0, 10.0, 1.0),
            line(60.0, 10.0, 100.0, 70.0, 2.0),
            line(100.0, 70.0, 100.0, 10.0, 3.0),
        ];
        let device = Device::Cpu;
        let (pth, vocab, config_json) =
            crate::model::download_model_files("Sachin-0001/crnn-iam-handwriting").unwrap();
        let mconfig: crate::model::ModelConfig =
            serde_json::from_str(&std::fs::read_to_string(config_json).unwrap()).unwrap();
        let mut rec = CrnnRecognizer::new(
            &pth,
            &vocab,
            mconfig.num_classes.unwrap_or(80),
            mconfig.hidden_size.unwrap_or(256),
            mconfig.image_height.unwrap_or(32),
            Norm::NegOneOne,
            &device,
        )
        .unwrap();
        let pred = rec.recognize_strokes(&strokes).unwrap();
        eprintln!("prediction strokes 'IN' (bâtons): {pred:?}");
        if let Some(g) = rec.last_input_image() {
            g.save("/tmp/model_input.png").unwrap();
            eprintln!("input modèle {}x{} -> /tmp/model_input.png", g.width(), g.height());
        }
    }

    /// Test réel (à lancer explicitement) : la trace du prétraitement
    /// (`last_render_trace`) est remplie après `recognize_strokes` sur le vrai
    /// CRNN — 3 sous-étapes (rendu brut, resize, normalisation) avec
    /// miniatures et histogrammes cohérents.
    /// `cargo test --release -- --ignored --nocapture render_trace_crnn`
    #[test]
    #[ignore]
    fn render_trace_crnn_apres_reconnaissance() {
        let device = Device::Cpu;
        let (pth, vocab, config_json) =
            crate::model::download_model_files("Sachin-0001/crnn-iam-handwriting").unwrap();
        let mconfig: crate::model::ModelConfig =
            serde_json::from_str(&std::fs::read_to_string(config_json).unwrap()).unwrap();
        let input_h = mconfig.image_height.unwrap_or(32);
        let mut rec = CrnnRecognizer::with_options(
            &pth,
            &vocab,
            mconfig.num_classes.unwrap_or(80),
            mconfig.hidden_size.unwrap_or(256),
            input_h,
            Norm::NegOneOne,
            DecodeOptions::default(),
            &device,
        )
        .unwrap();
        // Un « I » vertical synthétique.
        let mut s = crate::ink::Stroke::new();
        for i in 0..40 {
            s.push(crate::ink::Point {
                x: 100.0,
                y: 50.0 + i as f32 * 4.0,
                t: i as f64 * 0.016,
                pressure: 1.0,
            });
        }
        let txt = rec.recognize_strokes(&[s]).unwrap();
        println!("reconnu: {txt:?}");
        let tr = rec
            .last_render_trace()
            .expect("trace remplie après recognize_strokes");
        assert_eq!(tr.steps.len(), 3, "rendu brut + resize + normalisation");
        assert!(tr.steps[0].image.is_some(), "rendu brut avec miniature");
        assert!(tr.steps[1].image.is_some(), "resize avec miniature");
        assert!(tr.steps[2].image.is_none(), "normalisation sans image");
        assert!(
            tr.steps[0].detail.contains("bbox"),
            "détail du rendu: {}",
            tr.steps[0].detail
        );
        assert!(
            tr.steps[1].detail.contains("Triangle"),
            "détail du resize: {}",
            tr.steps[1].detail
        );
        assert!(
            tr.steps[2].detail.contains("-1..1"),
            "détail de la normalisation: {}",
            tr.steps[2].detail
        );
        // Histogrammes cohérents avec les images (autant de bins que de pixels).
        for st in &tr.steps {
            if let Some(img) = &st.image {
                assert_eq!(
                    st.hist.iter().sum::<u32>(),
                    img.width() * img.height(),
                    "histogramme de l'étape {}",
                    st.name
                );
            }
        }
        // Le rendu brut fait 2x la hauteur d'entrée, le resize retombe à input_h.
        assert_eq!(tr.steps[0].image.as_ref().unwrap().height(), input_h * 2);
        assert_eq!(tr.steps[1].image.as_ref().unwrap().height(), input_h);
    }
}
