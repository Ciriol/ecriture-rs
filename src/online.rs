//! Modèle de trajectoires (online) : un petit réseau récurrent (BiLSTM/LRU)
//! sur les features de strokes `[1, T, 8]`, exporté en **.onnx** hors ligne
//! (tools/export-model/, Python autorisé là uniquement) et lu au runtime par
//! **rten** — crate 100 % Rust, aucun runtime ONNX C++/Python (voir AGENTS.md).
//!
//! Le CRNN image (`CrnnRecognizer`) reste le fallback pour `recognize(img)` ;
//! `recognize_strokes` passe par le modèle de trajectoires quand il est chargé
//! (`--online-model`), sinon par le rendu image (fallback par défaut du trait).
//!
//! Mesure (readme, roadmap) : rten ~150-220× plus rapide que candle sur la
//! récurrence en CPU (T=200 : 1.3 ms vs 231 ms).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rten_tensor::{AsView, Layout};

use crate::ink;
use crate::recognizer::{
    ctc_beam_decode_nbest_lm, ctc_greedy_decode, ensure_char_lm, rescore_nbest, DecodeOptions,
    Recognizer,
};

/// Nombre de points rééchantillonnés par stroke pour les features online.
pub const T_PER_STROKE: usize = 8;

/// Cherche le modèle de trajectoires **embarqué dans le dépôt**
/// (`assets/online/model.onnx` + `assets/online/syms.txt`, modèle entraîné
/// distribué avec le code — pas besoin de réentraîner pour utiliser l'app)
/// dans les emplacements de distribution par défaut :
/// 1. `assets/online/` à côté de l'exécutable (zip distribué binaire + assets/)
/// 2. `./assets/online/` (répertoire courant, ex. `cargo run` depuis la racine)
/// 3. racine du crate au moment du build (`CARGO_MANIFEST_DIR`)
/// Retourne (model.onnx, syms.txt) si trouvé, None sinon.
pub fn find_embedded_online() -> Option<(PathBuf, PathBuf)> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.join("assets").join("online"));
        }
    }
    dirs.push(PathBuf::from("assets").join("online"));
    dirs.push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("online"),
    );
    for d in dirs {
        let onnx = d.join("model.onnx");
        let syms = d.join("syms.txt");
        if onnx.is_file() && syms.is_file() {
            return Some((onnx, syms));
        }
    }
    None
}

/// Recognizer hybride : trajectoires via rten (.onnx), image via `inner`.
pub struct OnlineRecognizer {
    model: rten::Model,
    charset: Vec<char>,
    blank_id: usize,
    inner: Box<dyn Recognizer>,
    /// Options de décodage (beam, N-best, rescoring lexique, LM de caractères)
    /// — identiques au chemin CRNN image : le lexique FR et le LM char s'appliquent
    /// aussi au modèle de trajectoires.
    opts: DecodeOptions,
    /// Dernières features envoyées au modèle (`[T, FEATURE_F]`), pour le debug.
    last_feats: Vec<f32>,
    /// Derniers logits `[T, C]` produits par le modèle (inspecteur de logits
    /// en mode debug, `logview::LogitsView`) + largeur T.
    last_logits: Vec<f32>,
    last_width: usize,
    /// Dernier N-best décodé (avant rescoring lexique ; `[(greedy, 0.0)]` en
    /// mode glouton) — comparaison greedy/beam de l'inspecteur.
    last_nbest: Vec<(String, f64)>,
}

/// Partie « modèle » d'un `OnlineRecognizer`, chargeable indépendamment du
/// reconnaisseur image de fallback : si le .onnx est illisible, on peut garder
/// le reconnaisseur de base sans modèle online (dégradation propre).
pub struct OnlineParts {
    model: rten::Model,
    charset: Vec<char>,
    blank_id: usize,
    opts: DecodeOptions,
}

impl OnlineRecognizer {
    /// Charge le `.onnx` + le charset `syms.txt` + construit le LM de caractères
    /// depuis le lexique actif (comme le CRNN). N'absorbe PAS le fallback image.
    pub fn prepare(
        onnx_path: &Path,
        syms_path: &Path,
        mut opts: DecodeOptions,
    ) -> Result<OnlineParts> {
        let model = rten::Model::load_file(onnx_path)
            .with_context(|| format!("chargement du modèle rten {}", onnx_path.display()))?;
        let (charset, blank_id) = crate::pylaia::pylaia_charset(syms_path)?;
        ensure_char_lm(&mut opts, &charset);
        Ok(OnlineParts {
            model,
            charset,
            blank_id,
            opts,
        })
    }

    /// Construit le reconnaisseur online à partir des `OnlineParts` + du
    /// reconnaisseur image de fallback `inner`.
    pub fn new(parts: OnlineParts, inner: Box<dyn Recognizer>) -> Self {
        Self {
            model: parts.model,
            charset: parts.charset,
            blank_id: parts.blank_id,
            inner,
            opts: parts.opts,
            last_feats: Vec::new(),
            last_logits: Vec::new(),
            last_width: 0,
            last_nbest: Vec::new(),
        }
    }

    /// Charge un modèle `.onnx` (entrée `[1, T, F]` nommée ou non, sortie
    /// logits `[1, T, C]`) + son charset `syms.txt` (format PyLaIA,
    /// `<ctc>` = blank). `inner` sert de fallback image. `opts` = options de
    /// décodage (beam/nbest/lexique/LM char) ; le LM de caractères est construit
    /// depuis le lexique actif si `char_lm_weight > 0`, restreint au charset.
    pub fn load(
        onnx_path: &Path,
        syms_path: &Path,
        inner: Box<dyn Recognizer>,
        opts: DecodeOptions,
    ) -> Result<Self> {
        Ok(Self::new(Self::prepare(onnx_path, syms_path, opts)?, inner))
    }

    /// Logits aplatis `[1, T_out, C]` + largeur `T_out` du modèle de trajectoires
    /// pour des features `feats` de `t` pas de temps × `ink::FEATURE_F`.
    /// (Le modèle peut sous-échantillonner en temps : T_out != t.)
    pub fn logits(&self, feats: &[f32], t: usize) -> Result<(Vec<f32>, usize)> {
        let f = ink::FEATURE_F;
        anyhow::ensure!(
            feats.len() == t * f,
            "features: {} valeurs pour t={t} × f={f}",
            feats.len()
        );
        let input = rten_tensor::Tensor::<f32>::from_data(&[1, t, f], feats.to_vec());
        let out = self
            .model
            .run_one(input.into(), None)
            .context("inférence rten")?;
        let t_out = out
            .into_tensor::<f32>()
            .context("sortie du modèle rten : pas un tenseur f32")?;
        let dims = t_out.shape().to_vec();
        let width = dims.get(1).copied().unwrap_or(t);
        Ok((t_out.iter().copied().collect(), width))
    }
}

impl OnlineRecognizer {
    /// Features + logits du modèle de trajectoires pour des strokes
    /// (`None` si aucun point). Pose `last_feats` et `last_logits` (debug UI).
    fn strokes_logits(&mut self, strokes: &[ink::Stroke]) -> Result<Option<(Vec<f32>, usize)>> {
        let feats = ink::strokes_to_features(strokes, T_PER_STROKE);
        let t = feats.len() / ink::FEATURE_F;
        if t == 0 {
            return Ok(None);
        }
        self.last_feats = feats.clone();
        let (logits, width) = self.logits(&feats, t)?;
        self.last_logits = logits.clone();
        self.last_width = width;
        Ok(Some((logits, width)))
    }

    /// N-best brut (avant rescoring lexique) sur des logits [T, C] : beam CTC
    /// avec shallow fusion du LM de caractères si activé ; scores = log-prob CTC.
    /// Le beam vaut au moins 1 pour que le score soit une vraie log-prob même
    /// en mode glouton (utile à la fusion tardive).
    fn nbest_from_logits(&self, logits: &[f32], width: usize) -> Vec<(String, f64)> {
        let c = self.charset.len();
        let lm = self
            .opts
            .char_lm
            .as_ref()
            .map(|l| (l, self.opts.char_lm_weight));
        ctc_beam_decode_nbest_lm(
            logits,
            width,
            c,
            &self.charset,
            self.opts.beam_size.max(1),
            self.opts.nbest.max(1),
            self.blank_id,
            lm,
        )
    }
}

impl Recognizer for OnlineRecognizer {
    fn recognize_strokes(&mut self, strokes: &[ink::Stroke]) -> Result<String> {
        let Some((logits, width)) = self.strokes_logits(strokes)? else {
            return Ok(String::new());
        };
        let c = self.charset.len();
        // Décodage identique au chemin CRNN image (CrnnRecognizer::decode) :
        // beam CTC N-best avec shallow fusion du LM de caractères, puis
        // rescoring des N-best par le lexique de langue (ex. lexique-fr embarqué).
        if self.opts.beam_size <= 1 {
            let g = ctc_greedy_decode(&logits, width, c, &self.charset, self.blank_id);
            self.last_nbest = vec![(g.clone(), 0.0)];
            Ok(g)
        } else {
            let nbest = self.nbest_from_logits(&logits, width);
            self.last_nbest = nbest.clone();
            Ok(match &self.opts.lexicon {
                Some(lex) if self.opts.lm_weight > 0.0 && nbest.len() > 1 => {
                    rescore_nbest(&nbest, lex, self.opts.lm_weight)
                }
                _ => nbest.into_iter().next().map(|(s, _)| s).unwrap_or_default(),
            })
        }
    }

    fn recognize_strokes_nbest(&mut self, strokes: &[ink::Stroke]) -> Result<Vec<(String, f64)>> {
        // N-best brut (avant rescoring lexique) pour la fusion tardive.
        let Some((logits, width)) = self.strokes_logits(strokes)? else {
            return Ok(Vec::new());
        };
        let nbest = self.nbest_from_logits(&logits, width);
        self.last_nbest = nbest.clone();
        Ok(nbest)
    }

    fn recognize(&mut self, img: &image::GrayImage) -> Result<String> {
        // Pas de modèle de trajectoires pour une image : fallback CRNN image.
        self.inner.recognize(img)
    }

    fn last_input_features(&self) -> Option<&[f32]> {
        if self.last_feats.is_empty() {
            None
        } else {
            Some(&self.last_feats)
        }
    }

    fn last_logits(&self) -> Option<(&[f32], usize, usize, &[char], usize)> {
        if self.last_logits.is_empty() {
            None
        } else {
            Some((
                &self.last_logits,
                self.last_width,
                self.charset.len(),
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

    fn set_decode_options(&mut self, opts: &DecodeOptions) {
        let mut o = opts.clone();
        // Garde le LM de caractères déjà construit (restreint au charset).
        if o.char_lm.is_none() {
            o.char_lm = self.opts.char_lm.clone();
        }
        ensure_char_lm(&mut o, &self.charset);
        self.opts = o;
        // Le fallback image reçoit les mêmes options.
        self.inner.set_decode_options(opts);
    }

    fn set_digits_active(&mut self, on: bool) {
        self.inner.set_digits_active(on);
    }

    fn set_word_seg_active(&mut self, on: bool) {
        self.inner.set_word_seg_active(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recognizer::MockRecognizer;

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    /// Options de décodage "greedy sans lexique" (comportement historique des tests).
    fn opts_greedy() -> DecodeOptions {
        DecodeOptions {
            beam_size: 1,
            nbest: 1,
            lm_weight: 0.0,
            lexicon: None,
            char_lm_weight: 0.0,
            char_lm: None,
        }
    }

    /// Le modèle de trajectoires entraîné est embarqué dans le dépôt
    /// (assets/online/) et retrouvé par la recherche automatique.
    #[test]
    fn modele_online_embarque_trouve() {
        let (onnx, syms) = find_embedded_online().expect("assets/online/ embarqué dans le dépôt");
        assert!(onnx.ends_with("assets/online/model.onnx"));
        assert!(syms.ends_with("assets/online/syms.txt"));
        assert!(onnx.is_file() && syms.is_file());
        // le .onnx embarqué se charge bien dans rten
        let rec =
            OnlineRecognizer::load(&onnx, &syms, Box::new(MockRecognizer), opts_greedy()).unwrap();
        let t = 8;
        let feats = vec![0.0f32; t * ink::FEATURE_F];
        let (logits, width) = rec.logits(&feats, t).unwrap();
        assert!(width > 0 && !logits.is_empty());
    }

    fn read_f32(path: &std::path::Path) -> Vec<f32> {
        std::fs::read(path)
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// Le chemin rten produit les mêmes logits que la référence torch
    /// (fixture exportée offline, poids embarqués dans le .onnx).
    #[test]
    fn rten_parite_avec_reference_torch() {
        let rec = OnlineRecognizer::load(
            &fixture("model.onnx"),
            &fixture("syms.txt"),
            Box::new(MockRecognizer),
            opts_greedy(),
        )
        .unwrap();
        for i in 0..2 {
            let t = if i == 0 { 20 } else { 60 };
            let x = read_f32(&fixture(&format!("x{i}.f32")));
            let y_ref = read_f32(&fixture(&format!("y{i}.f32")));
            let (logits, width) = rec.logits(&x, t).unwrap();
            assert_eq!(width, t); // la fixture ne sous-échantillonne pas
            assert_eq!(logits.len(), y_ref.len());
            let max_diff = logits
                .iter()
                .zip(&y_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "écart rten vs torch: {max_diff}");
        }
    }

    /// Reconnaissance de strokes de bout en bout (features -> rten -> CTC
    /// glouton) : sortie déterministe enregistrée avec la fixture.
    #[test]
    fn recognize_strokes_de_bout_en_bout() {
        let mut rec = OnlineRecognizer::load(
            &fixture("model.onnx"),
            &fixture("syms.txt"),
            Box::new(MockRecognizer),
            opts_greedy(),
        )
        .unwrap();
        let stroke = ink::Stroke {
            points: (0..10)
                .map(|i| ink::Point {
                    x: i as f32 * 5.0,
                    y: (i as f32 * 0.7).sin() * 20.0,
                    t: i as f64 * 0.016,
                    pressure: 0.8,
                })
                .collect(),
        };
        let txt = rec.recognize_strokes(&[stroke]).unwrap();
        // Poids aléatoires de la fixture : la chaîne est arbitraire mais
        // déterministe — on la fige comme régression du plumbing rten.
        assert_eq!(txt, "v!g");
        // Les features envoyées au modèle sont exposées pour le debug UI :
        // 1 stroke rééchantillonné en T_PER_STROKE points × FEATURE_F.
        let feats = rec.last_input_features().expect("features debug");
        assert_eq!(feats.len(), T_PER_STROKE * ink::FEATURE_F);
        assert_eq!(rec.recognize_strokes(&[]).unwrap(), "");
    }

    /// `last_logits` / `last_nbest` exposés pour l'inspecteur de logits (debug) :
    /// remplis à la reconnaissance, dims cohérents, N-best = [(greedy, 0)] en
    /// mode glouton et top-1 == texte reconnu en mode beam.
    #[test]
    fn last_logits_et_nbest_exposes_apres_reconnaissance() {
        let stroke = ink::Stroke {
            points: (0..10)
                .map(|i| ink::Point {
                    x: i as f32 * 5.0,
                    y: (i as f32 * 0.7).sin() * 20.0,
                    t: i as f64 * 0.016,
                    pressure: 0.8,
                })
                .collect(),
        };
        // Mode glouton.
        let mut rec = OnlineRecognizer::load(
            &fixture("model.onnx"),
            &fixture("syms.txt"),
            Box::new(MockRecognizer),
            opts_greedy(),
        )
        .unwrap();
        assert!(rec.last_logits().is_none());
        assert!(rec.last_nbest().is_none());
        let txt = rec.recognize_strokes(&[stroke.clone()]).unwrap();
        let (d, t, c, cs, blank) = rec.last_logits().expect("logits exposés après reco");
        assert_eq!(d.len(), t * c);
        assert_eq!(c, cs.len());
        assert!(blank < c);
        let nb = rec.last_nbest().expect("nbest exposé après reco");
        assert_eq!(nb.len(), 1); // glouton -> [(texte, 0.0)]
        assert_eq!(nb[0].0, txt);
        // Mode beam : le N-best exposé a pour top-1 le texte reconnu.
        let mut rec2 = OnlineRecognizer::load(
            &fixture("model.onnx"),
            &fixture("syms.txt"),
            Box::new(MockRecognizer),
            DecodeOptions {
                beam_size: 8,
                nbest: 4,
                lm_weight: 0.0,
                lexicon: None,
                char_lm_weight: 0.0,
                char_lm: None,
            },
        )
        .unwrap();
        let txt2 = rec2.recognize_strokes(&[stroke]).unwrap();
        let nb2 = rec2.last_nbest().expect("nbest exposé (beam)");
        assert!(!nb2.is_empty());
        assert_eq!(nb2[0].0, txt2);
        assert!(rec2.last_logits().is_some());
    }

    /// Le décodage online applique le même pipeline que le CRNN image : avec
    /// beam > 1 + lexique, le LM de caractères est construit depuis le lexique
    /// (restreint au charset du modèle) et le N-best est rescoré par le lexique.
    #[test]
    fn decode_online_avec_lexique_et_lm_char() {
        let opts = DecodeOptions {
            beam_size: 8,
            nbest: 4,
            lm_weight: 2.0,
            lexicon: Some(crate::lexicon::Lexicon::embedded_fr()),
            char_lm_weight: 0.4,
            char_lm: None,
        };
        let mut rec = OnlineRecognizer::load(
            &fixture("model.onnx"),
            &fixture("syms.txt"),
            Box::new(MockRecognizer),
            opts,
        )
        .unwrap();
        // LM char construit depuis le lexique actif, restreint au charset
        assert!(rec.opts.char_lm.is_some());
        let stroke = ink::Stroke {
            points: (0..10)
                .map(|i| ink::Point {
                    x: i as f32 * 5.0,
                    y: (i as f32 * 0.7).sin() * 20.0,
                    t: i as f64 * 0.016,
                    pressure: 0.8,
                })
                .collect(),
        };
        // Poids aléatoires de la fixture : on vérifie que le chemin complet
        // (beam + LM char + rescoring lexique) tourne et reste déterministe.
        let txt1 = rec.recognize_strokes(&[stroke.clone()]).unwrap();
        let txt2 = rec.recognize_strokes(&[stroke]).unwrap();
        assert_eq!(txt1, txt2);
        assert!(rec.last_input_features().is_some());
    }
}
