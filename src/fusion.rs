//! **Fusion tardive** (late fusion) des deux branches de reconnaissance :
//! branche image (CRNN candle sur `ink::render_to_image`) et branche online
//! (modèle de trajectoires rten sur `ink::strokes_to_features [1,T,8]`) —
//! l'idée du papier arXiv 2506.20255 (Lodh et al., 2025) appliquée **sans
//! réentraînement** : au lieu d'un encodeur fusionné, on fusionne les sorties.
//!
//! Chaque branche produit son N-best CTC avec scores (`Recognizer::
//! recognize_strokes_nbest`, log-probabilités CTC pures, avant rescoring
//! lexique). `fuse_nbest` combine les deux listes : par hypothèse, un score
//! relatif par branche (log-prob / longueur, rapporté au meilleur score de la
//! branche, pénalité `absent_penalty` si l'hypothèse est absente du N-best de
//! la branche), pondéré par `FusionWeights`, plus le terme lexique habituel
//! (`lm_weight × couverture`). `FusionRecognizer` wrappe les deux
//! reconnaisseurs et applique cette fusion dans `recognize_strokes`.

use anyhow::Result;
use image::GrayImage;

use crate::ink::Stroke;
use crate::recognizer::{DecodeOptions, Recognizer};

/// Poids des deux branches dans la fusion tardive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionWeights {
    /// Poids de la branche image (CRNN sur le rendu des strokes).
    pub image: f64,
    /// Poids de la branche online (trajectoires, modèle rten).
    pub online: f64,
    /// Pénalité (score relatif de branche) pour une hypothèse **absente** du
    /// N-best d'une branche : une branche qui n'a pas retenu l'hypothèse la
    /// pénalise, sans l'annuler (les deux modèles n'ont pas la même échelle
    /// de log-prob, d'où des scores relatifs par branche).
    pub absent_penalty: f64,
}

impl Default for FusionWeights {
    fn default() -> Self {
        Self {
            image: 1.0,
            online: 1.0,
            absent_penalty: 2.0,
        }
    }
}

/// Score relatif d'une branche pour un texte : log-prob CTC normalisée par la
/// longueur du texte, rapportée au meilleur score normalisé de la branche
/// (donc ≤ 0) ; `-inf` si le texte est absent du N-best de la branche.
fn rel_score(list: &[(String, f64)], text: &str, best: f64) -> f64 {
    let n = text.chars().count().max(1) as f64;
    match list.iter().find(|(t, _)| t == text) {
        Some((_, s)) => s / n - best,
        None => f64::NEG_INFINITY,
    }
}

/// Meilleur score normalisé (log-prob / longueur) d'une liste N-best.
fn best_norm(list: &[(String, f64)]) -> f64 {
    list.iter()
        .map(|(t, s)| s / t.chars().count().max(1) as f64)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Fusion tardive de deux listes N-best (branche `image` et branche `online`)
/// : renvoie la liste combinée (texte, score combiné) triée par score
/// décroissant. Pour chaque hypothèse de l'union des deux N-best :
/// `score = w.image × rel_image + w.online × rel_online + lm_weight × couverture_lexicale`,
/// où `rel_*` est le score relatif de la branche (0 pour la meilleure hypothèse
/// de la branche, `-absent_penalty` si absente). La normalisation par branche
/// rend la fusion invariante à l'échelle des log-prob de chaque modèle (qui
/// diffèrent : T image ≠ T online).
pub fn fuse_nbest(
    image: &[(String, f64)],
    online: &[(String, f64)],
    lexicon: Option<&crate::lexicon::Lexicon>,
    lm_weight: f64,
    weights: &FusionWeights,
) -> Vec<(String, f64)> {
    let best_a = best_norm(image);
    let best_b = best_norm(online);
    let rel_a = |text: &str| {
        let r = rel_score(image, text, best_a);
        if r == f64::NEG_INFINITY {
            -weights.absent_penalty
        } else {
            r
        }
    };
    let rel_b = |text: &str| {
        let r = rel_score(online, text, best_b);
        if r == f64::NEG_INFINITY {
            -weights.absent_penalty
        } else {
            r
        }
    };
    // Union des hypothèses (branche image d'abord, puis les propres à online).
    let mut texts: Vec<String> = Vec::new();
    for (t, _) in image.iter().chain(online.iter()) {
        if !texts.contains(t) {
            texts.push(t.clone());
        }
    }
    let mut out: Vec<(String, f64)> = texts
        .into_iter()
        .map(|t| {
            let mut score = weights.image * rel_a(&t) + weights.online * rel_b(&t);
            if let Some(lex) = lexicon {
                if lm_weight > 0.0 {
                    score += lm_weight * lex.coverage(&t);
                }
            }
            (t, score)
        })
        .collect();
    out.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Reconnaisseur à **fusion tardive** : wrappe la branche image (`image`, ex.
/// `CrnnRecognizer` éventuellement sous `HybridRecognizer`/`WordSegRecognizer`)
/// et la branche online (`online`, ex. `OnlineRecognizer` rten).
/// - `recognize_strokes` : N-best des deux branches puis `fuse_nbest` → top 1 ;
/// - `recognize(img)` : délégué à la branche image (pas de trajectoires) ;
/// - `recognize_strokes_nbest` : renvoie la liste **combinée** (pour debug UI
///   et éventuelle fusion en cascade).
pub struct FusionRecognizer {
    image: Box<dyn Recognizer>,
    online: Box<dyn Recognizer>,
    /// Options de décodage : ne servent ici qu'au rescoring lexique de la
    /// fusion (`lexicon`, `lm_weight`) ; le beam/N-best de chaque branche est
    /// piloté par les options propagées aux deux branches.
    opts: DecodeOptions,
    /// Poids des branches dans la fusion.
    pub weights: FusionWeights,
    /// Dernières N-best brutes des deux branches (image, online), pour le debug.
    last_nbest: Option<(Vec<(String, f64)>, Vec<(String, f64)>)>,
    /// Dernière liste N-best **combinée** (résultat de `fuse_nbest`), exposée
    /// pour l'inspecteur de logits (comparaison greedy/beam).
    last_fused: Vec<(String, f64)>,
}

impl FusionRecognizer {
    pub fn new(
        image: Box<dyn Recognizer>,
        online: Box<dyn Recognizer>,
        opts: DecodeOptions,
        weights: FusionWeights,
    ) -> Self {
        let mut r = Self {
            image,
            online,
            opts,
            weights,
            last_nbest: None,
            last_fused: Vec::new(),
        };
        // Propage les options de décodage aux deux branches (beam, N-best,
        // LM de caractères construits depuis le lexique par chaque branche).
        let o = r.opts.clone();
        r.image.set_decode_options(&o);
        r.online.set_decode_options(&o);
        r
    }

    /// Dernières N-best brutes (branche image, branche online) de la dernière
    /// fusion, pour l'affichage debug.
    pub fn last_nbest(&self) -> Option<&(Vec<(String, f64)>, Vec<(String, f64)>)> {
        self.last_nbest.as_ref()
    }
}

impl Recognizer for FusionRecognizer {
    fn recognize(&mut self, img: &GrayImage) -> Result<String> {
        // Image seule (pas de trajectoires) : branche image.
        self.image.recognize(img)
    }

    fn recognize_strokes(&mut self, strokes: &[Stroke]) -> Result<String> {
        Ok(self
            .recognize_strokes_nbest(strokes)?
            .into_iter()
            .next()
            .map(|(s, _)| s)
            .unwrap_or_default())
    }

    fn recognize_strokes_nbest(&mut self, strokes: &[Stroke]) -> Result<Vec<(String, f64)>> {
        if !strokes.iter().any(|s| !s.is_empty()) {
            return Ok(Vec::new());
        }
        let a = self.image.recognize_strokes_nbest(strokes)?;
        let b = self.online.recognize_strokes_nbest(strokes)?;
        let ranked = fuse_nbest(
            &a,
            &b,
            self.opts.lexicon.as_ref(),
            self.opts.lm_weight,
            &self.weights,
        );
        self.last_fused = ranked.clone();
        self.last_nbest = Some((a, b));
        Ok(ranked)
    }

    fn last_input_image(&self) -> Option<&GrayImage> {
        self.image.last_input_image()
    }

    fn last_logits(&self) -> Option<(&[f32], usize, usize, &[char], usize)> {
        // En fusion, les deux branches produisent des logits : on expose ceux
        // de la branche online (primaire), sinon ceux de la branche image.
        self.online.last_logits().or_else(|| self.image.last_logits())
    }

    fn last_nbest(&self) -> Option<&[(String, f64)]> {
        if self.last_fused.is_empty() {
            None
        } else {
            Some(&self.last_fused)
        }
    }

    fn last_input_features(&self) -> Option<&[f32]> {
        self.online.last_input_features()
    }

    fn last_render_trace(&self) -> Option<&crate::pintrace::RenderTrace> {
        self.image.last_render_trace()
    }

    fn set_decode_options(&mut self, opts: &DecodeOptions) {
        self.opts = opts.clone();
        self.image.set_decode_options(opts);
        self.online.set_decode_options(opts);
    }

    fn set_digits_active(&mut self, on: bool) {
        self.image.set_digits_active(on);
    }

    fn set_word_seg_active(&mut self, on: bool) {
        self.image.set_word_seg_active(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recognizer::MockRecognizer;

    /// Reconnaisseur bouchon dont le N-best est fixé à la construction.
    struct StubNb {
        nbest: Vec<(String, f64)>,
    }

    impl Recognizer for StubNb {
        fn recognize(&mut self, _img: &GrayImage) -> Result<String> {
            Ok(self.nbest.first().map(|(s, _)| s.clone()).unwrap_or_default())
        }
        fn recognize_strokes(&mut self, _strokes: &[Stroke]) -> Result<String> {
            Ok(self.nbest.first().map(|(s, _)| s.clone()).unwrap_or_default())
        }
        fn recognize_strokes_nbest(&mut self, _strokes: &[Stroke]) -> Result<Vec<(String, f64)>> {
            Ok(self.nbest.clone())
        }
    }

    fn w() -> FusionWeights {
        FusionWeights::default()
    }

    #[test]
    fn fuse_bonus_accord_entre_branches() {
        // "abd" est 2e de la branche image mais 1er de la branche online :
        // l'accord (rel_online = 0) doit la faire gagner.
        let a = vec![("abc".to_string(), -3.0), ("abd".to_string(), -3.0)];
        let b = vec![("abd".to_string(), -9.0)];
        let ranked = fuse_nbest(&a, &b, None, 0.0, &w());
        assert_eq!(ranked[0].0, "abd");
        // scores combinés : abd = 0 (les deux rel à 0), abc = -absent_penalty
        assert!((ranked[0].1 - 0.0).abs() < 1e-12);
        assert!((ranked[1].1 - (-2.0)).abs() < 1e-12);
    }

    #[test]
    fn fuse_poids_zero_desactive_une_branche() {
        let a = vec![("aaa".to_string(), -3.0), ("bbb".to_string(), -6.0)];
        let b = vec![("bbb".to_string(), -1.0)];
        // poids online = 0 : seule la branche image compte -> "aaa"
        let ranked = fuse_nbest(&a, &b, None, 0.0, &FusionWeights { online: 0.0, ..w() });
        assert_eq!(ranked[0].0, "aaa");
        // poids égaux : "bbb" gagne (meilleure branche online, 2e image)
        let ranked = fuse_nbest(&a, &b, None, 0.0, &w());
        assert_eq!(ranked[0].0, "bbb");
    }

    #[test]
    fn fuse_lexique_departage_les_egalites() {
        let lex = crate::lexicon::Lexicon::from_text("le\nchat\n");
        // "le chot" a un meilleur score relatif image que "le chat"...
        let a = vec![("le chot".to_string(), -8.0), ("le chat".to_string(), -8.4)];
        let b: Vec<(String, f64)> = Vec::new();
        // ...sans lexique, "le chot" gagne
        let ranked = fuse_nbest(&a, &b, None, 0.0, &w());
        assert_eq!(ranked[0].0, "le chot");
        // ...avec le lexique, "le chat" (couverture 1.0) bat "le chot" (0.5)
        let ranked = fuse_nbest(&a, &b, Some(&lex), 2.0, &w());
        assert_eq!(ranked[0].0, "le chat");
    }

    #[test]
    fn fuse_listes_vides_et_normalisation_longueur() {
        assert!(fuse_nbest(&[], &[], None, 0.0, &w()).is_empty());
        // Un seul élément par branche : les deux ont un score relatif de 0,
        // le lexique départage.
        let lex = crate::lexicon::Lexicon::from_text("bonjour\n");
        let a = vec![("bonjour".to_string(), -10.0)];
        let b = vec![("bonjir".to_string(), -1.0)];
        let ranked = fuse_nbest(&a, &b, Some(&lex), 5.0, &w());
        assert_eq!(ranked[0].0, "bonjour"); // 0 + (-2) + 5 = 3 > -2 + 0 + 0 = -2
        // la normalisation par longueur change le classement vs log-prob brute :
        // "aa" (-2.0) perd en brut contre "b" (-1.5), mais gagne en normalisé
        // (-2/2 = -1.0 > -1.5/1 = -1.5)
        let a = vec![("aa".to_string(), -2.0), ("b".to_string(), -1.5)];
        let ranked = fuse_nbest(&a, &[], None, 0.0, &w());
        assert_eq!(ranked[0].0, "aa");
    }

    fn stroke_test() -> Vec<Stroke> {
        let mut s = Stroke::new();
        for i in 0..10 {
            s.push(crate::ink::Point {
                x: i as f32 * 5.0,
                y: (i as f32 * 0.7).sin() * 20.0,
                t: i as f64 * 0.016,
                pressure: 0.8,
            });
        }
        vec![s]
    }

    fn opts() -> DecodeOptions {
        DecodeOptions {
            beam_size: 8,
            nbest: 4,
            lm_weight: 0.0,
            lexicon: None,
            char_lm_weight: 0.0,
            char_lm: None,
        }
    }

    /// Bout en bout : branche online = vrai modèle embarqué (rten), branche
    /// image = bouchon dont le top 1 est le top 1 online -> la fusion conserve
    /// ce top 1 (bonus d'accord), déterministe, et expose les deux N-best.
    #[test]
    fn fusion_recognizer_accord_image_online() {
        let (onnx, syms) =
            crate::online::find_embedded_online().expect("assets/online/ embarqué");
        let mut on =
            crate::online::OnlineRecognizer::load(&onnx, &syms, Box::new(MockRecognizer), opts())
                .unwrap();
        let stroke = stroke_test();
        let nb_on = on.recognize_strokes_nbest(&stroke).unwrap();
        assert!(!nb_on.is_empty());
        let top = nb_on[0].0.clone();
        let stub = StubNb {
            nbest: vec![(top.clone(), -1.0), ("zzzz".to_string(), -9.0)],
        };
        let mut f = FusionRecognizer::new(Box::new(stub), Box::new(on), opts(), w());
        let out1 = f.recognize_strokes(&stroke).unwrap();
        let out2 = f.recognize_strokes(&stroke).unwrap();
        assert_eq!(out1, out2, "fusion déterministe");
        assert_eq!(out1, top, "accord des deux branches -> top online conservé");
        let (a, b) = f.last_nbest().expect("N-best exposés pour le debug");
        assert_eq!(a.len(), 2);
        assert!(!b.is_empty());
        // N-best combiné exposé aussi via le trait (fusion en cascade/debug)
        let ranked = f.recognize_strokes_nbest(&stroke).unwrap();
        assert_eq!(ranked[0].0, top);
        // strokes vides -> ""
        assert_eq!(f.recognize_strokes(&[]).unwrap(), "");
    }

    /// La branche image seule (online vide, ex. pas de modèle de trajectoires)
    /// délègue le classement à la branche image.
    #[test]
    fn fusion_recognizer_sans_online_degrade_sur_image() {
        let stub_img = StubNb {
            nbest: vec![("abc".to_string(), -3.0), ("abd".to_string(), -6.0)],
        };
        let stub_on = StubNb { nbest: Vec::new() };
        let mut f = FusionRecognizer::new(Box::new(stub_img), Box::new(stub_on), opts(), w());
        let out = f.recognize_strokes(&stroke_test()).unwrap();
        assert_eq!(out, "abc"); // top image, pénalité online identique pour tous
    }
}
