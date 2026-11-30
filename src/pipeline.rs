//! Chaîne de traitement de la reconnaissance modélisée en **étapes
//! activables/désactivables**, visualisée comme un graphe de nœuds dans le
//! mode debug de l'UI (egui-snarl, voir `src/main.rs`).
//!
//! La logique ici est pure (sans egui) et testée unitairement : état des étapes,
//! pile d'annulation (commandes), options de décodage effectives. L'UI ne fait
//! que refléter cet état et propager les changements au reconnaisseur
//! (`Recognizer::set_decode_options` / `set_digits_active` / `set_word_seg_active`).

use std::collections::HashMap;

use crate::recognizer::DecodeOptions;

/// Étape de la chaîne de reconnaissance, dans l'ordre du graphe.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Step {
    /// Strokes en entrée (souris / touch / stylet evdev).
    Input,
    /// Classifieur de chiffres isolés (LR softmax MNIST) — branche « glyphe isolé ».
    Digits,
    /// Rendu des strokes en image grayscale (prétraitement, contrat AGENTS.md).
    Render,
    /// Segmentation de la ligne en mots (`--word-seg`) ; nœud présent seulement
    /// si l'option est active.
    WordSeg,
    /// Modèle : CRNN image (candle) ou trajectoires online (rten) → logits `[T, C]`.
    Model,
    /// Beam search CTC N-best (`beam = 1` = décodage glouton).
    BeamCtc,
    /// LM de caractères uni/bigrammes, shallow fusion pendant le beam.
    CharLm,
    /// Rescoring des N-best par le lexique de langue.
    Lexicon,
    /// Texte final affiché.
    Output,
}

impl Step {
    pub const ALL: [Step; 9] = [
        Step::Input,
        Step::Digits,
        Step::Render,
        Step::WordSeg,
        Step::Model,
        Step::BeamCtc,
        Step::CharLm,
        Step::Lexicon,
        Step::Output,
    ];

    /// Libellé affiché sur le nœud (français).
    pub fn label(self) -> &'static str {
        match self {
            Step::Input => "Entrée",
            Step::Digits => "Chiffres LR",
            Step::Render => "Rendu image",
            Step::WordSeg => "Word-seg",
            Step::Model => "Modèle",
            Step::BeamCtc => "Beam CTC",
            Step::CharLm => "LM caractères",
            Step::Lexicon => "Lexique FR",
            Step::Output => "Sortie",
        }
    }

    /// Type de donnée consommé en entrée de l'étape (descripteur de pin).
    pub fn input_desc(self) -> &'static str {
        match self {
            Step::Input => "—",
            Step::Digits => "strokes (glyphe isolé ?)",
            Step::Render => "strokes",
            Step::WordSeg => "image ligne",
            Step::Model => "image ou features [T,8]",
            Step::BeamCtc => "logits [T, C]",
            Step::CharLm => "—",
            Step::Lexicon => "N-best CTC",
            Step::Output => "texte rescoré",
        }
    }

    /// Type de donnée produit en sortie de l'étape (descripteur de pin).
    pub fn output_desc(self) -> &'static str {
        match self {
            Step::Input => "strokes",
            Step::Digits => "chiffre 0-9",
            Step::Render => "image H×W",
            Step::WordSeg => "mots (boxes)",
            Step::Model => "logits [T, C]",
            Step::BeamCtc => "N-best + scores",
            Step::CharLm => "poids LM dans le beam",
            Step::Lexicon => "texte rescoré",
            Step::Output => "—",
        }
    }

    /// Étape activable/désactivable depuis le graphe. `Input`, `Render`, `Model`
    /// et `Output` sont structurelles (toujours actives) ; `WordSeg` seulement
    /// si l'option `--word-seg` est active.
    pub fn toggleable(self) -> bool {
        matches!(
            self,
            Step::Digits | Step::WordSeg | Step::BeamCtc | Step::CharLm | Step::Lexicon
        )
    }
}

/// Commande d'annulation : valeur précédente d'une étape basculée.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Command {
    pub step: Step,
    pub prev: bool,
}

/// État du pipeline : étapes actives + pile d'annulation + drapeau de changement.
pub struct PipelineState {
    enabled: HashMap<Step, bool>,
    undo: Vec<Command>,
    changed: bool,
    /// Le nœud Word-seg existe-t-il (option `--word-seg`) ?
    pub has_word_seg: bool,
}

impl PipelineState {
    pub fn new(has_word_seg: bool) -> Self {
        let mut enabled = HashMap::new();
        for s in Step::ALL {
            enabled.insert(s, true);
        }
        Self {
            enabled,
            undo: Vec::new(),
            changed: false,
            has_word_seg,
        }
    }

    pub fn is_enabled(&self, s: Step) -> bool {
        if s == Step::WordSeg && !self.has_word_seg {
            return false;
        }
        self.enabled.get(&s).copied().unwrap_or(true)
    }

    /// Bascule une étape (si activable) : empile la commande d'annulation et
    /// marque l'état comme changé. Renvoie la commande, ou `None` si l'étape
    /// n'est pas activable.
    pub fn toggle(&mut self, s: Step) -> Option<Command> {
        if !s.toggleable() || (s == Step::WordSeg && !self.has_word_seg) {
            return None;
        }
        let prev = self.is_enabled(s);
        let cmd = Command { step: s, prev };
        self.enabled.insert(s, !prev);
        self.undo.push(cmd);
        self.changed = true;
        Some(cmd)
    }

    /// Annule la dernière commande (restaurée dans `enabled`), marque changé.
    pub fn undo(&mut self) -> Option<Command> {
        let cmd = self.undo.pop()?;
        self.enabled.insert(cmd.step, cmd.prev);
        self.changed = true;
        Some(cmd)
    }

    /// `true` si un toggle/undo a eu lieu depuis le dernier `take_changed`.
    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    /// Options de décodage **effectives** selon les étapes actives, à propager
    /// au reconnaisseur à chaud :
    /// - BeamCtc off → `beam_size = 1` (glouton) ;
    /// - CharLm off → `char_lm_weight = 0` ;
    /// - Lexicon off → `lm_weight = 0` et `lexicon = None` (pas de rescoring).
    pub fn effective_decode_options(&self, base: &DecodeOptions) -> DecodeOptions {
        let mut o = base.clone();
        if !self.is_enabled(Step::BeamCtc) {
            o.beam_size = 1;
        }
        if !self.is_enabled(Step::CharLm) {
            o.char_lm_weight = 0.0;
        }
        if !self.is_enabled(Step::Lexicon) {
            o.lm_weight = 0.0;
            o.lexicon = None;
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> DecodeOptions {
        DecodeOptions::default()
    }

    #[test]
    fn toutes_etapes_actives_par_defaut() {
        let st = PipelineState::new(false);
        for s in Step::ALL {
            // WordSeg n'est actif que si l'option --word-seg est présente.
            let attendu = s != Step::WordSeg;
            assert_eq!(st.is_enabled(s), attendu, "{:?}", s);
        }
        // WordSeg sans l'option : toujours inactif et non toggleable.
        let mut st = PipelineState::new(false);
        assert!(!st.is_enabled(Step::WordSeg));
        assert!(st.toggle(Step::WordSeg).is_none());
        assert_eq!(st.undo_len(), 0);
    }

    #[test]
    fn toggle_beam_met_beam_a_1_et_undo_restaure() {
        let mut st = PipelineState::new(false);
        let cmd = st.toggle(Step::BeamCtc).expect("toggleable");
        assert_eq!(cmd, Command { step: Step::BeamCtc, prev: true });
        assert!(!st.is_enabled(Step::BeamCtc));
        assert_eq!(st.effective_decode_options(&base()).beam_size, 1);
        assert!(st.take_changed());
        let back = st.undo().expect("undo");
        assert_eq!(back, cmd);
        assert!(st.is_enabled(Step::BeamCtc));
        assert_eq!(st.effective_decode_options(&base()).beam_size, 16);
    }

    #[test]
    fn toggle_charlm_et_lexique_desactivent_lm_et_rescoring() {
        let mut st = PipelineState::new(false);
        st.toggle(Step::CharLm);
        st.toggle(Step::Lexicon);
        let o = st.effective_decode_options(&base());
        assert_eq!(o.char_lm_weight, 0.0);
        assert_eq!(o.lm_weight, 0.0);
        assert!(o.lexicon.is_none());
        // beam inchangé
        assert_eq!(o.beam_size, 16);
    }

    #[test]
    fn etapes_structurelles_non_toggleables() {
        let mut st = PipelineState::new(true);
        for s in [Step::Input, Step::Render, Step::Model, Step::Output] {
            assert!(st.toggle(s).is_none(), "{:?} non toggleable", s);
        }
        assert_eq!(st.undo_len(), 0);
        assert!(!st.take_changed());
    }

    #[test]
    fn wordseg_toggleable_seulement_avec_option() {
        let mut st = PipelineState::new(true);
        assert!(st.toggle(Step::WordSeg).is_some());
        assert!(!st.is_enabled(Step::WordSeg));
        st.undo();
        assert!(st.is_enabled(Step::WordSeg));
    }

    #[test]
    fn undo_sans_commande_renvoie_none() {
        let mut st = PipelineState::new(false);
        assert!(st.undo().is_none());
        assert!(!st.take_changed());
    }
}
