//! **Inspecteurs de pins** du graphe workflow (mode debug) : aperçus des flux
//! autres que les logits — image rendue (miniatures + histogrammes des
//! **sous-étapes** du prétraitement), features de trajectoire `[T, 8]`
//! (courbes), comparatif N-best **glouton / beam / final** (après rescoring
//! lexique) avec diff préfixe/suffixe. Structures pures (sans egui), rendues
//! dans `src/main.rs` (`draw_pin_inspector`). Voir notes vault 10.2 et 12.

use image::GrayImage;

use crate::logview::char_diff;

/// Noms des 8 features de trajectoire (`ink::FEATURE_F`).
pub const FEATURE_NAMES: [&str; 8] = ["px", "py", "dx", "dy", "dt", "p", "cos", "sin"];

/// Histogramme 256 niveaux d'un buffer de gris (0 = noir encre, 255 = fond).
pub fn histogram(vals: &[u8]) -> [u32; 256] {
    let mut h = [0u32; 256];
    for &v in vals {
        h[v as usize] += 1;
    }
    h
}

/// Stats (min, max, moyenne) d'un buffer f32 ; `(0, 0, 0)` si vide.
pub fn f32_stats(data: &[f32]) -> (f32, f32, f32) {
    if data.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    let mut sum = 0.0f32;
    for &v in data {
        lo = lo.min(v);
        hi = hi.max(v);
        sum += v;
    }
    (lo, hi, sum / data.len() as f32)
}

/// Une **sous-étape** du bloc « Rendu image » (prétraitement), avec l'état de
/// l'image à cette étape (miniature + histogramme calculé à la construction)
/// quand l'étape produit une image.
#[derive(Clone)]
pub struct RenderStep {
    /// Nom court de la sous-étape (ex. « resize bilinéaire »).
    pub name: &'static str,
    /// Détail chiffré (bbox, échelle, filtre, plage de normalisation…).
    pub detail: String,
    /// Image à cette étape (`None` pour une étape purement numérique comme
    /// la normalisation).
    pub image: Option<GrayImage>,
    /// Histogramme des niveaux de gris de `image` (zéro si pas d'image).
    pub hist: [u32; 256],
}

impl RenderStep {
    pub fn new(name: &'static str, detail: String, image: Option<GrayImage>) -> Self {
        let hist = image
            .as_ref()
            .map(|i| histogram(i.as_raw()))
            .unwrap_or([0; 256]);
        Self {
            name,
            detail,
            image,
            hist,
        }
    }

    /// Fraction de pixels « encre » (gris < 128).
    pub fn ink_ratio(&self) -> f32 {
        let total: u32 = self.hist.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let ink: u32 = self.hist[..128].iter().sum();
        ink as f32 / total as f32
    }
}

/// Trace des sous-étapes du bloc « Rendu image » à la dernière
/// reconnaissance (rendu brut → resize → normalisation).
#[derive(Clone, Default)]
pub struct RenderTrace {
    pub steps: Vec<RenderStep>,
}

/// Vue sur les features de trajectoire `[T, F]` envoyées au modèle online.
pub struct FeatsView<'a> {
    pub feats: &'a [f32],
    pub t: usize,
    pub f: usize,
}

impl<'a> FeatsView<'a> {
    /// `f` = nb de features par pas (défaut `ink::FEATURE_F`) ; si
    /// `feats.len()` n'est pas un multiple de `f`, `t` est recalculé.
    pub fn new(feats: &'a [f32], f: usize) -> Self {
        let f = f.max(1);
        let t = feats.len() / f;
        Self { feats, t, f }
    }

    /// Série temporelle de la feature `i` (0..f), une valeur par pas de temps.
    pub fn series(&self, i: usize) -> Vec<f32> {
        let i = i.min(self.f - 1);
        self.feats
            .chunks_exact(self.f)
            .map(|c| c[i])
            .collect()
    }

    /// (min, max) de la feature `i` sur tous les pas de temps.
    pub fn minmax(&self, i: usize) -> (f32, f32) {
        let s = self.series(i);
        if s.is_empty() {
            return (0.0, 0.0);
        }
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for &v in &s {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }
}

/// Comparatif N-best : texte glouton (CTC argmax), hypothèses du beam avec
/// leurs scores, et texte **final** (après rescoring lexique). Les diffs
/// préfixe/suffixe réutilisent `logview::char_diff`.
pub struct NbestView {
    pub greedy: String,
    pub nbest: Vec<(String, f64)>,
    pub final_text: String,
}

impl NbestView {
    /// Top-1 du beam (ou le glouton si le N-best est vide).
    pub fn beam_top1(&self) -> &str {
        self.nbest
            .first()
            .map(|(s, _)| s.as_str())
            .unwrap_or(&self.greedy)
    }

    /// Diff (préfixe, partie de a, partie de b, suffixe) entre deux textes.
    pub fn diff(a: &str, b: &str) -> (String, String, String, String) {
        char_diff(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_compte_les_niveaux() {
        let h = histogram(&[0, 0, 255, 128, 255]);
        assert_eq!(h[0], 2);
        assert_eq!(h[255], 2);
        assert_eq!(h[128], 1);
        assert_eq!(h.iter().sum::<u32>(), 5);
        assert_eq!(histogram(&[]).iter().sum::<u32>(), 0);
    }

    #[test]
    fn f32_stats_min_max_moyenne() {
        let (lo, hi, moy) = f32_stats(&[-1.0, 0.0, 1.0, 2.0]);
        assert_eq!((lo, hi), (-1.0, 2.0));
        assert!((moy - 0.5).abs() < 1e-6);
        assert_eq!(f32_stats(&[]), (0.0, 0.0, 0.0));
    }

    #[test]
    fn render_step_calcule_hist_et_taux_encre() {
        // image 2x2 : 2 pixels noirs, 2 blancs
        let img = GrayImage::from_raw(2, 2, vec![0, 0, 255, 255]).unwrap();
        let s = RenderStep::new("test", "détails".into(), Some(img));
        assert_eq!(s.hist[0], 2);
        assert_eq!(s.hist[255], 2);
        assert!((s.ink_ratio() - 0.5).abs() < 1e-6);
        let vide = RenderStep::new("norm", "sans image".into(), None);
        assert_eq!(vide.hist.iter().sum::<u32>(), 0);
        assert_eq!(vide.ink_ratio(), 0.0);
    }

    #[test]
    fn feats_view_series_et_minmax() {
        // T=3, F=8 : px vaut 1,2,3
        let mut feats = vec![0.0f32; 3 * 8];
        for t in 0..3 {
            feats[t * 8] = (t + 1) as f32;
            feats[t * 8 + 1] = -((t + 1) as f32);
        }
        let v = FeatsView::new(&feats, 8);
        assert_eq!((v.t, v.f), (3, 8));
        assert_eq!(v.series(0), vec![1.0, 2.0, 3.0]);
        assert_eq!(v.series(1), vec![-1.0, -2.0, -3.0]);
        assert_eq!(v.minmax(0), (1.0, 3.0));
        assert_eq!(v.minmax(1), (-3.0, -1.0));
        // dims incohérentes : t recalculé
        let v2 = FeatsView::new(&feats[..20], 8);
        assert_eq!(v2.t, 2);
        // index de feature clampé
        assert_eq!(v.series(99), v.series(7));
    }

    #[test]
    fn feats_view_noms_features() {
        assert_eq!(FEATURE_NAMES.len(), crate::ink::FEATURE_F);
        assert_eq!(FEATURE_NAMES[0], "px");
        assert_eq!(FEATURE_NAMES[7], "sin");
    }

    #[test]
    fn nbest_view_top1_et_diff() {
        let v = NbestView {
            greedy: "le chat".to_string(),
            nbest: vec![("le chot".to_string(), -1.0), ("le chat".to_string(), -3.0)],
            final_text: "le chot".to_string(),
        };
        assert_eq!(v.beam_top1(), "le chot");
        let (pre, ga, gb, suf) = NbestView::diff(&v.greedy, v.beam_top1());
        assert_eq!((pre.as_str(), ga.as_str(), gb.as_str(), suf.as_str()), ("le ch", "a", "o", "t"));
        // nbest vide : top1 = glouton
        let v2 = NbestView { greedy: "ab".into(), nbest: vec![], final_text: String::new() };
        assert_eq!(v2.beam_top1(), "ab");
    }
}
