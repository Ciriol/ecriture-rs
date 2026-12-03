//! Trace de débogage de la **fenêtre glissante** de reconnaissance incrémentale
//! (`src/main.rs`) : une entrée par fenêtre envoyée au modèle, avec le top-1
//! par pas de temps, les hypothèses du beam CTC et le texte global avant/après
//! fusion — pour diagnostiquer le symptôme « tout fini par l ou m » (fenêtre
//! qui coupe un glyphe, blank mal placé, ou fusion qui écrase au lieu de
//! concaténer ; voir la note de débogage à la racine du dépôt).

/// Hypothèse du beam : texte + score (log-probabilité CTC).
#[derive(Debug, Clone)]
pub struct BeamHypothesis {
    pub text: String,
    pub score: f64,
}

/// Top-k du beam à un pas de temps donné — journalisation **pas à pas** du
/// décodage CTC (produit par `recognizer::ctc_beam_decode_nbest_lm_traced`).
#[derive(Debug, Clone)]
pub struct BeamStepTrace {
    pub t: usize,
    pub topk: Vec<BeamHypothesis>,
}

/// Une fenêtre envoyée au modèle (tranche de strokes de la fenêtre glissante).
#[derive(Debug, Clone)]
pub struct WindowTrace {
    pub window_index: usize,
    /// Tranche de strokes reconnue : [start, end)
    pub stroke_range: (usize, usize),
    /// Dimensions de l'image envoyée au modèle (`None` pour un modèle online
    /// sans image, ex. rten sur features de trajectoire).
    pub image_size: Option<(u32, u32)>,
    /// Token top-1 et sa proba softmax, par pas de temps échantillonné.
    pub top1_per_step: Vec<(usize, char, f32)>,
    /// Top 5 des hypothèses du beam (N-best final), avec scores.
    pub beam_top5: Vec<BeamHypothesis>,
    /// Texte retenu pour cette fenêtre.
    pub decoded: String,
    /// Texte global affiché avant / après fusion de cette fenêtre.
    pub fused_before: String,
    pub fused_after: String,
}

/// Nombre max de fenêtres conservées dans le journal.
pub const MAX_WINDOWS: usize = 64;

/// Journal des fenêtres envoyées au modèle (borné aux `MAX_WINDOWS` dernières).
pub struct TraceLog {
    pub windows: Vec<WindowTrace>,
    /// Nombre total de fenêtres tracées depuis le début (index des fenêtres).
    pub total: usize,
}

impl Default for TraceLog {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceLog {
    pub fn new() -> Self {
        Self {
            windows: Vec::new(),
            total: 0,
        }
    }

    /// Ajoute une fenêtre au journal (avec log `eprintln!` par fenêtre et par
    /// hypothèse de beam) et borne le journal aux `MAX_WINDOWS` dernières.
    pub fn push(&mut self, mut w: WindowTrace) {
        w.window_index = self.total;
        self.total += 1;
        eprintln!(
            "[win {}] strokes {:?} img {:?} -> {:?} (fusion {:?} -> {:?})",
            w.window_index, w.stroke_range, w.image_size, w.decoded,
            w.fused_before, w.fused_after
        );
        for b in &w.beam_top5 {
            eprintln!("    beam {:?} score {:.3}", b.text, b.score);
        }
        self.windows.push(w);
        if self.windows.len() > MAX_WINDOWS {
            let d = self.windows.len() - MAX_WINDOWS;
            self.windows.drain(..d);
        }
    }

    pub fn last(&self) -> Option<&WindowTrace> {
        self.windows.last()
    }
}

/// Chevauchement fixe entre fenêtres successives au figement : 30 % de la
/// fenêtre max (au moins 1 stroke) restent dans la fenêtre suivante, pour ne
/// pas couper un glyphe en deux au moment de la fusion.
pub fn overlap_keep(window_max: usize) -> usize {
    (window_max * 3 / 10).max(1)
}

/// Fusion de deux textes avec **chevauchement** : on cherche le plus long
/// suffixe de `prev` qui est aussi préfixe de `next` (en caractères) et on
/// fusionne dessus (`prev[..n-k] + next`) ; sinon on concatène avec un espace
/// (sans en doublonner un déjà présent). C'est la correction standard quand la
/// fenêtre glissante recoupe des strokes déjà finalisés : le mot coupé en deux
/// n'est pas reconnu deux fois partiellement.
pub fn merge_overlap(prev: &str, next: &str) -> String {
    if prev.is_empty() {
        return next.to_string();
    }
    if next.is_empty() {
        return prev.to_string();
    }
    let p: Vec<char> = prev.chars().collect();
    let n: Vec<char> = next.chars().collect();
    let max_k = p.len().min(n.len());
    for k in (1..=max_k).rev() {
        if p[p.len() - k..] == n[..k] {
            let mut s: String = p[..p.len() - k].iter().collect();
            s.push_str(next);
            return s;
        }
    }
    if prev.ends_with(' ') || next.starts_with(' ') {
        format!("{prev}{next}")
    } else {
        format!("{prev} {next}")
    }
}

/// Token top-1 (argmax) et sa proba softmax par pas de temps, échantillonné
/// tous les `every` pas + au dernier pas — ce que voit le décodage glouton.
pub fn top1_per_step(
    logits: &[f32],
    t: usize,
    c: usize,
    charset: &[char],
    every: usize,
) -> Vec<(usize, char, f32)> {
    let c = c.max(1);
    let every = every.max(1);
    let mut out = Vec::new();
    for tt in 0..t {
        if tt % every != 0 && tt + 1 != t {
            continue;
        }
        if logits.len() < (tt + 1) * c {
            break;
        }
        let row = &logits[tt * c..(tt + 1) * c];
        let max = row.iter().cloned().fold(f32::MIN, f32::max);
        let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
        let (bi, bv) = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        let ch = charset.get(bi).copied().unwrap_or('\u{0}');
        out.push((tt, ch, (bv - max).exp() / sum));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_sans_chevauchement_concatene_avec_espace() {
        assert_eq!(merge_overlap("abc", "def"), "abc def");
        assert_eq!(merge_overlap("", "abc"), "abc");
        assert_eq!(merge_overlap("abc", ""), "abc");
        assert_eq!(merge_overlap("abc ", "def"), "abc def");
        assert_eq!(merge_overlap("abc", " def"), "abc def");
    }

    #[test]
    fn merge_plus_long_suffixe_commun() {
        // mot coupé en deux par la fenêtre : "le cha" + "chat" -> "le chat"
        assert_eq!(merge_overlap("le cha", "chat"), "le chat");
        // chevauchement sur un mot entier
        assert_eq!(merge_overlap("bonjour", "jour"), "bonjour");
        // chevauchement d'un seul caractère
        assert_eq!(merge_overlap("abc", "cdef"), "abcdef");
        // le plus long suffixe gagne : "ab" + "bcd" -> suffixe "ab" == préfixe "ab" -> "abcd"
        assert_eq!(merge_overlap("xab", "abcd"), "xabcd");
        // pas de faux positif : "abc" + "xbc" -> suffixe "c" == préfixe "x" ? non -> concat
        assert_eq!(merge_overlap("abc", "xbc"), "abc xbc");
    }

    #[test]
    fn chevauchement_30_pourcent() {
        assert_eq!(overlap_keep(12), 3);
        assert_eq!(overlap_keep(10), 3);
        assert_eq!(overlap_keep(2), 1);
        assert_eq!(overlap_keep(0), 1);
    }

    #[test]
    fn top1_echantillonne_et_softmaxe() {
        // charset: 0=blank, 1='a', 2='b' ; T=9, C=3 ; 'a' fort partout sauf t=4 ('b')
        let (t, c) = (9usize, 3usize);
        let mut l = vec![-10.0f32; t * c];
        for tt in 0..t {
            l[tt * c + 1] = 5.0;
        }
        l[4 * c + 2] = 6.0;
        let v = top1_per_step(&l, t, c, &['\u{0}', 'a', 'b'], 4);
        // t = 0, 4, 8 (tous les 4 + dernier)
        assert_eq!(v.len(), 3);
        assert_eq!(v[0].0, 0);
        assert_eq!(v[0].1, 'a');
        assert!((v[0].2 - 1.0).abs() < 1e-5, "proba ~1 sur le top-1 dominant");
        assert_eq!(v[1], (4, 'b', v[1].2));
        assert_eq!(v[2].0, 8);
        assert_eq!(v[2].1, 'a');
        // every=1 -> tous les pas
        assert_eq!(top1_per_step(&l, t, c, &['\u{0}', 'a', 'b'], 1).len(), t);
    }

    #[test]
    fn trace_log_borne_et_indexe() {
        let mut log = TraceLog::new();
        for i in 0..(MAX_WINDOWS + 10) {
            log.push(WindowTrace {
                window_index: 0, // réécrit par push
                stroke_range: (i, i + 1),
                image_size: Some((32, 100)),
                top1_per_step: vec![(0, 'l', 0.9)],
                beam_top5: vec![BeamHypothesis { text: "l".into(), score: -0.1 }],
                decoded: "l".into(),
                fused_before: String::new(),
                fused_after: format!("l{i}"),
            });
        }
        assert_eq!(log.windows.len(), MAX_WINDOWS);
        assert_eq!(log.total, MAX_WINDOWS + 10);
        // la plus vieille conservée est la n°10, la dernière a le bon index
        assert_eq!(log.windows[0].window_index, 10);
        assert_eq!(log.last().unwrap().window_index, MAX_WINDOWS + 9);
        assert_eq!(log.last().unwrap().stroke_range, (MAX_WINDOWS + 9, MAX_WINDOWS + 10));
    }
}
