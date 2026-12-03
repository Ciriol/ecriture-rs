//! **Inspecteur de logits** (mode debug) : structure **pure** (sans egui) qui
//! accompagne les logits `[T, C]` produits par un modèle à la dernière
//! reconnaissance, pour diagnostiquer les pertes CTC (voir note vault 10.2) :
//! top-k par pas de temps, chemin argmax (ce que voit le glouton), texte
//! glouton, N-best du beam, et **flags automatiques** (hésitation top-1/top-2,
//! dédoublonnage CTC, plages où le blank n'est pas dans le top-3, caractères
//! récupérés par le beam mais perdus par le glouton). Le rendu egui (heatmap
//! T×C + overlay) vit dans `src/main.rs` (`draw_logits_heatmap`).

use crate::recognizer::{ctc_greedy_decode, Recognizer};

/// Nombre de classes gardées par pas de temps dans le top-k.
pub const TOPK: usize = 5;

/// Seuil |logit top-1 − top-2| en dessous duquel on flague une hésitation.
pub const HESITATION_DELTA: f32 = 0.5;

/// Longueur minimale d'une plage de pas de temps où le blank est hors du
/// top-3 pour flaguer un « segment long sans frontière ».
pub const BLANK_COLD_MIN_RUN: usize = 8;

/// Nombre maximal de flags stockés (les compteurs restent exacts).
pub const MAX_FLAGS: usize = 128;

/// Un diagnostic automatique sur les logits.
#[derive(Clone, Debug, PartialEq)]
pub enum LogitFlag {
    /// argmax == argmax du pas précédent (non-blank) : le caractère est
    /// dédoublonné/absorbé par le CTC (perte si le vrai texte avait deux
    /// lettres identiques collées, ex. « ll » dans « ville »).
    Dedup { t: usize, c: usize },
    /// top-1 et top-2 très proches (|Δ| < `HESITATION_DELTA`) : le LM/lexique
    /// peut inverser le choix.
    Hesitation { t: usize, a: usize, b: usize, delta: f32 },
    /// Plage `[t0, t1]` où le blank n'est jamais dans le top-3 : segment long
    /// sans frontière de caractère.
    BlankCold { t0: usize, t1: usize },
    /// Le top-1 du beam est nettement plus long que le glouton : le glouton a
    /// perdu des caractères, le beam les a récupérés.
    BeamRecovered { extra: i64 },
}

impl LogitFlag {
    /// Description lisible (français), avec le charset pour nommer les classes.
    pub fn describe(&self, charset: &[char]) -> String {
        let name = |c: usize| -> String {
            charset
                .get(c)
                .map(|ch| format!("'{ch}' (#{c})"))
                .unwrap_or_else(|| format!("#{c}"))
        };
        match self {
            LogitFlag::Dedup { t, c } => {
                format!("t={t} : {} répété → dédoublonné (perte si deux lettres collées)", name(*c))
            }
            LogitFlag::Hesitation { t, a, b, delta } => {
                format!("t={t} : hésitation {} vs {} (|Δ|={delta:.2} < {HESITATION_DELTA})", name(*a), name(*b))
            }
            LogitFlag::BlankCold { t0, t1 } => {
                format!("t={t0}..{t1} : blank jamais dans le top-3 → segment sans frontière")
            }
            LogitFlag::BeamRecovered { extra } => {
                format!("beam top-1 récupère {extra} caractère(s) perdus par le glouton")
            }
        }
    }
}

/// Diff simple préfixe/suffixe entre deux textes (par caractères) : renvoie
/// `(préfixe commun, partie propre à a, partie propre à b, suffixe commun)`.
pub fn char_diff(a: &str, b: &str) -> (String, String, String, String) {
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    let mut pre = 0;
    while pre < ca.len() && pre < cb.len() && ca[pre] == cb[pre] {
        pre += 1;
    }
    let mut suf = 0;
    while suf < ca.len() - pre && suf < cb.len() - pre && ca[ca.len() - 1 - suf] == cb[cb.len() - 1 - suf] {
        suf += 1;
    }
    let s = |v: &[char]| v.iter().collect::<String>();
    (
        s(&ca[..pre]),
        s(&ca[pre..ca.len() - suf]),
        s(&cb[pre..cb.len() - suf]),
        s(&ca[ca.len() - suf..]),
    )
}

/// Vue prête à l'emploi sur les derniers logits d'un reconnaisseur :
/// top-k, chemin argmax, texte glouton, N-best et flags diagnostiques.
pub struct LogitsView {
    /// Logits aplatis `[T * C]` (copie).
    pub logits: Vec<f32>,
    pub t: usize,
    pub c: usize,
    pub charset: Vec<char>,
    pub blank_id: usize,
    /// `topk[t]` = jusqu'à `TOPK` classes (index, logit) triées par logit desc.
    pub topk: Vec<Vec<(usize, f32)>>,
    /// Chemin argmax (top-1 par pas de temps) — ce que voit le glouton.
    pub argmax_path: Vec<usize>,
    /// Texte décodé en glouton CTC sur ces logits.
    pub greedy_text: String,
    /// N-best du beam (tel que décodé par le reconnaisseur).
    pub nbest: Vec<(String, f64)>,
    /// Trace pas à pas du beam CTC (top-k à pas de temps échantillonnés), si
    /// le reconnaisseur la fournit — journalisation du décodage (mode debug).
    pub beam_trace: Vec<crate::wintrace::BeamStepTrace>,
    /// Flags diagnostiques (tronqués à `MAX_FLAGS` ; compteurs exacts à côté).
    pub flags: Vec<LogitFlag>,
    pub n_hesitation: usize,
    pub n_dedup: usize,
    pub n_blank_cold: usize,
}

impl LogitsView {
    /// Construit la vue depuis des logits aplatis `[T, C]`. Si `logits.len()`
    /// ne vaut pas `t * c`, `t` est recalculé (`logits.len() / c`).
    pub fn new(
        logits: &[f32],
        t: usize,
        c: usize,
        charset: &[char],
        blank_id: usize,
        nbest: &[(String, f64)],
    ) -> Self {
        let c = c.max(1);
        let t = if logits.len() == t * c { t } else { logits.len() / c };
        let topk: Vec<Vec<(usize, f32)>> = (0..t)
            .map(|tt| {
                let mut v: Vec<(usize, f32)> =
                    (0..c).map(|cc| (cc, logits[tt * c + cc])).collect();
                v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                v.truncate(TOPK);
                v
            })
            .collect();
        let argmax_path: Vec<usize> = topk.iter().map(|v| v.first().map(|e| e.0).unwrap_or(blank_id)).collect();
        let greedy_text = ctc_greedy_decode(logits, t, c, charset, blank_id);
        // Flags automatiques.
        let mut flags: Vec<LogitFlag> = Vec::new();
        let mut push = |f: LogitFlag| {
            if flags.len() < MAX_FLAGS {
                flags.push(f);
            }
        };
        let mut n_dedup = 0usize;
        for tt in 1..t {
            if argmax_path[tt] == argmax_path[tt - 1] && argmax_path[tt] != blank_id {
                n_dedup += 1;
                push(LogitFlag::Dedup { t: tt, c: argmax_path[tt] });
            }
        }
        let mut n_hesitation = 0usize;
        for tt in 0..t {
            if let (Some(&(a, la)), Some(&(_, lb))) = (topk[tt].first(), topk[tt].get(1)) {
                let delta = (la - lb).abs();
                if a != blank_id && delta < HESITATION_DELTA {
                    n_hesitation += 1;
                    push(LogitFlag::Hesitation { t: tt, a, b: topk[tt][1].0, delta });
                }
            }
        }
        // Plages où le blank est hors du top-3.
        let mut n_blank_cold = 0usize;
        let mut run_start: Option<usize> = None;
        for tt in 0..=t {
            let blank_in_top3 = tt < t && topk[tt].iter().take(3).any(|&(cc, _)| cc == blank_id);
            if tt < t && blank_in_top3 {
                if let Some(t0) = run_start.take() {
                    if tt - t0 >= BLANK_COLD_MIN_RUN {
                        n_blank_cold += 1;
                        push(LogitFlag::BlankCold { t0, t1: tt - 1 });
                    }
                }
            } else if tt < t {
                if run_start.is_none() {
                    run_start = Some(tt);
                }
            } else if let Some(t0) = run_start.take() {
                if t - t0 >= BLANK_COLD_MIN_RUN {
                    n_blank_cold += 1;
                    push(LogitFlag::BlankCold { t0, t1: t - 1 });
                }
            }
        }
        // Le beam récupère-t-il des caractères perdus par le glouton ?
        if let Some((top1, _)) = nbest.first() {
            let extra = top1.chars().count() as i64 - greedy_text.chars().count() as i64;
            if extra > 2 {
                push(LogitFlag::BeamRecovered { extra });
            }
        }
        Self {
            logits: logits.to_vec(),
            t,
            c,
            charset: charset.to_vec(),
            blank_id,
            topk,
            argmax_path,
            greedy_text,
            nbest: nbest.to_vec(),
            beam_trace: Vec::new(),
            flags,
            n_hesitation,
            n_dedup,
            n_blank_cold,
        }
    }

    /// Construit la vue depuis les dernières sorties exposées par un
    /// reconnaisseur (`last_logits` + `last_nbest`) ; `None` s'il n'y a pas de
    /// logits (mock, pas encore de reconnaissance...).
    pub fn from_recognizer(rec: &dyn Recognizer) -> Option<Self> {
        let (data, t, c, charset, blank) = rec.last_logits()?;
        let nbest: Vec<(String, f64)> = rec.last_nbest().unwrap_or(&[]).to_vec();
        let mut v = Self::new(data, t, c, charset, blank, &nbest);
        v.beam_trace = rec.last_beam_trace().unwrap_or(&[]).to_vec();
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn charset4() -> Vec<char> {
        vec!['\u{0}', 'a', 'b', 'c']
    }

    /// Logits [T=10, C=4] avec chemin argmax [a,a,blank,b,b,b,blank,c,blank,blank]
    /// et une hésitation b/a au t=3.
    fn logits10() -> Vec<f32> {
        let path = [1usize, 1, 0, 2, 2, 2, 0, 3, 0, 0];
        let mut v = vec![-10.0f32; 10 * 4];
        for (t, &c) in path.iter().enumerate() {
            v[t * 4 + c] = 10.0;
        }
        // t=3 : b (2) top-1, a (1) proche → hésitation
        v[3 * 4 + 1] = 9.8;
        v
    }

    #[test]
    fn topk_argmax_et_greedy() {
        let v = LogitsView::new(&logits10(), 10, 4, &charset4(), 0, &[]);
        assert_eq!(v.argmax_path, vec![1, 1, 0, 2, 2, 2, 0, 3, 0, 0]);
        assert_eq!(v.greedy_text, "abc");
        assert_eq!(v.topk[3][0].0, 2); // b
        assert!((v.topk[3][0].1 - v.topk[3][1].1 - 0.2).abs() < 1e-6); // b=10, a=9.8
        assert_eq!(v.topk[3].len(), 4.min(TOPK).max(1).min(4)); // C=4 < TOPK=5
    }

    #[test]
    fn flags_dedup_hesitation() {
        let v = LogitsView::new(&logits10(), 10, 4, &charset4(), 0, &[]);
        // dédoublons : t=1 (a), t=4 et t=5 (b)
        assert_eq!(v.n_dedup, 3);
        assert!(v.flags.iter().any(|f| matches!(f, LogitFlag::Dedup { t: 1, c: 1 })));
        // hésitation au t=3 (|10-9.8| = 0.2 < 0.5, top-1 = b non-blank)
        assert_eq!(v.n_hesitation, 1);
        match &v.flags.iter().find(|f| matches!(f, LogitFlag::Hesitation { .. })).unwrap() {
            LogitFlag::Hesitation { t, a, b, delta } => {
                assert_eq!((*t, *a, *b), (3, 2, 1));
                assert!((*delta - 0.2).abs() < 1e-6);
            }
            _ => unreachable!(),
        }
        // pas de plage sans blank ici (blank top-1 à t=2, 6, 8, 9)
        assert_eq!(v.n_blank_cold, 0);
    }

    #[test]
    fn flag_blank_cold_sur_plage_longue() {
        // T=12, blank (0) jamais dans le top-3 (a,b,c toujours au-dessus)
        let t = 12;
        let c = 4;
        let mut l = vec![-10.0f32; t * c];
        for tt in 0..t {
            l[tt * c + 1] = 5.0;
            l[tt * c + 2] = 4.0;
            l[tt * c + 3] = 3.0;
        }
        let v = LogitsView::new(&l, t, c, &charset4(), 0, &[]);
        assert_eq!(v.n_blank_cold, 1);
        assert!(v.flags.iter().any(|f| matches!(f, LogitFlag::BlankCold { t0: 0, t1: 11 })));
        assert_eq!(v.greedy_text, "a"); // un seul segment non-blank
    }

    #[test]
    fn flag_beam_recovered() {
        let nbest = vec![("abcde".to_string(), -1.0), ("abc".to_string(), -2.0)];
        let v = LogitsView::new(&logits10(), 10, 4, &charset4(), 0, &nbest);
        // greedy = "abc" (3), beam top-1 = "abcde" (5) → +2, pas flagué (> 2 requis)
        assert!(!v.flags.iter().any(|f| matches!(f, LogitFlag::BeamRecovered { .. })));
        let nbest2 = vec![("abcdef".to_string(), -1.0)];
        let v2 = LogitsView::new(&logits10(), 10, 4, &charset4(), 0, &nbest2);
        assert!(v2.flags.iter().any(|f| matches!(f, LogitFlag::BeamRecovered { extra: 3 })));
    }

    #[test]
    fn char_diff_prefixe_suffixe() {
        let (pre, ga, gb, suf) = char_diff("le chat", "le chot");
        assert_eq!((pre.as_str(), ga.as_str(), gb.as_str(), suf.as_str()), ("le ch", "a", "o", "t"));
        assert_eq!(char_diff("abc", "abc"), ("abc".to_string(), String::new(), String::new(), String::new()));
        assert_eq!(char_diff("", "ab").1, "");
        let (_, ga, gb, _) = char_diff("", "ab");
        assert_eq!(gb, "ab");
    }

    #[test]
    fn dims_recalculees_si_incoherentes() {
        let v = LogitsView::new(&logits10(), 999, 4, &charset4(), 0, &[]);
        assert_eq!(v.t, 10); // 40 / 4
        assert_eq!(v.c, 4);
    }

    #[test]
    fn describe_nomme_les_classes() {
        let f = LogitFlag::Hesitation { t: 3, a: 2, b: 1, delta: 0.2 };
        let d = f.describe(&charset4());
        assert!(d.contains("t=3") && d.contains("'b'") && d.contains("'a'"), "d={d}");
        let f = LogitFlag::BlankCold { t0: 0, t1: 11 };
        assert!(f.describe(&charset4()).contains("blank"));
    }

    #[test]
    fn from_recognizer_none_sans_logits() {
        let m = crate::recognizer::MockRecognizer;
        assert!(LogitsView::from_recognizer(&m).is_none());
    }
}
