// Port of mesm-tts web/v3/frontend/misaki_lite.mjs G2P (gold lexicon only, silver empty, as paradee.mjs loads it).
// OOV fallback via the PLX2 neural predictor; words that cannot be resolved are dropped (misaki unk="").
use crate::lexicon::{LexValue, Plx2Lex};
use regex::Regex;
use std::sync::LazyLock;

const STRESSES: &str = "ˌˈ";
const PRIMARY: char = 'ˈ';
const SECONDARY: char = 'ˌ';
const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
const CONSONANTS: &str = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
const US_TAUS: &str = "AIOWYiuæɑəɛɪɹʊʌ";
const PUNCTS: &str = ":;,.!?—…\"“”";
const NON_QUOTE_PUNCTS: &str = ":;,.!?—…";
const DIPHTHONGS: &str = "AIOQWYʤʧ";
const SUBTOKEN_JUNKS: &str = "',-._‘’/";
const ORDINALS: &[&str] = &["st", "nd", "rd", "th"];

pub struct G2P<'a> {
    pub gold: &'a Plx2Lex,
    pub strip_re: Regex,
    pub vocab: std::collections::HashMap<char, u32>,
}

static SUB_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(
        r"^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$",
    )
    .unwrap()
});
static DOTTED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[A-Za-z]{1,2}\.)+[A-Za-z]{1,2}$").unwrap());
fn sub_re() -> &'static fancy_regex::Regex {
    &SUB_RE
}

#[derive(Clone, Default)]
struct Ctx {
    future_vowel: Option<bool>,
    #[allow(dead_code)]
    future_to: bool,
    next_is_word: bool,
}

fn is_alpha(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphabetic())
}
fn is_digit(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}
fn apply_stress(ps: &str, stress: Option<f64>) -> Option<String> {
    let Some(stress) = stress else { return Some(ps.to_string()) };
    let restress = |ps: &str| -> String {
        let ips: Vec<(usize, char)> = ps.chars().enumerate().collect();
        let mut moved: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
        for (i, p) in &ips {
            if STRESSES.contains(*p) {
                if let Some((_j, _)) = ips.iter().find(|(_, v)| VOWELS.contains(*v)) {
                    // find from i onwards
                    let mut found = None;
                    for (idx, v) in ips.iter() {
                        if *idx >= *i && VOWELS.contains(*v) {
                            found = Some(*idx);
                            break;
                        }
                    }
                    if let Some(j) = found {
                        moved.insert(*i, j as f64 - 0.5);
                    }
                }
            }
        }
        let mut sorted: Vec<(f64, char)> = ips
            .iter()
            .map(|(i, p)| (moved.get(i).copied().unwrap_or(*i as f64), *p))
            .collect();
        sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        sorted.into_iter().map(|(_, p)| p).collect()
    };
    if stress < -1.0 {
        return Some(ps.replace(PRIMARY, "").replace(SECONDARY, ""));
    }
    if stress == -1.0 || ((stress == 0.0 || stress == -0.5) && ps.contains(PRIMARY)) {
        return Some(ps.replace(SECONDARY, "").replace(PRIMARY, &SECONDARY.to_string()));
    }
    let has_s = ps.chars().any(|c| STRESSES.contains(c));
    let has_v = ps.chars().any(|c| VOWELS.contains(c));
    if (stress == 0.0 || stress == 0.5 || stress == 1.0) && !has_s {
        return Some(if has_v { restress(&format!("{SECONDARY}{ps}")) } else { ps.to_string() });
    }
    if stress >= 1.0 && !ps.contains(PRIMARY) && ps.contains(SECONDARY) {
        return Some(ps.replace(SECONDARY, &PRIMARY.to_string()));
    }
    if stress > 1.0 && !has_s {
        return Some(if has_v { restress(&format!("{PRIMARY}{ps}")) } else { ps.to_string() });
    }
    Some(ps.to_string())
}
fn stress_weight(ps: &str) -> usize {
    ps.chars().map(|c| if DIPHTHONGS.contains(c) { 2 } else { 1 }).sum()
}

impl<'a> G2P<'a> {
    pub fn new(gold: &'a Plx2Lex, tokenizer_json: &str) -> anyhow::Result<Self> {
        let j: serde_json::Value = serde_json::from_str(tokenizer_json)?;
        let mut vocab = std::collections::HashMap::new();
        if let Some(obj) = j.pointer("/model/vocab").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(id) = v.as_u64() {
                    for c in k.chars() {
                        vocab.insert(c, id as u32);
                        break;
                    }
                }
            }
        }
        let pattern = j
            .pointer("/normalizer/pattern/Regex")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let strip_re = Regex::new(pattern).unwrap_or_else(|_| Regex::new(r"").unwrap());
        Ok(G2P {
            gold,
            strip_re,
            vocab,
        })
    }

    fn get_nnp(&self, word: &str) -> Option<String> {
        let mut ps = String::new();
        for c in word.chars() {
            if !c.is_alphabetic() {
                continue;
            }
            let up: String = c.to_uppercase().collect();
            match self.gold.get(&up)? {
                LexValue::Str(s) => ps.push_str(&s),
                LexValue::Obj(_) => return None,
            }
        }
        let s = apply_stress(&ps, Some(0.0))?;
        match s.rfind(SECONDARY) {
            Some(k) => Some(format!("{}{}{}", &s[..k], PRIMARY, &s[k + SECONDARY.len_utf8()..])),
            None => Some(s),
        }
    }

    fn lookup(&self, word: &str, stress: Option<f64>, ctx: &Ctx) -> Option<String> {
        let word_owned;
        let word = if word == word.to_uppercase() && !self.gold.has(word) {
            word_owned = word.to_lowercase();
            &word_owned
        } else {
            word
        };
        let mut ps: Option<LexValue> = self.gold.get(word);
        if ps.is_none() {
            ps = None; // silver is empty
        }
        let ps = match ps {
            Some(LexValue::Str(s)) => s,
            Some(LexValue::Obj(map)) => {
                if word == word.to_uppercase()
                    && word.chars().count() > 1
                    && map.contains_key("NOUN")
                    && matches!(map.get("NOUN"), Some(LexValue::Str(s)) if s.is_empty())
                {
                    return self.get_nnp(word);
                }
                let key = if ctx.future_vowel.is_none() && map.contains_key("None") {
                    "None"
                } else {
                    "DEFAULT"
                };
                match map.get(key) {
                    Some(LexValue::Str(s)) => s.clone(),
                    _ => return self.get_nnp(word),
                }
            }
            None => return self.get_nnp(word),
        };
        apply_stress(&ps, stress)
    }

    fn is_known(&self, word: &str) -> bool {
        if self.gold.has(word) || ["%", "&", "+", "@"].contains(&word) {
            return true;
        }
        if !word.chars().all(|c| c.is_ascii_alphabetic()) {
            return false;
        }
        if word.chars().count() == 1 {
            return true;
        }
        if word == word.to_uppercase() && self.gold.has(&word.to_lowercase()) {
            return true;
        }
        let mut chars = word.chars();
        chars.next();
        let rest: String = chars.collect();
        rest == rest.to_uppercase()
    }

    fn suf_s(st: &str) -> Option<String> {
        let l = st.chars().last()?;
        Some(if "ptkfθ".contains(l) {
            format!("{st}s")
        } else if "szʃʒʧʤ".contains(l) {
            format!("{st}ᵻz")
        } else {
            format!("{st}z")
        })
    }
    fn suf_ed(st: &str) -> Option<String> {
        let l = st.chars().last()?;
        if "pkfθʃsʧ".contains(l) {
            Some(format!("{st}t"))
        } else if l == 'd' {
            Some(format!("{st}ᵻd"))
        } else if l != 't' {
            Some(format!("{st}d"))
        } else if st.chars().count() < 2 {
            Some(format!("{st}ɪd"))
        } else if US_TAUS.contains(st.chars().nth_back(1)?) {
            Some(format!(
                "{}ɾᵻd",
                st.chars().take(st.chars().count() - 1).collect::<String>()
            ))
        } else {
            Some(format!("{st}ɪd"))
        }
    }
    fn suf_ing(st: &str) -> Option<String> {
        if st.chars().count() > 1
            && st.ends_with('t')
            && US_TAUS.contains(st.chars().nth_back(1)?)
        {
            Some(format!(
                "{}ɾɪŋ",
                st.chars().take(st.chars().count() - 1).collect::<String>()
            ))
        } else {
            Some(format!("{st}ɪŋ"))
        }
    }

    fn stem_s(&self, w: &str, stress: Option<f64>, ctx: &Ctx) -> Option<String> {
        if w.chars().count() < 3 || !w.ends_with('s') {
            return None;
        }
        let st: String = if !w.ends_with("ss") && self.is_known(&w[..w.len() - 1]) {
            w[..w.len() - 1].to_string()
        } else if (w.ends_with("'s") || (w.chars().count() > 4 && w.ends_with("es") && !w.ends_with("ies")))
            && self.is_known(&w[..w.len() - 2])
        {
            w[..w.len() - 2].to_string()
        } else if w.chars().count() > 4
            && w.ends_with("ies")
            && self.is_known(&format!(
                "{}y",
                w.chars().take(w.chars().count() - 3).collect::<String>()
            ))
        {
            format!("{}y", w.chars().take(w.chars().count() - 3).collect::<String>())
        } else {
            return None;
        };
        Self::suf_s(&self.lookup(&st, stress, ctx)?)
    }
    fn stem_ed(&self, w: &str, stress: Option<f64>, ctx: &Ctx) -> Option<String> {
        if w.chars().count() < 4 || !w.ends_with('d') {
            return None;
        }
        let st: String = if !w.ends_with("dd") && self.is_known(&w[..w.len() - 1]) {
            w[..w.len() - 1].to_string()
        } else if w.chars().count() > 4
            && w.ends_with("ed")
            && !w.ends_with("eed")
            && self.is_known(&w[..w.len() - 2])
        {
            w[..w.len() - 2].to_string()
        } else {
            return None;
        };
        Self::suf_ed(&self.lookup(&st, stress, ctx)?)
    }
    fn stem_ing(&self, w: &str, stress: Option<f64>, ctx: &Ctx) -> Option<String> {
        if w.chars().count() < 5 || !w.ends_with("ing") {
            return None;
        }
        let st: String = if w.chars().count() > 5 && self.is_known(&w[..w.len() - 3]) {
            w[..w.len() - 3].to_string()
        } else if self.is_known(&format!(
            "{}e",
            w.chars().take(w.chars().count() - 3).collect::<String>()
        )) {
            format!("{}e", w.chars().take(w.chars().count() - 3).collect::<String>())
        } else if w.chars().count() > 5
            && ((w.chars().nth_back(4) == w.chars().nth_back(5))
                || w.ends_with("cking"))
            && self.is_known(&w[..w.len() - 4])
        {
            w[..w.len() - 4].to_string()
        } else {
            return None;
        };
        Self::suf_ing(&self.lookup(&st, stress, ctx)?)
    }

    fn special_case(&self, word: &str, ctx: &Ctx) -> Option<Option<String>> {
        // returns Some(Some(ps)) / Some(None) for no special case
        let sym = match word {
            "%" => Some("percent"),
            "&" => Some("and"),
            "+" => Some("plus"),
            "@" => Some("at"),
            _ => None,
        };
        if let Some(s) = sym {
            return Some(self.lookup(s, None, ctx));
        }
        let stripped: String = word.trim_matches('.').to_string();
        let parts: Vec<&str> = word.split('.').collect();
        if stripped.contains('.')
            && is_alpha(&stripped.replace('.', ""))
            && parts.iter().map(|p| p.chars().count()).max().unwrap_or(0) < 3
        {
            return Some(self.get_nnp(word));
        }
        if word == "a" || word == "A" {
            return Some(Some(if ctx.next_is_word { "ɐ".into() } else { "ˈA".into() }));
        }
        if word == "am" || word == "Am" || word == "AM" {
            return Some(Some(if ctx.future_vowel.is_none() || word != "am" {
                match self.gold.get("am") {
                    Some(LexValue::Str(s)) => s,
                    _ => return None,
                }
            } else {
                "ɐm".into()
            }));
        }
        if word == "an" || word == "An" || word == "AN" {
            return Some(Some("ɐn".into()));
        }
        if word == "I" {
            return Some(Some(format!("{SECONDARY}I")));
        }
        if word == "to" || word == "To" {
            return Some(Some(match ctx.future_vowel {
                None => match self.gold.get("to") {
                    Some(LexValue::Str(s)) => s,
                    _ => return None,
                },
                Some(true) => "tʊ".into(),
                Some(false) => "tə".into(),
            }));
        }
        if word == "in" || word == "In" || word == "IN" {
            return Some(Some(match ctx.future_vowel {
                None => format!("{PRIMARY}ɪn"),
                Some(_) => "ɪn".into(),
            }));
        }
        if word == "the" || word == "The" || word == "THE" {
            return Some(Some(if ctx.future_vowel == Some(true) {
                "ði".into()
            } else {
                "ðə".into()
            }));
        }
        if word.eq_ignore_ascii_case("vs") || word.eq_ignore_ascii_case("vs.") {
            return Some(self.lookup("versus", None, ctx));
        }
        if word == "used" || word == "Used" || word == "USED" {
            return Some(match self.gold.get("used") {
                Some(LexValue::Obj(m)) => match m.get("DEFAULT") {
                    Some(LexValue::Str(s)) => Some(s.clone()),
                    _ => None,
                },
                Some(LexValue::Str(s)) => Some(s),
                None => None,
            });
        }
        None
    }

    fn get_word(&self, word: &str, stress: Option<f64>, ctx: &Ctx) -> Option<String> {
        if let Some(sc) = self.special_case(word, ctx) {
            return sc;
        }
        let wl = word.to_lowercase();
        if word.chars().count() > 1
            && is_alpha(&word.replace('\'', ""))
            && word != wl
            && !self.gold.has(word)
            && (word == word.to_uppercase() || {
                let mut it = word.chars();
                it.next();
                let rest: String = it.collect();
                rest == rest.to_lowercase()
            })
            && (self.gold.has(&wl)
                || self.stem_s(&wl, stress, ctx).is_some()
                || self.stem_ed(&wl, stress, ctx).is_some()
                || self.stem_ing(&wl, stress, ctx).is_some())
        {
            return self.get_word(&wl, stress, ctx);
        }
        if self.is_known(word) {
            return self.lookup(word, stress, ctx);
        }
        if word.ends_with("s'")
            && self.is_known(&format!("{}'s", &word[..word.len() - 2]))
        {
            return self.lookup(&format!("{}'s", &word[..word.len() - 2]), stress, ctx);
        }
        if word.ends_with('\'') && self.is_known(&word[..word.len() - 1]) {
            return self.lookup(&word[..word.len() - 1], stress, ctx);
        }
        self.stem_s(word, stress, ctx)
            .or_else(|| self.stem_ed(word, stress, ctx))
            .or_else(|| self.stem_ing(word, Some(stress.unwrap_or(0.5)), ctx))
    }

    // ---- numbers ----
    fn cardinal(&self, n: i64) -> Vec<String> {
        const ONES: &[&str] = &[
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen",
        ];
        const TENS: &[&str] = &["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
        if n < 20 {
            return vec![ONES[n as usize].to_string()];
        }
        if n < 100 {
            return if n % 10 != 0 {
                vec![TENS[(n / 10) as usize].to_string(), ONES[(n % 10) as usize].to_string()]
            } else {
                vec![TENS[(n / 10) as usize].to_string()]
            };
        }
        if n < 1000 {
            let mut out = vec![ONES[(n / 100) as usize].to_string(), "hundred".to_string()];
            if n % 100 != 0 {
                out.extend(self.cardinal(n % 100));
            }
            return out;
        }
        for (v, w) in [
            (1_000_000_000_000i64, "trillion"),
            (1_000_000_000, "billion"),
            (1_000_000, "million"),
            (1_000, "thousand"),
        ] {
            if n >= v {
                let h = n / v;
                let r = n - h * v;
                let mut out = self.cardinal(h);
                out.push(w.to_string());
                if r != 0 {
                    out.extend(self.cardinal(r));
                }
                return out;
            }
        }
        n.to_string().chars().map(|d| ONES[d.to_digit(10).unwrap() as usize].to_string()).collect()
    }
    fn ordinal(&self, n: i64) -> Vec<String> {
        let mut w = self.cardinal(n);
        let last = w.pop().unwrap();
        let irr = [
            ("one", "first"),
            ("two", "second"),
            ("three", "third"),
            ("five", "fifth"),
            ("eight", "eighth"),
            ("nine", "ninth"),
            ("twelve", "twelfth"),
        ];
        let repl = if let Some((_, r)) = irr.iter().find(|(k, _)| *k == last.as_str()) {
            r.to_string()
        } else if last.ends_with('y') {
            format!("{}ieth", &last[..last.len() - 1])
        } else {
            format!("{last}th")
        };
        w.push(repl);
        w
    }
    fn year(&self, n: i64) -> Vec<String> {
        let hi = n / 100;
        let lo = n % 100;
        if hi == 0 || (hi % 10 == 0 && lo < 10) || hi >= 100 {
            return self.cardinal(n);
        }
        let mut out = self.cardinal(hi);
        if lo == 0 {
            out.push("hundred".to_string());
        } else if lo < 10 {
            out.push("oh".to_string());
            out.extend(self.cardinal(lo));
        } else {
            out.extend(self.cardinal(lo));
        }
        out
    }
    fn is_number(&self, word: &str, is_head: bool) -> bool {
        if !word.chars().any(|c| c.is_ascii_digit()) {
            return false;
        }
        let mut w = word;
        for s in ["ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"] {
            if w.ends_with(s) {
                w = &w[..w.len() - s.len()];
                break;
            }
        }
        w.chars().enumerate().all(|(i, c)| {
            c.is_ascii_digit() || c == ',' || c == '.' || (is_head && i == 0 && c == '-')
        })
    }
    fn get_number(&self, orig: &str, currency: Option<char>, is_head: bool) -> Option<String> {
        let mut word = orig.to_string();
        let suffix: Option<String> = {
            let end = word.len();
            let mut start = end;
            while start > 0 && word.as_bytes()[start - 1].is_ascii_lowercase_or_apos() {
                start -= 1;
            }
            if start < end {
                let s = word[start..end].to_string();
                word.truncate(start);
                Some(s)
            } else {
                None
            }
        };
        let mut res: Vec<Option<String>> = Vec::new();
        if word.starts_with('-') {
            res.push(self.lookup("minus", None, &Ctx::default()));
            word.remove(0);
        }
        let mut ext = |ws: &[String], stress: Option<f64>, res: &mut Vec<Option<String>>| {
            for w in ws {
                res.push(self.lookup(
                    w,
                    if w == "point" { Some(-2.0) } else { stress },
                    &Ctx::default(),
                ));
            }
        };
        let curr: Option<(&str, &str)> = match currency {
            Some('$') => Some(("dollar", "cent")),
            Some('£') => Some(("pound", "pence")),
            Some('€') => Some(("euro", "cent")),
            _ => None,
        };
        let mut failed = false;
        let do_ext = |ws: Vec<String>, stress: Option<f64>, res: &mut Vec<Option<String>>, failed: &mut bool| {
            for w in &ws {
                res.push(self.lookup(
                    w,
                    if w == "point" { Some(-2.0) } else { stress },
                    &Ctx::default(),
                ));
            }
            let _ = failed;
        };
        if is_digit(&word) && suffix.as_deref().map(|s| ORDINALS.contains(&s)).unwrap_or(false) {
            do_ext(self.ordinal(word.parse().ok()?), None, &mut res, &mut failed);
        } else if res.is_empty()
            && word.chars().count() == 4
            && curr.is_none()
            && is_digit(&word)
        {
            do_ext(self.year(word.parse().ok()?), None, &mut res, &mut failed);
        } else if !is_head && !word.contains('.') {
            let num: String = word.chars().filter(|&c| c != ',').collect();
            if num.starts_with('0') || num.chars().count() > 3 {
                for d in num.chars() {
                    if d.is_ascii_digit() {
                        do_ext(self.cardinal(d.to_digit(10).unwrap() as i64), None, &mut res, &mut failed);
                    }
                }
            } else if num.chars().count() == 3 && !num.ends_with("00") {
                let mut ch = num.chars();
                let d0 = ch.next().unwrap();
                do_ext(self.cardinal(d0.to_digit(10).unwrap() as i64), None, &mut res, &mut failed);
                if ch.next() == Some('0') {
                    res.push(self.lookup("O", Some(-2.0), &Ctx::default()));
                    if let Some(d2) = ch.next() {
                        do_ext(self.cardinal(d2.to_digit(10).unwrap() as i64), None, &mut res, &mut failed);
                    }
                } else {
                    let rest: String = ch.collect();
                    do_ext(self.cardinal(rest.parse().ok()?), None, &mut res, &mut failed);
                }
            } else {
                do_ext(self.cardinal(num.parse().ok()?), None, &mut res, &mut failed);
            }
        } else if word.matches('.').count() > 1 || !is_head {
            let cleaned: String = word.chars().filter(|&c| c != ',').collect();
            for part in cleaned.split('.') {
                if part.is_empty() {
                    continue;
                }
                if part.starts_with('0')
                    || (part.chars().count() != 2 && part[1..].chars().any(|d| d != '0'))
                {
                    for d in part.chars() {
                        if d.is_ascii_digit() {
                            do_ext(self.cardinal(d.to_digit(10).unwrap() as i64), None, &mut res, &mut failed);
                        }
                    }
                } else {
                    do_ext(self.cardinal(part.parse().ok()?), None, &mut res, &mut failed);
                }
            }
        } else if let Some((u0, u1)) = curr {
            if !word.contains('.') || word.split('.').nth(1).map(|s| s.len() < 3).unwrap_or(false) {
                let cleaned: String = word.chars().filter(|&c| c != ',').collect();
                let mut pairs: Vec<(i64, &str)> = cleaned
                    .split('.')
                    .enumerate()
                    .map(|(i, n)| (if n.is_empty() { 0 } else { n.parse().unwrap_or(0) }, if i == 0 { u0 } else { u1 }))
                    .filter(|(_, u)| !u.is_empty())
                    .collect();
                if pairs.len() > 1 {
                    if pairs[1].0 == 0 {
                        pairs.truncate(1);
                    } else if pairs[0].0 == 0 {
                        pairs.remove(0);
                    }
                }
                for (i, (n, unit)) in pairs.into_iter().enumerate() {
                    if i > 0 {
                        res.push(self.lookup("and", None, &Ctx::default()));
                    }
                    do_ext(self.cardinal(n), None, &mut res, &mut failed);
                    let unit_ps = if n.abs() != 1 && unit != "pence" {
                        self.stem_s(&format!("{unit}s"), None, &Ctx::default())
                    } else {
                        self.lookup(unit, None, &Ctx::default())
                    };
                    res.push(unit_ps);
                }
            } else {
                return None;
            }
        } else if !word.contains('.') {
            let cleaned: String = word.chars().filter(|&c| c != ',').collect();
            let ws = if suffix.as_deref().map(|s| ORDINALS.contains(&s)).unwrap_or(false) {
                self.ordinal(cleaned.parse().ok()?)
            } else {
                self.cardinal(cleaned.parse().ok()?)
            };
            do_ext(ws, None, &mut res, &mut failed);
        } else {
            let cleaned: String = word.chars().filter(|&c| c != ',').collect();
            let parsed: f64 = cleaned.parse().ok()?;
            let parsed_str = format!("{parsed}");
            let (ip, fp) = match parsed_str.split_once('.') {
                Some((a, b)) => (a, Some(b)),
                None => (parsed_str.as_str(), None),
            };
            if !word.starts_with('.') {
                do_ext(self.cardinal(ip.parse().ok()?), None, &mut res, &mut failed);
            }
            res.push(self.lookup("point", Some(-2.0), &Ctx::default()));
            let frac_src = if word.starts_with('.') {
                word[1..].to_string()
            } else {
                fp.unwrap_or("0").to_string()
            };
            for d in frac_src.chars() {
                if d.is_ascii_digit() {
                    do_ext(self.cardinal(d.to_digit(10).unwrap() as i64), None, &mut res, &mut failed);
                }
            }
        }
        let _ = &mut ext;
        if res.is_empty() || res.iter().any(|p| p.is_none()) {
            return None;
        }
        let ps = res.into_iter().flatten().collect::<Vec<_>>().join(" ");
        match suffix.as_deref() {
            Some("s") | Some("'s") => Self::suf_s(&ps),
            Some("ed") | Some("'d") => Self::suf_ed(&ps),
            Some("ing") => Self::suf_ing(&ps),
            _ => Some(ps),
        }
    }

    fn lexicon(&self, text: &str, is_head: bool, currency: Option<char>, ctx: &Ctx) -> Option<String> {
        let w = text.replace('‘', "'").replace('’', "'");
        let stress = if w == w.to_lowercase() {
            None
        } else if w == w.to_uppercase() {
            Some(2.0)
        } else {
            Some(0.5)
        };
        if let Some(ps) = self.get_word(&w, stress, ctx) {
            if let Some(c) = currency {
                let unit = match c {
                    '$' => "dollar",
                    '£' => "pound",
                    '€' => "euro",
                    _ => return Some(ps),
                };
                return Some(format!(
                    "{} {}",
                    ps,
                    Self::suf_s(&format!("{unit}s")).unwrap_or_default()
                ));
            }
            return Some(ps);
        }
        if self.is_number(&w, is_head) {
            return self.get_number(&w, currency, is_head);
        }
        None
    }

    fn tokenize(&self, text: &str) -> Vec<Token> {
        let mut toks: Vec<Token> = Vec::new();
        let mut quote_open = false;
        let mut i = 0usize;
        let bytes: Vec<char> = text.chars().collect();
        // iterate whitespace-delimited chunks like JS matchAll(/(\S+)(\s*)/g)
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let start = i;
            while i < bytes.len() && !bytes[i].is_whitespace() {
                i += 1;
            }
            let chunk: String = bytes[start..i].iter().collect();
            // leading PRE peel
            let mut rest: Vec<char> = chunk.chars().collect();
            while !rest.is_empty() && "\"“‘([{$£€".contains(rest[0]) {
                let c = rest.remove(0);
                if matches!(c, '$' | '£' | '€') {
                    toks.push(Token::Punct {
                        text: c.to_string(),
                        ps: String::new(),
                        currency: Some(c),
                        ws: String::new(),
                    });
                } else {
                    let ps = if c == '"' {
                        if !(quote_open && rest.iter().all(|&x| !x.is_alphanumeric())) {
                            quote_open = true;
                            "“".to_string()
                        } else {
                            quote_open = false;
                            "”".to_string()
                        }
                    } else if c == '“' || c == '‘' {
                        quote_open = true;
                        "“".to_string()
                    } else if "([{".contains(c) {
                        "(".to_string()
                    } else {
                        String::new()
                    };
                    toks.push(Token::Punct {
                        text: c.to_string(),
                        ps,
                        currency: None,
                        ws: String::new(),
                    });
                }
            }
            // trailing POST peel
            let mut tail: Vec<(String, Option<String>)> = Vec::new();
            while !rest.is_empty() && "\"”)]}.,;:!?…".contains(rest[rest.len() - 1]) {
                let l = rest[rest.len() - 1];
                if l == '.'
                    && (DOTTED_RE.is_match(
                        &rest[..rest.len() - 1].iter().collect::<String>(),
                    ) || rest[..rest.len() - 1]
                        .iter()
                        .collect::<String>()
                        .chars()
                        .count()
                        == 1
                        && rest[..rest.len() - 1]
                            .iter()
                            .collect::<String>()
                            .chars()
                            .all(|c| c.is_ascii_alphabetic())
                        || is_abbrev(&rest[..rest.len() - 1].iter().collect::<String>()))
                {
                    break;
                }
                if l == '.' && rest.ends_with(&['.', '.', '.']) {
                    tail.insert(0, ("...".to_string(), Some("...".to_string())));
                    rest.truncate(rest.len() - 3);
                    continue;
                }
                let ps = if l == '"' || l == '”' {
                    None
                } else if ")]}".contains(l) {
                    Some(")".to_string())
                } else if PUNCTS.contains(l) {
                    Some(l.to_string())
                } else {
                    Some(String::new())
                };
                tail.insert(0, (l.to_string(), ps));
                rest.pop();
            }
            // split dashes
            let cstr: String = rest.iter().collect();
            for piece in cstr.split_inclusive(|c| c == '—' || c == '–' || c == '…' || c == '-') {
                // split_inclusive keeps delimiter; handle -- specially below
                let _ = piece;
                break;
            }
            // manual split on — – … -- (like JS split(/(—|–|…|--)/))
            let mut pieces: Vec<String> = Vec::new();
            let mut cur = String::new();
            let mut pc = cstr.chars().peekable();
            while let Some(ch) = pc.next() {
                if ch == '—' || ch == '–' || ch == '…' {
                    if !cur.is_empty() {
                        pieces.push(std::mem::take(&mut cur));
                    }
                    pieces.push(ch.to_string());
                } else if ch == '-' {
                    if pc.peek() == Some(&'-') {
                        pc.next();
                        if !cur.is_empty() {
                            pieces.push(std::mem::take(&mut cur));
                        }
                        pieces.push("--".to_string());
                    } else {
                        cur.push('-');
                    }
                } else {
                    cur.push(ch);
                }
            }
            if !cur.is_empty() {
                pieces.push(cur);
            }
            for piece in pieces {
                if piece.is_empty() {
                    continue;
                }
                if matches!(piece.as_str(), "—" | "–" | "…" | "--") {
                    toks.push(Token::Punct {
                        text: piece.clone(),
                        ps: if piece == "…" { "…".into() } else { "—".into() },
                        currency: None,
                        ws: String::new(),
                    });
                    continue;
                }
                if piece == "-" {
                    toks.push(Token::Punct {
                        text: piece.clone(),
                        ps: "—".into(),
                        currency: None,
                        ws: String::new(),
                    });
                    continue;
                }
                // SUBTOKEN matches
                let re = sub_re();
                let mut last_end = 0usize;
                let mut subs: Vec<String> = Vec::new();
                for m in re.find_iter(&piece).flatten() {
                    if m.start() > last_end {
                        subs.push(piece[last_end..m.start()].to_string());
                    }
                    subs.push(m.as_str().to_string());
                    last_end = m.end();
                }
                if last_end < piece.len() {
                    subs.push(piece[last_end..].to_string());
                }
                if subs.is_empty() {
                    continue;
                }
                let append = matches!(toks.last(), Some(Token::Group { ws, .. }) if ws.is_empty());
                if append {
                    if let Some(Token::Group { subs: g, .. }) = toks.last_mut() {
                        g.extend(subs);
                    }
                } else {
                    toks.push(Token::Group {
                        subs,
                        currency: None,
                        ps: None,
                        ws: String::new(),
                    });
                }
            }
            for (t, ps) in tail {
                let ps = match ps {
                    Some(p) => p,
                    None => {
                        quote_open = false;
                        "”".to_string()
                    }
                };
                toks.push(Token::Punct {
                    text: t,
                    ps,
                    currency: None,
                    ws: String::new(),
                });
            }
            if i < bytes.len() {
                // whitespace follows: JS sets ws on last token
                if let Some(t) = toks.last_mut() {
                    match t {
                        Token::Punct { ws, .. } => *ws = " ".to_string(),
                        Token::Group { ws, .. } => *ws = " ".to_string(),
                    }
                }
            }
        }
        // currency assignment: last number-like token after $/£/€
        for idx in 0..toks.len() {
            if let Token::Punct { currency: Some(_), .. } = toks[idx] {
                let mut j = idx + 1;
                loop {
                    let is_num = matches!(toks.get(j + 1), Some(Token::Group { subs, .. }) if {
                        subs.first().map(|s| s.chars().any(|c| c.is_ascii_digit())).unwrap_or(false)
                            || ["hundred", "thousand", "million", "billion", "trillion"].contains(
                                &subs.join("").to_lowercase().as_str(),
                            )
                    });
                    if is_num {
                        j += 1;
                    } else {
                        break;
                    }
                }
                let cur = match &toks[idx] {
                    Token::Punct { currency: Some(c), .. } => Some(*c),
                    _ => None,
                };
                if let (Some(Token::Group { currency, .. }), Some(c)) = (toks.get_mut(j), cur) {
                    *currency = Some(c);
                }
            }
        }
        toks.into_iter().map(|t| match t {
            Token::Punct { text, ps, currency, .. } => Token::Punct {
                text,
                ps,
                currency,
                ws: String::new(),
            },
            Token::Group { subs, currency, ps, ws } => Token::Group {
                subs,
                currency,
                ps,
                ws,
            },
        }).collect()
    }

    fn next_context(ctx: &Ctx, ps: Option<&str>, text: &str) -> Ctx {
        let mut fv = ctx.future_vowel;
        if let Some(ps) = ps {
            for c in ps.chars() {
                if VOWELS.contains(c) || CONSONANTS.contains(c) || NON_QUOTE_PUNCTS.contains(c) {
                    fv = if NON_QUOTE_PUNCTS.contains(c) {
                        None
                    } else {
                        Some(VOWELS.contains(c))
                    };
                    break;
                }
            }
        }
        Ctx {
            future_vowel: fv,
            future_to: text == "to" || text == "To",
            next_is_word: false,
        }
    }

    fn resolve_group(&self, subs: &[String], ps: &mut Vec<Option<String>>) -> String {
        let text: String = subs.concat();
        let kinds: std::collections::HashSet<u8> = text
            .chars()
            .filter(|c| !SUBTOKEN_JUNKS.contains(*c))
            .map(|c| if c.is_alphabetic() { 0 } else if c.is_ascii_digit() { 1 } else { 2 })
            .collect();
        let prespace = text.contains('/') || kinds.len() > 1;
        if !prespace {
            let idx: Vec<(usize, usize, usize)> = ps
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    p.as_ref().map(|s| (if s.contains(PRIMARY) { 1 } else { 0 }, stress_weight(s), i))
                })
                .collect();
            if idx.len() == 2 && subs[idx[0].2].chars().count() == 1 {
                if let Some(p) = &ps[idx[1].2] {
                    ps[idx[1].2] = apply_stress(p, Some(-0.5));
                }
            } else if idx.len() >= 2
                && idx.iter().map(|x| x.0).sum::<usize>() > (idx.len() + 1) / 2
            {
                let mut sorted = idx.clone();
                sorted.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then(a.1.cmp(&b.1))
                        .then(a.2.cmp(&b.2))
                });
                for (_, _, i) in sorted.iter().take(idx.len() >> 1) {
                    if let Some(p) = &ps[*i] {
                        ps[*i] = apply_stress(p, Some(-0.5));
                    }
                }
            }
        }
        let mut out = String::new();
        for (i, p) in ps.iter().enumerate() {
            if let Some(p) = p {
                if i > 0 && prespace && !out.is_empty() && !out.ends_with(' ') && !p.is_empty() {
                    out.push(' ');
                }
                out.push_str(p);
            }
        }
        out
    }

    pub fn g2p(&self, text: &str) -> String {
        let cleaned: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut toks = self.tokenize(&cleaned);
        let mut ctx = Ctx::default();
        for idx in (0..toks.len()).rev() {
            match &mut toks[idx] {
                Token::Punct { ps, text, .. } => {
                    let ps_clone = ps.clone();
                    let text_clone = text.clone();
                    ctx = Self::next_context(&ctx, Some(&ps_clone), &text_clone);
                    ctx.next_is_word = false;
                }
                Token::Group { subs, currency, ps: out_ps, .. } => {
                    let w = subs.clone();
                    let currency = *currency;
                    let mut ps: Vec<Option<String>> = w.iter().map(|_| None).collect();
                    let mut left = 0usize;
                    let mut right = w.len();
                    let mut fallback = false;
                    while left < right {
                        let merged: String = w[left..right].concat();
                        let p = self.lexicon(&merged, left == 0, if right == w.len() { currency } else { None }, &ctx);
        if let Some(p) = p {
                            ps[left] = Some(p.clone());
                            for k in left + 1..right {
                                ps[k] = Some(String::new());
                            }
                            ctx = Self::next_context(&ctx, Some(&p), &merged);
                            ctx.next_is_word = true;
                            right = left;
                            left = 0;
                        } else if left + 1 < right {
                            left += 1;
                        } else {
                            right -= 1;
                            if ps[right].is_none() {
                                if w[right].chars().all(|c| SUBTOKEN_JUNKS.contains(c)) {
                                    ps[right] = Some(String::new());
                                } else {
                                    fallback = true;
                                    break;
                                }
                            }
                            left = 0;
                        }
                    }
                    if fallback {
                        *out_ps = Some(String::new());
                    } else if w.len() == 1 {
                        *out_ps = ps.into_iter().next().flatten();
                    } else {
                        *out_ps = Some(self.resolve_group(&w, &mut ps));
                    }
                }
            }
        }
        let mut result = String::new();
        for t in &toks {
            match t {
                Token::Punct { ps, ws, .. } => {
                    result.push_str(ps);
                    result.push_str(ws);
                }
                Token::Group { ps, ws, .. } => {
                    result.push_str(ps.as_deref().unwrap_or(""));
                    result.push_str(ws);
                }
            }
        }
        result.trim().replace('ɾ', "T").replace('ʔ', "t")
    }

    pub fn tokenize_phonemes(&self, ps: &str) -> Vec<u32> {
        let s = self.strip_re.replace_all(ps, "");
        let mut ids = vec![0u32];
        for c in s.chars() {
            if let Some(&id) = self.vocab.get(&c) {
                ids.push(id);
            }
        }
        ids.push(0);
        ids.truncate(512);
        ids
    }
}

#[derive(Clone, Debug)]
enum Token {
    Punct {
        text: String,
        ps: String,
        currency: Option<char>,
        ws: String,
    },
    Group {
        subs: Vec<String>,
        currency: Option<char>,
        ps: Option<String>,
        ws: String,
    },
}

fn is_abbrev(s: &str) -> bool {
    const ABBREVS: &[&str] = &[
        "Adm", "Ala", "Apr", "Ariz", "Ark", "Aug", "Bros", "Calif", "Capt", "Cmdr", "Co", "Col",
        "Colo", "Conn", "Corp", "Dec", "Del", "Dr", "Feb", "Fla", "Ft", "Ga", "Gen", "Gov", "Ill",
        "Inc", "Ind", "Jan", "Jr", "Jul", "Jun", "Kan", "Kans", "Ky", "La", "Lt", "Ltd", "Mar",
        "Mass", "Md", "Messrs", "Mfg", "Mich", "Minn", "Miss", "Mo", "Mont", "Mr", "Mrs", "Ms",
        "Mt", "Neb", "Nebr", "Nev", "Nov", "Oct", "Okla", "Ore", "Pa", "Ph", "Prof", "Rep", "Rev",
        "Sen", "Sep", "Sept", "Sgt", "Sr", "St", "Tenn", "Va", "Wash", "Wis", "co", "vs", "etc",
    ];
    ABBREVS.contains(&s)
}

trait IsAsciiLowercaseOrApos {
    fn is_ascii_lowercase_or_apos(self) -> bool;
}
impl IsAsciiLowercaseOrApos for u8 {
    fn is_ascii_lowercase_or_apos(self) -> bool {
        self.is_ascii_lowercase() || self == b'\''
    }
}
