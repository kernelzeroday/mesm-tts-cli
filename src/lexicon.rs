// Port of mesm-tts web/v3/frontend/plx2.mjs (CompactG2P + Plx2Lex), pure Rust, no WASM.
use std::cell::RefCell;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum LexValue {
    Str(String),
    Obj(HashMap<String, LexValue>),
}

fn f16_to_f32(h: u16) -> f32 {
    let s = (h & 0x8000) >> 15;
    let e = (h >> 10) & 0x1f;
    let f = h & 0x3ff;
    let sign = if s == 1 { -1.0 } else { 1.0 };
    if e == 0 {
        return sign * (f as f32 / 1024.0) * 6.103515625e-5;
    }
    if e == 31 {
        return if f != 0 { sign * f32::INFINITY } else { sign * f32::INFINITY * 0.0 };
    }
    sign * (1.0 + f as f32 / 1024.0) * 2f32.powi(e as i32 - 15)
}

fn erf(x: f32) -> f32 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp());
    s * y
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * 0.7071067811865475))
}

/// out = w * x + bias, with `w` row-major. Each row is summed in `L` interleaved
/// lanes (bias in lane 0), so results match the reference JS bit for bit while
/// still vectorising. Four rows run at once to keep the FP units busy.
#[inline]
fn matvec<const L: usize>(w: &[f32], x: &[f32], bias: &[f32], out: &mut [f32]) {
    fn finish<const L: usize>(s: &[f32; L]) -> f32 {
        if L == 4 {
            (s[0] + s[1]) + (s[2] + s[3])
        } else {
            s.iter().skip(1).fold(s[0], |a, b| a + b)
        }
    }
    let n = x.len();
    let rows = out.len();
    debug_assert!(n % L == 0 && w.len() >= rows * n && bias.len() >= rows);
    let mut r = 0;
    while r + 4 <= rows {
        let (w0, rest) = w[r * n..(r + 4) * n].split_at(n);
        let (w1, rest) = rest.split_at(n);
        let (w2, w3) = rest.split_at(n);
        let mut s = [[0f32; L]; 4];
        for k in 0..4 {
            s[k][0] = bias[r + k];
        }
        for ((((x, a), b), c), d) in x
            .chunks_exact(L)
            .zip(w0.chunks_exact(L))
            .zip(w1.chunks_exact(L))
            .zip(w2.chunks_exact(L))
            .zip(w3.chunks_exact(L))
        {
            for i in 0..L {
                s[0][i] += x[i] * a[i];
            }
            for i in 0..L {
                s[1][i] += x[i] * b[i];
            }
            for i in 0..L {
                s[2][i] += x[i] * c[i];
            }
            for i in 0..L {
                s[3][i] += x[i] * d[i];
            }
        }
        for k in 0..4 {
            out[r + k] = finish(&s[k]);
        }
        r += 4;
    }
    while r < rows {
        let mut s = [0f32; L];
        s[0] = bias[r];
        for (x, a) in x.chunks_exact(L).zip(w[r * n..(r + 1) * n].chunks_exact(L)) {
            for i in 0..L {
                s[i] += x[i] * a[i];
            }
        }
        out[r] = finish(&s);
        r += 1;
    }
}

/// Transpose the trailing two axes of `[outer][n][k]` into `[outer][k][n]`.
fn swap_inner(w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(w.len());
    for block in w.chunks_exact(n * k) {
        for j in 0..k {
            out.extend((0..n).map(|i| block[i * k + j]));
        }
    }
    out
}

#[derive(Clone)]
struct Block {
    dww: Vec<f32>,
    dwb: Vec<f32>,
    lng: Vec<f32>,
    lnb: Vec<f32>,
    pw1w: Vec<f32>,
    pw1b: Vec<f32>,
    pw2w: Vec<f32>,
    pw2b: Vec<f32>,
}

#[allow(dead_code)]
pub struct CompactG2P {
    d: usize,
    blocks: usize,
    chars: Vec<char>,
    phons: Vec<char>,
    emb: Vec<f32>,
    upw: Vec<f32>,
    upb: Vec<f32>,
    blks: Vec<Block>,
    ng: Vec<f32>,
    nb: Vec<f32>,
    outw: Vec<f32>,
    outb: Vec<f32>,
    dil_mode: bool,
}

fn read_f16(data: &[u8], p: &mut usize, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let h = data[*p] as u16 | ((data[*p + 1] as u16) << 8);
        *p += 2;
        out.push(f16_to_f32(h));
    }
    out
}
fn decode_suf(data: &[u8], kp: usize, ke: usize) -> String {
    if data[kp..ke].iter().all(|&b| b < 128) {
        data[kp..ke].iter().map(|&b| b as char).collect()
    } else {
        String::from_utf8_lossy(&data[kp..ke]).into_owned()
    }
}

impl CompactG2P {
    fn predict(&self, word: &str) -> Option<String> {
        if word.chars().count() < 2 || !word.chars().any(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        let mut ids: Vec<usize> = vec![1];
        for ch in word.chars() {
            let id = self.chars.iter().position(|&c| c == ch)? + 3;
            ids.push(id);
        }
        ids.push(2);
        let l = ids.len();
        let d = self.d;
        let d2 = 2 * d;
        let t = 2 * l;
        let mut e = vec![0f32; l * d];
        for (tidx, &id) in ids.iter().enumerate() {
            e[tidx * d..(tidx + 1) * d].copy_from_slice(&self.emb[id * d..(id + 1) * d]);
        }
        let mut h = vec![0f32; t * d];
        let mut ctx = vec![0f32; 3 * d];
        let mut up = vec![0f32; d2];
        for tidx in 0..l {
            // previous, current and next character embeddings (zero past the ends)
            for (k, c) in ctx.chunks_exact_mut(d).enumerate() {
                match (tidx + k).checked_sub(1).filter(|&i| i < l) {
                    Some(i) => c.copy_from_slice(&e[i * d..(i + 1) * d]),
                    None => c.fill(0.0),
                }
            }
            matvec::<2>(&self.upw, &ctx, &self.upb, &mut up);
            for (oc, &v) in up.iter().enumerate() {
                h[(2 * tidx + (oc & 1)) * d + (oc >> 1)] = gelu(v);
            }
        }
        let mut dw_out = vec![0f32; t * d];
        let mut mid = vec![0f32; d2];
        let mut proj = vec![0f32; d];
        for (bi, b) in self.blks.iter().enumerate() {
            let dil = if self.dil_mode {
                1usize << (bi % 3)
            } else if bi & 1 == 1 {
                2
            } else {
                1
            };
            for tidx in 0..t {
                let row = &mut dw_out[tidx * d..(tidx + 1) * d];
                row.copy_from_slice(&b.dwb[..d]);
                for k in 0..5 {
                    let Some(ti) = (tidx + k * dil).checked_sub(2 * dil).filter(|&i| i < t) else {
                        continue;
                    };
                    let src = &h[ti * d..(ti + 1) * d];
                    let w = &b.dww[k * d..(k + 1) * d];
                    for ((s, x), w) in row.iter_mut().zip(src).zip(w) {
                        *s += x * w;
                    }
                }
            }
            for tidx in 0..t {
                let off = tidx * d;
                let mu = dw_out[off..off + d].iter().sum::<f32>() / d as f32;
                let va = dw_out[off..off + d].iter().map(|v| (v - mu).powi(2)).sum::<f32>() / d as f32;
                let rs = 1.0 / (va + 1e-5).sqrt();
                for c in 0..d {
                    dw_out[off + c] = (dw_out[off + c] - mu) * rs * b.lng[c] + b.lnb[c];
                }
                matvec::<4>(&b.pw1w, &dw_out[off..off + d], &b.pw1b, &mut mid);
                for m in &mut mid {
                    *m = gelu(*m);
                }
                matvec::<4>(&b.pw2w, &mid, &b.pw2b, &mut proj);
                for (h, p) in h[off..off + d].iter_mut().zip(&proj) {
                    *h += p;
                }
            }
        }
        let v = self.phons.len() + 1;
        let mut tmp = vec![0f32; d];
        let mut logits = vec![0f32; v];
        let mut prev = 0usize;
        let mut out = String::new();
        for tidx in 0..t {
            let off = tidx * d;
            let mu = h[off..off + d].iter().sum::<f32>() / d as f32;
            let va = h[off..off + d].iter().map(|x| (x - mu).powi(2)).sum::<f32>() / d as f32;
            let rs = 1.0 / (va + 1e-5).sqrt();
            for c in 0..d {
                tmp[c] = (h[off + c] - mu) * rs * self.ng[c] + self.nb[c];
            }
            let mut best_i = 0usize;
            let mut best_v = -1e30f32;
            matvec::<4>(&self.outw, &tmp, &self.outb, &mut logits);
            for (vdx, &s) in logits.iter().enumerate() {
                if s > best_v {
                    best_v = s;
                    best_i = vdx;
                }
            }
            if best_i != 0 && best_i != prev {
                out.push(self.phons[best_i - 1]);
            }
            prev = best_i;
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }
}

pub struct Plx2Lex {
    n: usize,
    alpha: Vec<char>,
    plens: Vec<u8>,
    ksufs: Vec<u8>,
    modes: Vec<u8>,
    pres: Vec<u8>,
    sufs: Vec<u8>,
    mids: Vec<u8>,
    bkoff: Vec<u32>,
    bmoff: Vec<u32>,
    bpoff: Vec<u32>,
    head_k: Vec<String>,
    head_lo: Vec<String>,
    jsons: Vec<String>,
    nn: CompactG2P,
    lo_cap: bool,
    // Lookups and predictions are pure, and prose repeats words constantly.
    exact_cache: RefCell<HashMap<String, Option<LexValue>>>,
    nn_cache: RefCell<HashMap<String, Option<String>>>,
}

impl Plx2Lex {
    pub fn parse(bytes: &[u8]) -> anyhow::Result<Self> {
        let rd32 = |off: usize| -> anyhow::Result<u32> {
            bytes
                .get(off..off + 4)
                .ok_or_else(|| anyhow::anyhow!("truncated PLX2"))
                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        if &bytes[0..4] != b"PLX2" {
            anyhow::bail!("not a PLX2 lexicon");
        }
        let flags = rd32(4)?;
        let ver = (flags >> 8) & 0xff;
        if ver != 2 {
            anyhow::bail!("unsupported PLX2 version {ver}");
        }
        let q_emb = flags & 1 != 0;
        let lo_cap = flags & 2 != 0;
        let dil_mode = (flags >> 2) & 1 != 0;
        let dim = rd32(8)? as usize;
        let blocks = rd32(12)? as usize;
        let n_chars = rd32(16)? as usize;
        let n_phons = rd32(20)? as usize;
        let n = rd32(24)? as usize;
        let c_len = rd32(28)? as usize;
        let p_len = rd32(32)? as usize;
        let a_len = rd32(36)? as usize;
        let nn_len = rd32(40)? as usize;
        let k_len = rd32(44)? as usize;
        let n_patch = rd32(48)? as usize;
        let mid_len = rd32(52)? as usize;
        let j_len = rd32(56)? as usize;
        let mut off = 60usize;
        let chars: Vec<char> = String::from_utf8_lossy(&bytes[off..off + c_len]).chars().collect();
        off += c_len;
        let phons: Vec<char> = String::from_utf8_lossy(&bytes[off..off + p_len]).chars().collect();
        off += p_len;
        let alpha: Vec<char> = String::from_utf8_lossy(&bytes[off..off + a_len]).chars().collect();
        off += a_len;

        let mut p = off;
        let mut dummy = |_: usize| 0f32;
        let read_qi8 = |rows: usize, cols: usize, p: &mut usize| -> Vec<f32> {
            let mut sc = Vec::with_capacity(rows);
            for _ in 0..rows {
                let h = bytes[*p] as u16 | ((bytes[*p + 1] as u16) << 8);
                *p += 2;
                sc.push(f16_to_f32(h));
            }
            let mut out = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                for _ in 0..cols {
                    out.push((bytes[*p] as i8) as f32 * sc[r]);
                    *p += 1;
                }
            }
            out
        };
        let _ = &mut dummy;
        let d = dim;
        let emb = if q_emb {
            read_qi8(n_chars + 3, d, &mut p)
        } else {
            read_f16(bytes, &mut p, (n_chars + 3) * d)
        };
        let upw = read_qi8(2 * d, 3 * d, &mut p);
        let upb = read_f16(bytes, &mut p, 2 * d);
        let mut blks = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            blks.push(Block {
                dww: read_f16(bytes, &mut p, d * 5),
                dwb: read_f16(bytes, &mut p, d),
                lng: read_f16(bytes, &mut p, d),
                lnb: read_f16(bytes, &mut p, d),
                pw1w: read_qi8(2 * d, d, &mut p),
                pw1b: read_f16(bytes, &mut p, 2 * d),
                pw2w: read_qi8(d, 2 * d, &mut p),
                pw2b: read_f16(bytes, &mut p, d),
            });
        }
        let ng = read_f16(bytes, &mut p, d);
        let nb = read_f16(bytes, &mut p, d);
        let outw = read_qi8(n_phons + 1, d, &mut p);
        let outb = read_f16(bytes, &mut p, n_phons + 1);
        off += nn_len;

        let plens = bytes[off..off + n].to_vec();
        off += n;
        let ksufs = bytes[off..off + k_len].to_vec();
        off += k_len;
        let modes = bytes[off..off + n].to_vec();
        off += n;
        let pres = bytes[off..off + n_patch].to_vec();
        off += n_patch;
        let sufs = bytes[off..off + n_patch].to_vec();
        off += n_patch;
        let mids = bytes[off..off + mid_len].to_vec();
        off += mid_len;
        let jsons: Vec<String> = if j_len > 0 {
            String::from_utf8_lossy(&bytes[off..off + j_len]).split('\n').map(|s| s.to_string()).collect()
        } else {
            Vec::new()
        };

        let n_blk = (n + 31) >> 5;
        let mut bkoff = vec![0u32; n_blk];
        let mut bmoff = vec![0u32; n_blk];
        let mut bpoff = vec![0u32; n_blk];
        let mut head_k = Vec::with_capacity(n_blk);
        let mut head_lo = Vec::with_capacity(n_blk);
        let mut kp = 0usize;
        let mut mp = 0usize;
        let mut pi = 0usize;
        for i in 0..n {
            if i & 31 == 0 {
                let bi = i >> 5;
                bkoff[bi] = kp as u32;
                bmoff[bi] = mp as u32;
                bpoff[bi] = pi as u32;
                let mut ke = kp;
                while ksufs[ke] != 0 {
                    ke += 1;
                }
                let k = decode_suf(&ksufs, kp, ke);
                head_lo.push(k.to_lowercase());
                head_k.push(k);
                kp = ke + 1;
            } else {
                while ksufs[kp] != 0 {
                    kp += 1;
                }
                kp += 1;
            }
            match modes[i] {
                255 => mp += 2,
                254 => {
                    while mids[mp] != 0 {
                        mp += 1;
                    }
                    mp += 1;
                }
                _ => {
                    pi += 1;
                    mp += modes[i] as usize;
                }
            }
        }
        // Put each kernel tap's weights side by side so the inner loops are contiguous.
        let upw = swap_inner(&upw, d, 3);
        for b in &mut blks {
            b.dww = swap_inner(&b.dww, d, 5);
        }
        Ok(Plx2Lex {
            n,
            alpha,
            plens,
            ksufs,
            modes,
            pres,
            sufs,
            mids,
            bkoff,
            bmoff,
            bpoff,
            head_k,
            head_lo,
            jsons,
            nn: CompactG2P {
                d,
                blocks,
                chars,
                phons,
                emb,
                upw,
                upb,
                blks,
                ng,
                nb,
                outw,
                outb,
                dil_mode,
            },
            lo_cap,
            exact_cache: RefCell::default(),
            nn_cache: RefCell::default(),
        })
    }

    fn decode_block(&self, bi: usize) -> (Vec<String>, Vec<usize>, Vec<i32>, usize) {
        let i0 = bi << 5;
        let i1 = (i0 + 32).min(self.n);
        let mut ks = Vec::with_capacity(i1 - i0);
        let mut moffs = Vec::with_capacity(i1 - i0);
        let mut pidxs = Vec::with_capacity(i1 - i0);
        let mut kp = self.bkoff[bi] as usize;
        let mut mp = self.bmoff[bi] as usize;
        let mut pi = self.bpoff[bi] as usize;
        let mut prev_k = String::new();
        for j in i0..i1 {
            let mut ke = kp;
            while self.ksufs[ke] != 0 {
                ke += 1;
            }
            let suf = decode_suf(&self.ksufs, kp, ke);
            kp = ke + 1;
            let pl = self.plens[j] as usize;
            let k = if pl != 0 {
                let mut s = String::from(&prev_k[..prev_k.len().min(pl)]);
                s.push_str(&suf);
                s
            } else {
                suf
            };
            prev_k = k.clone();
            ks.push(k);
            let md = self.modes[j];
            moffs.push(mp);
            if md == 255 {
                pidxs.push(-1);
                mp += 2;
            } else if md == 254 {
                pidxs.push(-1);
                while self.mids[mp] != 0 {
                    mp += 1;
                }
                mp += 1;
            } else {
                pidxs.push(pi as i32);
                pi += 1;
                mp += md as usize;
            }
        }
        (ks, moffs, pidxs, i0)
    }

    pub fn raw_exact(&self, w: &str) -> Option<LexValue> {
        if let Some(hit) = self.exact_cache.borrow().get(w) {
            return hit.clone();
        }
        let v = self.raw_exact_uncached(w);
        self.exact_cache.borrow_mut().insert(w.to_string(), v.clone());
        v
    }

    fn raw_exact_uncached(&self, w: &str) -> Option<LexValue> {
        let wl = w.to_lowercase();
        let mut lo = 0isize;
        let mut hi = self.head_lo.len() as isize - 1;
        let mut bi: isize = -1;
        while lo <= hi {
            let m = (lo + hi) >> 1;
            let xl = &self.head_lo[m as usize];
            if xl < &wl || (xl == &wl && self.head_k[m as usize].as_str() <= w) {
                bi = m;
                lo = m + 1;
            } else {
                hi = m - 1;
            }
        }
        if bi < 0 {
            return None;
        }
        let (ks, moffs, pidxs, i0) = self.decode_block(bi as usize);
        for (j, k) in ks.iter().enumerate() {
            if k != w {
                continue;
            }
            let i = i0 + j;
            let md = self.modes[i];
            let mp = moffs[j];
            if md == 255 {
                let jidx = (self.mids[mp] as usize) | ((self.mids[mp + 1] as usize) << 8);
                let s = self.jsons.get(jidx)?;
                let v: serde_json::Value = serde_json::from_str(s).ok()?;
                return Some(json_to_value(v));
            }
            if md == 254 {
                let mut s = String::new();
                let mut q = mp;
                loop {
                    let b = self.mids[q];
                    q += 1;
                    if b == 0 {
                        break;
                    }
                    s.push(self.alpha[(b - 1) as usize]);
                }
                return Some(LexValue::Str(s));
            }
            let pi = pidxs[j] as usize;
            let pre = self.pres[pi] as usize;
            let suf = self.sufs[pi] as usize;
            let mut mid = String::new();
            for q in 0..md as usize {
                mid.push(self.alpha[self.mids[mp + q] as usize - 1]);
            }
            let pr = self.nn_predict_key(w)?;
            let mut out: String = pr.chars().take(pre).collect();
            out.push_str(&mid);
            if suf > 0 {
                let chars: Vec<char> = pr.chars().collect();
                if suf <= chars.len() {
                    out.push_str(&chars[chars.len() - suf..].iter().collect::<String>());
                }
            }
            return Some(LexValue::Str(out));
        }
        None
    }

    fn nn_predict_key(&self, w: &str) -> Option<String> {
        let key = if self.lo_cap && w.chars().count() >= 2 {
            let lo = w.to_lowercase();
            let mut cap = String::new();
            let mut it = w.chars();
            if let Some(first) = it.next() {
                cap.extend(first.to_uppercase());
                cap.push_str(&it.collect::<String>().to_lowercase());
            }
            if w == cap && w != lo {
                lo
            } else {
                w.to_string()
            }
        } else {
            w.to_string()
        };
        if let Some(hit) = self.nn_cache.borrow().get(&key) {
            return hit.clone();
        }
        let v = self.nn.predict(&key);
        self.nn_cache.borrow_mut().insert(key, v.clone());
        v
    }

    pub fn get(&self, w: &str) -> Option<LexValue> {
        if let Some(v) = self.raw_exact(w) {
            return Some(v);
        }
        let mut twin: Option<String> = None;
        if w.chars().count() >= 2 {
            let lo = w.to_lowercase();
            let mut cap = String::new();
            let mut it = w.chars();
            if let Some(first) = it.next() {
                cap.extend(first.to_uppercase());
                cap.push_str(&it.collect::<String>().to_lowercase());
            }
            if w == cap && w != lo {
                twin = Some(lo);
            } else if w == lo && w != cap {
                twin = Some(cap);
            }
        }
        if let Some(t) = &twin {
            if let Some(v) = self.raw_exact(t) {
                return Some(v);
            }
        }
        if let Some(t) = &twin {
            if t.chars().next().map(|c| c != c.to_lowercase().next().unwrap_or(c)).unwrap_or(false) {
                if let Some(m) = self.morph(t) {
                    return Some(LexValue::Str(m));
                }
                if let Some(m) = self.morph(w) {
                    return Some(LexValue::Str(m));
                }
            } else {
                if let Some(m) = self.morph(w) {
                    return Some(LexValue::Str(m));
                }
                if let Some(m) = self.morph(t) {
                    return Some(LexValue::Str(m));
                }
            }
        } else if let Some(m) = self.morph(w) {
            return Some(LexValue::Str(m));
        }
        self.nn_predict_key(w).map(LexValue::Str)
    }

    pub fn has(&self, w: &str) -> bool {
        if self.raw_exact(w).is_some() {
            return true;
        }
        if w.chars().count() > 1 && w == w.to_uppercase() && w != w.to_lowercase() {
            return false;
        }
        if !w.chars().any(|c| "aeiouyAEIOUY".contains(c)) {
            return false;
        }
        w.chars().count() >= 2
            && w.chars().all(|c| c.is_ascii_alphabetic() || c == '\'')
    }

    pub fn plain(&self, w: &str) -> Option<String> {
        match self.raw_exact(w)? {
            LexValue::Str(s) => Some(s),
            LexValue::Obj(_) => None,
        }
    }

    fn morph(&self, w: &str) -> Option<String> {
        let n = w.chars().count();
        let chars: Vec<char> = w.chars().collect();
        let ends_with = |s: &str| w.ends_with(s);
        if n >= 3 && ends_with("s") {
            if !ends_with("ss") {
                if let Some(b) = self.plain(&w[..w.len() - 1]) {
                    return Some(suffix_s(&b));
                }
            }
            if ends_with("'s") || (n > 4 && ends_with("es") && !ends_with("ies")) {
                if let Some(b) = self.plain(&w[..w.len() - 2]) {
                    return Some(suffix_s(&b));
                }
            }
            if n > 4 && ends_with("ies") {
                let base: String = chars[..n - 3].iter().collect::<String>() + "y";
                if let Some(b) = self.plain(&base) {
                    return Some(suffix_s(&b));
                }
            }
        }
        if n >= 4 && ends_with("d") {
            if !ends_with("dd") {
                if let Some(b) = self.plain(&w[..w.len() - 1]) {
                    return Some(suffix_ed(&b));
                }
            }
            if n > 4 && ends_with("ed") && !ends_with("eed") {
                if let Some(b) = self.plain(&w[..w.len() - 2]) {
                    return Some(suffix_ed(&b));
                }
            }
            if n > 5 && ends_with("ied") {
                let base: String = chars[..n - 3].iter().collect::<String>() + "y";
                if let Some(b) = self.plain(&base) {
                    return Some(suffix_ed(&b));
                }
            }
        }
        if n >= 5 && ends_with("ing") {
            if n > 5 {
                if let Some(b) = self.plain(&w[..w.len() - 3]) {
                    return Some(suffix_ing(&b));
                }
            }
            let base: String = chars[..n - 3].iter().collect::<String>() + "e";
            if let Some(b) = self.plain(&base) {
                return Some(suffix_ing(&b));
            }
            if n > 6 && chars[n - 4] == chars[n - 5] {
                if let Some(b) = self.plain(&w[..w.len() - 4]) {
                    return Some(suffix_ing(&b));
                }
            }
        }
        const SUFFIX_RULES: &[(&str, &str)] = &[
            ("ness", "nəs"), ("less", "ləs"), ("ment", "mənt"), ("ly", "li"), ("ful", "fəl"),
            ("ship", "ʃɪp"), ("like", "lIk"), ("hood", "hʊd"), ("ward", "wəɹd"), ("wards", "wəɹdz"),
            ("wise", "wIz"), ("able", "əbəl"), ("ist", "ɪst"), ("ism", "ɪzəm"), ("est", "əst"),
            ("er", "əɹ"), ("ers", "əɹz"), ("ing", "ɪŋ"), ("ings", "ɪŋz"), ("ed", "d"),
        ];
        for (suf, psuf) in SUFFIX_RULES {
            if n > suf.chars().count() + 2 && ends_with(suf) {
                let bk: String = chars[..n - suf.chars().count()].iter().collect();
                if let Some(b) = self.plain(&bk) {
                    return Some(format!("{b}{psuf}"));
                }
                if bk.ends_with('i')
                    && ["ness", "ly", "less", "ful", "ment", "est", "er"].contains(suf)
                {
                    let base: String = bk[..bk.len() - 1].to_string() + "y";
                    if let Some(b) = self.plain(&base) {
                        return Some(format!("{b}{psuf}"));
                    }
                }
            }
        }
        const PREFIX_RULES: &[(&str, &str)] = &[
            ("un", "ʌn"), ("non", "nɑn"), ("re", "ɹi"), ("pre", "pɹi"), ("dis", "dɪs"),
            ("mis", "mɪs"), ("over", "ˌOvəɹ"), ("under", "ˌʌndəɹ"), ("out", "ˌWt"),
            ("sub", "sʌb"), ("anti", "ˌænti"), ("semi", "sˌɛmi"), ("super", "sˌupəɹ"),
            ("inter", "ˌɪntəɹ"), ("multi", "mˌʌlti"), ("post", "pˌOst"), ("auto", "ˌɔtO"),
        ];
        for (pre, ppre) in PREFIX_RULES {
            if n > pre.chars().count() + 2 && w.starts_with(pre) {
                if let Some(b) = self.plain(&w[pre.len()..]) {
                    return Some(format!("{ppre}{b}"));
                }
            }
        }
        None
    }
}

fn suffix_s(st: &str) -> String {
    match st.chars().last() {
        Some(c) if "ptkfθ".contains(c) => format!("{st}s"),
        Some(c) if "szʃʒʧʤ".contains(c) => format!("{st}ᵻz"),
        _ => format!("{st}z"),
    }
}
fn suffix_ed(st: &str) -> String {
    let l = st.chars().last().unwrap_or(' ');
    if "pkfθʃsʧ".contains(l) {
        format!("{st}t")
    } else if l == 'd' {
        format!("{st}ᵻd")
    } else if l != 't' {
        format!("{st}d")
    } else if st.chars().count() < 2 {
        format!("{st}ɪd")
    } else if "AIOWYiuæɑəɛɪɹʊʌ".contains(st.chars().nth_back(1).unwrap_or(' ')) {
        let mut s: String = st.chars().take(st.chars().count() - 1).collect();
        s.push_str("ɾᵻd");
        s
    } else {
        format!("{st}ɪd")
    }
}
fn suffix_ing(st: &str) -> String {
    if st.chars().count() > 1
        && st.ends_with('t')
        && "AIOWYiuæɑəɛɪɹʊʌ".contains(st.chars().nth_back(1).unwrap_or(' '))
    {
        let mut s: String = st.chars().take(st.chars().count() - 1).collect();
        s.push_str("ɾɪŋ");
        s
    } else {
        format!("{st}ɪŋ")
    }
}

fn json_to_value(v: serde_json::Value) -> LexValue {
    match v {
        serde_json::Value::String(s) => LexValue::Str(s),
        serde_json::Value::Object(map) => LexValue::Obj(
            map.into_iter()
                .map(|(k, val)| (k, json_to_value(val)))
                .collect(),
        ),
        _ => LexValue::Str(v.to_string()),
    }
}
