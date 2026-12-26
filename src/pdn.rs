// PDN1 model + pdn.wasm via Wasmtime. Embedded assets, no Node required.
use wasmtime::{Engine, Instance, Memory, Module, Store, TypedFunc};

#[derive(Clone, Debug, serde::Deserialize)]
pub struct TensorDesc {
    pub name: String,
    pub shape: Option<Vec<u64>>,
    pub rows: Option<u64>,
    pub cols: Option<u64>,
    pub off: u64,
    pub dtype: String,
    pub bits: Option<u64>,
    pub group: Option<u64>,
    pub ngroups: Option<u64>,
    pub soff: Option<u64>,
}
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Hdr {
    pub cfg: serde_json::Value,
    pub tensors: Vec<TensorDesc>,
}

const DT: &[(&str, i32)] = &[
    ("f32", 0),
    ("f16", 1),
    ("q8", 2),
    ("q4", 3),
    ("i32", 4),
    ("q6", 5),
];

#[allow(dead_code)]
pub struct Pdn {
    store: Store<()>,
    inst: Instance,
    memory: Memory,
    alloc: TypedFunc<i32, i32>,
    init_opt: TypedFunc<(i32, i32, i32, i32, i32, i32, i32), i32>,
    missing: TypedFunc<(), i32>,
    noise_mode: TypedFunc<(i32, i32), ()>,
    text: TypedFunc<(i32, i32, f32), i32>,
    decode: TypedFunc<(), i32>,
    wave: TypedFunc<(), i32>,
    max_pos: i32,
    ids_ptr: i32,
    seed: i32,
}

impl Pdn {
    pub fn new(pdn_bytes: &[u8], wasm_bytes: &[u8]) -> anyhow::Result<Self> {
        if &pdn_bytes[0..4] != b"PDN1" {
            anyhow::bail!("not a .pdn file");
        }
        let n = u32::from_le_bytes(pdn_bytes[4..8].try_into().unwrap()) as usize;
        let hdr: Hdr = serde_json::from_slice(&pdn_bytes[8..8 + n])?;
        let blob = pdn_bytes[8 + n..].to_vec();
        let cfg = &hdr.cfg;
        let max_pos = cfg["text"]["max_pos"].as_u64().unwrap_or(512) as i32;

        let engine = Engine::default();
        let module = Module::new(&engine, wasm_bytes)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;
        let memory = inst.get_memory(&mut store, "memory").ok_or_else(|| anyhow::anyhow!("no memory export"))?;
        let alloc: TypedFunc<i32, i32> = inst.get_typed_func(&mut store, "pdn_alloc")?;
        let init_opt: TypedFunc<(i32, i32, i32, i32, i32, i32, i32), i32> =
            inst.get_typed_func(&mut store, "pdn_init_opt")?;
        let missing: TypedFunc<(), i32> = inst.get_typed_func(&mut store, "pdn_missing")?;
        let noise_mode: TypedFunc<(i32, i32), ()> = inst.get_typed_func(&mut store, "pdn_noise_mode")?;
        let text: TypedFunc<(i32, i32, f32), i32> = inst.get_typed_func(&mut store, "pdn_text")?;
        let decode: TypedFunc<(), i32> = inst.get_typed_func(&mut store, "pdn_decode")?;
        let wave: TypedFunc<(), i32> = inst.get_typed_func(&mut store, "pdn_wave")?;
        let mut this = Pdn {
            store,
            inst,
            memory,
            alloc,
            init_opt,
            missing,
            noise_mode,
            text,
            decode,
            wave,
            max_pos,
            ids_ptr: 0,
            seed: 2,
        };

        // copy blob
        let blob_ptr = this.alloc.call(&mut this.store, blob.len() as i32)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                blob.as_ptr(),
                this.memory.data_ptr(&mut this.store).add(blob_ptr as usize),
                blob.len(),
            );
        }
        // descriptor table
        let mut desc = vec![0u8; 64 * hdr.tensors.len()];
        for (i, t) in hdr.tensors.iter().enumerate() {
            let o = 64 * i;
            let name = t.name.as_bytes();
            desc[o..o + name.len().min(23)].copy_from_slice(&name[..name.len().min(23)]);
            let numel = if let Some(shape) = &t.shape {
                shape.iter().product::<u64>()
            } else {
                t.rows.unwrap_or(1) * t.cols.unwrap_or(1)
            };
            let (rows, cols) = if t.rows.is_some() {
                (t.rows.unwrap_or(1), t.cols.unwrap_or(1))
            } else {
                (1, numel)
            };
            let dtype = DT.iter().find(|(n, _)| *n == t.dtype).map(|(_, v)| *v).unwrap_or(0);
            let vals: [i32; 9] = [
                dtype,
                rows as i32,
                cols as i32,
                t.off as i32,
                t.bits.unwrap_or(0) as i32,
                t.group.unwrap_or(0) as i32,
                t.ngroups.unwrap_or(0) as i32,
                t.soff.unwrap_or(0) as i32,
                numel as i32,
            ];
            for (k, v) in vals.iter().enumerate() {
                desc[o + 24 + 4 * k..o + 24 + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let desc_ptr = this.alloc.call(&mut this.store, desc.len() as i32)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                desc.as_ptr(),
                this.memory.data_ptr(&mut this.store).add(desc_ptr as usize),
                desc.len(),
            );
        }
        let mut icfg: Vec<i32> = cfg["icfg"].as_array().map(|a| a.iter().filter_map(|v| v.as_i64().map(|x| x as i32)).collect()).unwrap_or_default();
        let icfg_len = icfg.len() + 8;
        icfg.resize(icfg_len, 0);
        let mut icfg_bytes = Vec::new();
        for v in &icfg {
            icfg_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ic_ptr = this.alloc.call(&mut this.store, icfg_bytes.len() as i32)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                icfg_bytes.as_ptr(),
                this.memory.data_ptr(&mut this.store).add(ic_ptr as usize),
                icfg_bytes.len(),
            );
        }
        let fcfg: Vec<f32> = cfg["fcfg"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect()).unwrap_or_default();
        let mut fcfg_bytes = Vec::new();
        for v in &fcfg {
            fcfg_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let fc_ptr = this.alloc.call(&mut this.store, fcfg_bytes.len() as i32)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                fcfg_bytes.as_ptr(),
                this.memory.data_ptr(&mut this.store).add(fc_ptr as usize),
                fcfg_bytes.len(),
            );
        }
        let miss = this.init_opt.call(&mut this.store, (blob_ptr, desc_ptr, hdr.tensors.len() as i32, ic_ptr, fc_ptr, 2, 0x7f))?;
        if miss != 0 {
            let p = this.missing.call(&mut this.store, ())?;
            let mut msg = String::new();
            let mut q = p as usize;
            loop {
                let b = unsafe { *this.memory.data_ptr(&mut this.store).add(q) };
                if b == 0 {
                    break;
                }
                msg.push(b as char);
                q += 1;
            }
            anyhow::bail!("pdn_init: {miss} tensors missing: {msg}");
        }
        this.ids_ptr = this.alloc.call(&mut this.store, 4 * max_pos)?;
        Ok(this)
    }

    pub fn synth(&mut self, ids: &[u32], speed: f32) -> anyhow::Result<Vec<f32>> {
        if ids.len() > self.max_pos as usize {
            anyhow::bail!("at most {} phonemes per call", self.max_pos);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                ids.as_ptr() as *const u8,
                self.memory.data_ptr(&mut self.store).add(self.ids_ptr as usize),
                ids.len() * 4,
            );
        }
        let seed = self.seed;
        self.seed += 1;
        self.noise_mode.call(&mut self.store, (0, seed))?;
        self.text.call(&mut self.store, (self.ids_ptr, ids.len() as i32, speed))?;
        let s = self.decode.call(&mut self.store, ())?;
        let ptr = self.wave.call(&mut self.store, ())?;
        let mut out = vec![0f32; s as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.memory.data_ptr(&mut self.store).add(ptr as usize) as *const f32,
                out.as_mut_ptr(),
                s as usize,
            );
        }
        Ok(out)
    }
}
