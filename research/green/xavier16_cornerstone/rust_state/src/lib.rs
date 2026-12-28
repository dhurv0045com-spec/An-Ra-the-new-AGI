//! Bounded float64 Delta-KV Tombstone Bank, Episodic Ring Buffer & SplitMix64 Replay Sampler.
//! Compiled as a pure Rust `cdylib` (`x16_state.dll` / `libx16_state.so`) for Xavier 16 Cornerstone.

use std::slice;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

pub struct X16BoundedState {
    d_kv: usize,
    s_mat: Vec<f64>,
    cap_entries: usize,
    ep_keys: Vec<u64>,
    ep_pri: Vec<f64>,
    ep_rare: Vec<u8>,
    ep_head: usize,
    ep_len: usize,
    rng: SplitMix64,
}

impl X16BoundedState {
    fn new(d_kv: usize, cap_entries: usize, seed: u64) -> Self {
        let d = d_kv.max(1);
        let cap = cap_entries.max(1);
        Self {
            d_kv: d,
            s_mat: vec![0.0; d * d],
            cap_entries: cap,
            ep_keys: vec![0; cap],
            ep_pri: vec![0.0; cap],
            ep_rare: vec![0; cap],
            ep_head: 0,
            ep_len: 0,
            rng: SplitMix64 { state: seed },
        }
    }

    fn kv_write(&mut self, k: &[f64], v: &[f64], beta: f64) -> i32 {
        let d = self.d_kv;
        if k.len() != d || v.len() != d {
            return -1;
        }
        let k2: f64 = k.iter().map(|x| x * x).sum();
        if k2 <= 1e-18 {
            return 0;
        }
        let mut pred = vec![0.0; d];
        for i in 0..d {
            let row = &self.s_mat[i * d..(i + 1) * d];
            let mut acc = 0.0;
            for j in 0..d {
                acc += row[j] * k[j];
            }
            pred[i] = acc;
        }
        let scale = beta / k2;
        for i in 0..d {
            let err = (v[i] - pred[i]) * scale;
            let row = &mut self.s_mat[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] += err * k[j];
            }
        }
        0
    }

    fn kv_query(&self, k: &[f64], out: &mut [f64]) -> i32 {
        let d = self.d_kv;
        if k.len() != d || out.len() != d {
            return -1;
        }
        for i in 0..d {
            let row = &self.s_mat[i * d..(i + 1) * d];
            let mut acc = 0.0;
            for j in 0..d {
                acc += row[j] * k[j];
            }
            out[i] = acc;
        }
        0
    }

    fn kv_erase(&mut self, k: &[f64]) -> f64 {
        let d = self.d_kv;
        if k.len() != d {
            return -1.0;
        }
        let k2: f64 = k.iter().map(|x| x * x).sum();
        if k2 <= 1e-18 {
            return 0.0;
        }
        let mut sk = vec![0.0; d];
        for i in 0..d {
            let row = &self.s_mat[i * d..(i + 1) * d];
            let mut acc = 0.0;
            for j in 0..d {
                acc += row[j] * k[j];
            }
            sk[i] = acc;
        }
        let inv = 1.0 / k2;
        for i in 0..d {
            let si = sk[i] * inv;
            let row = &mut self.s_mat[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] -= si * k[j];
            }
        }
        let mut res2 = 0.0;
        for i in 0..d {
            let row = &self.s_mat[i * d..(i + 1) * d];
            let mut acc = 0.0;
            for j in 0..d {
                acc += row[j] * k[j];
            }
            res2 += acc * acc;
        }
        res2.sqrt()
    }

    fn ring_push(&mut self, key_hash: u64, priority: f64, is_rare: u8) -> u64 {
        // Protect rare-skill entries when ring buffer is full (DIA-11 guard!)
        let mut idx = self.ep_head;
        if self.ep_len == self.cap_entries {
            let mut tries = 0;
            while self.ep_rare[idx] != 0 && tries < self.cap_entries {
                idx = (idx + 1) % self.cap_entries;
                tries += 1;
            }
        }
        self.ep_keys[idx] = key_hash;
        self.ep_pri[idx] = priority;
        self.ep_rare[idx] = is_rare;
        self.ep_head = (idx + 1) % self.cap_entries;
        if self.ep_len < self.cap_entries {
            self.ep_len += 1;
        }
        self.ep_len as u64
    }

    fn sample_replay(&mut self, out: &mut [u64]) -> usize {
        if self.ep_len == 0 {
            return 0;
        }
        for slot in out.iter_mut() {
            let r = (self.rng.next_u64() as usize) % self.ep_len;
            *slot = self.ep_keys[r];
        }
        out.len()
    }

    fn state_bytes(&self) -> usize {
        self.s_mat.len() * 8 + self.ep_keys.len() * 8 + self.ep_pri.len() * 8 + self.ep_rare.len()
    }
}

#[no_mangle]
pub extern "C" fn x16s_create(d_kv: usize, cap_entries: usize, seed: u64) -> *mut X16BoundedState {
    Box::into_raw(Box::new(X16BoundedState::new(d_kv, cap_entries, seed)))
}

#[no_mangle]
pub unsafe extern "C" fn x16s_free(ptr: *mut X16BoundedState) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn x16s_kv_write(ptr: *mut X16BoundedState, k: *const f64, v: *const f64, d: usize, beta: f64) -> i32 {
    if ptr.is_null() || k.is_null() || v.is_null() {
        return -1;
    }
    (*ptr).kv_write(slice::from_raw_parts(k, d), slice::from_raw_parts(v, d), beta)
}

#[no_mangle]
pub unsafe extern "C" fn x16s_kv_query(ptr: *const X16BoundedState, k: *const f64, out: *mut f64, d: usize) -> i32 {
    if ptr.is_null() || k.is_null() || out.is_null() {
        return -1;
    }
    (*ptr).kv_query(slice::from_raw_parts(k, d), slice::from_raw_parts_mut(out, d))
}

#[no_mangle]
pub unsafe extern "C" fn x16s_kv_erase(ptr: *mut X16BoundedState, k: *const f64, d: usize) -> f64 {
    if ptr.is_null() || k.is_null() {
        return -1.0;
    }
    (*ptr).kv_erase(slice::from_raw_parts(k, d))
}

#[no_mangle]
pub unsafe extern "C" fn x16s_ring_push(ptr: *mut X16BoundedState, key_hash: u64, priority: f64, is_rare: u8) -> u64 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).ring_push(key_hash, priority, is_rare)
}

#[no_mangle]
pub unsafe extern "C" fn x16s_sample_replay(ptr: *mut X16BoundedState, out: *mut u64, n: usize) -> usize {
    if ptr.is_null() || out.is_null() {
        return 0;
    }
    (*ptr).sample_replay(slice::from_raw_parts_mut(out, n))
}

#[no_mangle]
pub unsafe extern "C" fn x16s_state_bytes(ptr: *const X16BoundedState) -> usize {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).state_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn x16s_copy_s_mat(ptr: *const X16BoundedState, out: *mut f64, n: usize) -> i32 {
    if ptr.is_null() || out.is_null() {
        return -1;
    }
    let st = &*ptr;
    if n != st.s_mat.len() {
        return -2;
    }
    slice::from_raw_parts_mut(out, n).copy_from_slice(&st.s_mat);
    0
}
