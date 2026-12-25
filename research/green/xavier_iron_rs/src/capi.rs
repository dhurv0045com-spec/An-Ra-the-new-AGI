//! C-ABI exports for `xavier_iron.dll` / `libxavier_iron.so` consumed by Python `ctypes`.

use std::ffi::{c_char, CStr};
use std::ptr;

use crate::core::{fit_clean_net, ConceptSkillNet};
use crate::seq_model::{SeqConfig, XavierIronSeq};
use crate::tensor::{simd_name, MatF};

static SIMD_AVX2_FMA: &[u8] = b"AVX2+FMA\0";
static SIMD_AVX2: &[u8] = b"AVX2\0";
static SIMD_SCALAR: &[u8] = b"Scalar\0";

#[no_mangle]
pub extern "C" fn iron_simd_name() -> *const c_char {
    match simd_name() {
        "AVX2+FMA" => SIMD_AVX2_FMA.as_ptr() as *const c_char,
        "AVX2" => SIMD_AVX2.as_ptr() as *const c_char,
        _ => SIMD_SCALAR.as_ptr() as *const c_char,
    }
}

// ---------------------------------------------------------------------------
// Sensor Continual Skill MLP C-ABI
// ---------------------------------------------------------------------------
#[no_mangle]
pub extern "C" fn iron_net_create(
    in_dim: i32,
    h1: i32,
    h2: i32,
    out_dim: i32,
    use_skip: i32,
    seed: u64,
) -> *mut ConceptSkillNet {
    let net = ConceptSkillNet::new(
        in_dim as usize,
        h1 as usize,
        h2 as usize,
        out_dim as usize,
        use_skip != 0,
        seed,
    );
    Box::into_raw(Box::new(net))
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_destroy(handle: *mut ConceptSkillNet) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_param_count(handle: *const ConceptSkillNet) -> i32 {
    (*handle).param_count() as i32
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_forward(
    handle: *const ConceptSkillNet,
    x_ptr: *const f32,
    n: i32,
    out_ptr: *mut f32,
) {
    let net = &*handle;
    let rows = n as usize;
    let x_slice = std::slice::from_raw_parts(x_ptr, rows * net.in_dim);
    let x = MatF {
        rows,
        cols: net.in_dim,
        data: x_slice.to_vec(),
    };
    let y = net.forward_infer(&x);
    ptr::copy_nonoverlapping(y.data.as_ptr(), out_ptr, y.data.len());
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_train_cls(
    handle: *mut ConceptSkillNet,
    x_ptr: *const f32,
    y_ptr: *const i64,
    n: i32,
    steps: i32,
    lr: f32,
    wd: f32,
    label_smoothing: f32,
    seed: u64,
) {
    let net = &mut *handle;
    let rows = n as usize;
    let x = MatF {
        rows,
        cols: net.in_dim,
        data: std::slice::from_raw_parts(x_ptr, rows * net.in_dim).to_vec(),
    };
    let y = std::slice::from_raw_parts(y_ptr, rows);
    fit_clean_net(
        net,
        &x,
        Some(y),
        None,
        false,
        steps as usize,
        lr,
        wd,
        label_smoothing,
        seed,
    );
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_import_weights(
    handle: *mut ConceptSkillNet,
    fc1_w: *const f32,
    fc1_b: *const f32,
    fc2_w: *const f32,
    fc2_b: *const f32,
    fc3_w: *const f32,
    fc3_b: *const f32,
    sk_w: *const f32,
    sk_b: *const f32,
) {
    let net = &mut *handle;
    ptr::copy_nonoverlapping(fc1_w, net.fc1.w.data.as_mut_ptr(), net.fc1.w.data.len());
    ptr::copy_nonoverlapping(fc1_b, net.fc1.b.as_mut_ptr(), net.fc1.b.len());
    ptr::copy_nonoverlapping(fc2_w, net.fc2.w.data.as_mut_ptr(), net.fc2.w.data.len());
    ptr::copy_nonoverlapping(fc2_b, net.fc2.b.as_mut_ptr(), net.fc2.b.len());
    ptr::copy_nonoverlapping(fc3_w, net.fc3.w.data.as_mut_ptr(), net.fc3.w.data.len());
    ptr::copy_nonoverlapping(fc3_b, net.fc3.b.as_mut_ptr(), net.fc3.b.len());
    if net.use_skip && !sk_w.is_null() && !sk_b.is_null() {
        ptr::copy_nonoverlapping(sk_w, net.skip.w.data.as_mut_ptr(), net.skip.w.data.len());
        ptr::copy_nonoverlapping(sk_b, net.skip.b.as_mut_ptr(), net.skip.b.len());
    }
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_export_weights(
    handle: *const ConceptSkillNet,
    fc1_w: *mut f32,
    fc1_b: *mut f32,
    fc2_w: *mut f32,
    fc2_b: *mut f32,
    fc3_w: *mut f32,
    fc3_b: *mut f32,
    sk_w: *mut f32,
    sk_b: *mut f32,
) {
    let net = &*handle;
    ptr::copy_nonoverlapping(net.fc1.w.data.as_ptr(), fc1_w, net.fc1.w.data.len());
    ptr::copy_nonoverlapping(net.fc1.b.as_ptr(), fc1_b, net.fc1.b.len());
    ptr::copy_nonoverlapping(net.fc2.w.data.as_ptr(), fc2_w, net.fc2.w.data.len());
    ptr::copy_nonoverlapping(net.fc2.b.as_ptr(), fc2_b, net.fc2.b.len());
    ptr::copy_nonoverlapping(net.fc3.w.data.as_ptr(), fc3_w, net.fc3.w.data.len());
    ptr::copy_nonoverlapping(net.fc3.b.as_ptr(), fc3_b, net.fc3.b.len());
    if net.use_skip && !sk_w.is_null() && !sk_b.is_null() {
        ptr::copy_nonoverlapping(net.skip.w.data.as_ptr(), sk_w, net.skip.w.data.len());
        ptr::copy_nonoverlapping(net.skip.b.as_ptr(), sk_b, net.skip.b.len());
    }
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_save(handle: *const ConceptSkillNet, path: *const c_char) -> i32 {
    if handle.is_null() || path.is_null() {
        return 1;
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return 2;
    };
    let Ok(mut f) = std::fs::File::create(p) else {
        return 3;
    };
    if (*handle).serialize(&mut f).is_ok() {
        0
    } else {
        4
    }
}

#[no_mangle]
pub unsafe extern "C" fn iron_net_load(path: *const c_char) -> *mut ConceptSkillNet {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return ptr::null_mut();
    };
    let Ok(mut f) = std::fs::File::open(p) else {
        return ptr::null_mut();
    };
    match ConceptSkillNet::deserialize(&mut f) {
        Ok(net) => Box::into_raw(Box::new(net)),
        Err(_) => ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------
// XavierIronSeq C-ABI (byte-level sequence reasoning transformer)
// ---------------------------------------------------------------------------
#[no_mangle]
pub extern "C" fn iron_seq_create(
    d_model: i32,
    d_ff: i32,
    max_k: i32,
    max_seq: i32,
    seed: u64,
) -> *mut XavierIronSeq {
    let cfg = SeqConfig {
        vocab_size: 260,
        d_model: d_model as usize,
        n_heads: 4,
        d_kv: 16,
        d_ff: d_ff as usize,
        max_thought_steps: max_k as usize,
        max_seq: max_seq as usize,
        eps: 1e-5,
    };
    Box::into_raw(Box::new(XavierIronSeq::new(cfg, seed)))
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_load(path: *const c_char) -> *mut XavierIronSeq {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return ptr::null_mut();
    };
    match XavierIronSeq::load_bin(p) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_save(handle: *const XavierIronSeq, path: *const c_char) -> i32 {
    if handle.is_null() || path.is_null() {
        return 1;
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return 2;
    };
    if (*handle).save_bin(p).is_ok() {
        0
    } else {
        3
    }
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_destroy(handle: *mut XavierIronSeq) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_param_count(handle: *const XavierIronSeq) -> i32 {
    (*handle).layout.total_params as i32
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_weight_hash(handle: *const XavierIronSeq) -> u64 {
    (*handle).weight_hash()
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_max_k(handle: *const XavierIronSeq) -> i32 {
    (*handle).cfg.max_thought_steps as i32
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_score_candidate(
    handle: *const XavierIronSeq,
    prompt_bytes: *const u8,
    prompt_len: i32,
    cand_bytes: *const u8,
    cand_len: i32,
    max_k: i32,
    early_exit_thresh: f32,
    ablation_mode: i32,
    out_steps_exec: *mut i32,
    out_exp_steps: *mut f32,
) -> f32 {
    let m = &*handle;
    let p: Vec<usize> = std::slice::from_raw_parts(prompt_bytes, prompt_len as usize)
        .iter()
        .map(|&b| b as usize)
        .collect();
    let c: Vec<usize> = std::slice::from_raw_parts(cand_bytes, cand_len as usize)
        .iter()
        .map(|&b| b as usize)
        .collect();
    let (sc, steps, exp_s) =
        m.score_candidate(&p, &c, max_k as usize, early_exit_thresh, ablation_mode);
    if !out_steps_exec.is_null() {
        *out_steps_exec = steps as i32;
    }
    if !out_exp_steps.is_null() {
        *out_exp_steps = exp_s;
    }
    sc
}

#[no_mangle]
pub unsafe extern "C" fn iron_seq_forward_last_logits(
    handle: *const XavierIronSeq,
    tokens: *const u8,
    seq_len: i32,
    max_k: i32,
    ablation_mode: i32,
    out_logits: *mut f32,
) {
    let m = &*handle;
    let ids: Vec<usize> = std::slice::from_raw_parts(tokens, seq_len as usize)
        .iter()
        .map(|&b| b as usize)
        .collect();
    let mut fc = crate::seq_model::ForwardCache::default();
    m.forward(&ids, max_k as usize, 0.0, ablation_mode, &mut fc);
    let v = m.cfg.vocab_size;
    let start = (fc.t_len - 1) * v;
    ptr::copy_nonoverlapping(fc.logits[start..start + v].as_ptr(), out_logits, v);
}
