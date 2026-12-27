/// # Safety
/// a,b,out have length*width elements and gate has width. out must be exclusive.
#[no_mangle]
pub unsafe extern "C" fn x14_mix(a: *const f32,b: *const f32, gate: *const f32,
    bias: f32, length: usize,width: usize, out: *mut f32){
    let n=length*width;
    let a=std::slice::from_raw_parts(a,n);
    let b=std::slice::from_raw_parts(b,n);
    let gate=std::slice::from_raw_parts(gate,width);
    let out=std::slice::from_raw_parts_mut(out,n);
    let mut running=0.0_f64;
    for t in 0..length {
        let start=t*width;
        for j in 0..width {
            running+=a[start+j] as f64 * gate[j] as f64;
        }
        let p=1.0/(1.0+(-(bias as f64)-running/(t+1) as f64).exp());
        for k in start..start+width {
            out[k]=b[k]+(p as f32)*(a[k]-b[k]);
        }
    }
}
