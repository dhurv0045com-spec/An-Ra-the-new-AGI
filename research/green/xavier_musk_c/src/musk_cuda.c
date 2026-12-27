/* Xavier Musk — Dynamic C17 CUDA / cuBLAS / NVRTC GPU backend (Windows & Linux). */
#include "musk_cuda.h"
#include "musk_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE MuskLib;
static MuskLib musk_dlopen(const char* name) { return LoadLibraryA(name); }
static void* musk_dlsym(MuskLib lib, const char* sym) { return (void*)GetProcAddress(lib, sym); }
static void musk_dlclose(MuskLib lib) { if (lib) FreeLibrary(lib); }
#else
#include <dlfcn.h>
typedef void* MuskLib;
static MuskLib musk_dlopen(const char* name) { return dlopen(name, RTLD_LAZY | RTLD_GLOBAL); }
static void* musk_dlsym(MuskLib lib, const char* sym) { return dlsym(lib, sym); }
static void musk_dlclose(MuskLib lib) { if (lib) dlclose(lib); }
#endif

/* Minimal opaque typedefs matching CUDA Driver / Runtime / cuBLAS / NVRTC ABIs */
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* cublasHandle_t;
typedef void* nvrtcProgram;

#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1
#define CUDA_MEMCPY_H2D 1
#define CUDA_MEMCPY_D2H 2

typedef int (*fn_cudaGetDeviceCount)(int*);
typedef int (*fn_cudaSetDevice)(int);
typedef int (*fn_cudaDeviceSynchronize)(void);
typedef int (*fn_cudaMalloc)(void**, size_t);
typedef int (*fn_cudaFree)(void*);
typedef int (*fn_cudaMemcpy)(void*, const void*, size_t, int);
typedef int (*fn_cudaMemGetInfo)(size_t*, size_t*);
typedef int (*fn_cudaDeviceGetAttribute)(int*, int, int);

typedef int (*fn_cublasCreate)(cublasHandle_t*);
typedef int (*fn_cublasDestroy)(cublasHandle_t);
typedef int (*fn_cublasSgemm)(cublasHandle_t, int, int, int, int, int,
                             const float*, const float*, int, const float*, int,
                             const float*, float*, int);

typedef int (*fn_nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char**, const char**);
typedef int (*fn_nvrtcCompileProgram)(nvrtcProgram, int, const char**);
typedef int (*fn_nvrtcGetPTXSize)(nvrtcProgram, size_t*);
typedef int (*fn_nvrtcGetPTX)(nvrtcProgram, char*);
typedef int (*fn_nvrtcGetProgramLogSize)(nvrtcProgram, size_t*);
typedef int (*fn_nvrtcGetProgramLog)(nvrtcProgram, char*);
typedef int (*fn_nvrtcDestroyProgram)(nvrtcProgram*);

typedef int (*fn_cuModuleLoadData)(CUmodule*, const void*);
typedef int (*fn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef int (*fn_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                 unsigned, void*, void**, void**);
typedef int (*fn_cuModuleUnload)(CUmodule);

struct MuskCudaCtx {
    MuskLib h_drv, h_rt, h_blas, h_rtc;
    MuskCudaCaps caps;
    cublasHandle_t blas;
    CUmodule mod;
    CUfunction fn_rmsnorm, fn_swiglu, fn_rope, fn_embed, fn_add;
    CUfunction fn_bias_silu, fn_silu_bwd, fn_ce_grad, fn_col_sum, fn_sq_sum_zero, fn_sq_sum, fn_adamw_clip;
    double compile_ms;

    fn_cudaGetDeviceCount p_get_dev_cnt;
    fn_cudaSetDevice p_set_dev;
    fn_cudaDeviceSynchronize p_sync;
    fn_cudaMalloc p_malloc;
    fn_cudaFree p_free;
    fn_cudaMemcpy p_memcpy;
    fn_cudaMemGetInfo p_mem_info;
    fn_cudaDeviceGetAttribute p_dev_attr;

    fn_cublasCreate p_blas_create;
    fn_cublasDestroy p_blas_destroy;
    fn_cublasSgemm p_sgemm;

    fn_nvrtcCreateProgram p_rtc_create;
    fn_nvrtcCompileProgram p_rtc_compile;
    fn_nvrtcGetPTXSize p_rtc_ptx_sz;
    fn_nvrtcGetPTX p_rtc_ptx;
    fn_nvrtcGetProgramLogSize p_rtc_log_sz;
    fn_nvrtcGetProgramLog p_rtc_log;
    fn_nvrtcDestroyProgram p_rtc_destroy;

    fn_cuModuleLoadData p_mod_load;
    fn_cuModuleGetFunction p_mod_fn;
    fn_cuLaunchKernel p_launch;
    fn_cuModuleUnload p_mod_unload;
};

static const char* kMuskCudaKernels =
"extern \"C\" __global__ void musk_rmsnorm_fwd(const float* x, const float* g, float* y, int T, int D, float eps) {\n"
"    int t = blockIdx.x;\n"
"    if (t >= T) return;\n"
"    const float* xt = x + t * D;\n"
"    float* yt = y + t * D;\n"
"    float ss = 0.0f;\n"
"    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xt[d] * xt[d];\n"
"    __shared__ float smem[256];\n"
"    smem[threadIdx.x] = ss;\n"
"    __syncthreads();\n"
"    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {\n"
"        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];\n"
"        __syncthreads();\n"
"    }\n"
"    float ir = rsqrtf(smem[0] / (float)D + eps);\n"
"    for (int d = threadIdx.x; d < D; d += blockDim.x) yt[d] = xt[d] * ir * g[d];\n"
"}\n"
"extern \"C\" __global__ void musk_swiglu_fwd(const float* gate, const float* up, float* out, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) {\n"
"        float g = gate[i];\n"
"        float s = 1.0f / (1.0f + expf(-g));\n"
"        out[i] = (g * s) * up[i];\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void musk_rope_fwd(const float* in, float* out, const float* rcos, const float* rsin, int T, int D, int H) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int hd = D / H;\n"
"    int half = hd / 2;\n"
"    int total = T * H * half;\n"
"    if (idx >= total) return;\n"
"    int q = idx % half;\n"
"    int tmp = idx / half;\n"
"    int h = tmp % H;\n"
"    int t = tmp / H;\n"
"    int off = t * D + h * hd + 2 * q;\n"
"    float a = in[off], b = in[off + 1];\n"
"    float c = rcos[t * half + q], s = rsin[t * half + q];\n"
"    out[off] = c * a - s * b;\n"
"    out[off + 1] = s * a + c * b;\n"
"}\n"
"extern \"C\" __global__ void musk_embed_fwd(const float* emb, const int* tok, float* out, int T, int D, int V) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx >= T * D) return;\n"
"    int d = idx % D;\n"
"    int t = idx / D;\n"
"    int id = tok[t];\n"
"    if (id < 0) id = 0;\n"
"    if (id >= V) id = V - 1;\n"
"    out[idx] = emb[id * D + d];\n"
"}\n"
"extern \"C\" __global__ void musk_add_bias(float* y, const float* b, int T, int V) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx < T * V) y[idx] += b[idx % V];\n"
"}\n"
"extern \"C\" __global__ void musk_bias_silu_fwd(const float* z, const float* b, float* z_out, float* a_out, int n, int cols) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx < n) {\n"
"        float v = z[idx] + b[idx % cols];\n"
"        z_out[idx] = v;\n"
"        float s = 1.0f / (1.0f + expf(-v));\n"
"        a_out[idx] = v * s;\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void musk_silu_bwd(const float* z, const float* da, float* dz, int n) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx < n) {\n"
"        float g = z[idx];\n"
"        float s = 1.0f / (1.0f + expf(-g));\n"
"        dz[idx] = da[idx] * s * (1.0f + g * (1.0f - s));\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void musk_ce_grad_f32(const float* logits, const int* y, float* dout, int rows, int cols, float inv_n) {\n"
"    int r = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (r >= rows) return;\n"
"    const float* lg = logits + r * cols;\n"
"    float* dg = dout + r * cols;\n"
"    float mx = lg[0];\n"
"    for (int j = 1; j < cols; ++j) if (lg[j] > mx) mx = lg[j];\n"
"    float sm = 0.0f;\n"
"    for (int j = 0; j < cols; ++j) { float e = expf(lg[j] - mx); dg[j] = e; sm += e; }\n"
"    float inv_s = 1.0f / sm;\n"
"    int tgt = y[r];\n"
"    for (int j = 0; j < cols; ++j) {\n"
"        float p = dg[j] * inv_s;\n"
"        dg[j] = (p - (j == tgt ? 1.0f : 0.0f)) * inv_n;\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void musk_col_sum(const float* x, float* out, int rows, int cols) {\n"
"    int c = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (c >= cols) return;\n"
"    float s = 0.0f;\n"
"    for (int r = 0; r < rows; ++r) s += x[r * cols + c];\n"
"    out[c] = s;\n"
"}\n"
"extern \"C\" __global__ void musk_zero_f32(float* x, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) x[i] = 0.0f;\n"
"}\n"
"extern \"C\" __global__ void musk_sq_sum_f32(const float* g, float* out_sum, int n) {\n"
"    __shared__ float smem[256];\n"
"    float ss = 0.0f;\n"
"    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {\n"
"        float v = g[i];\n"
"        ss += v * v;\n"
"    }\n"
"    smem[threadIdx.x] = ss;\n"
"    __syncthreads();\n"
"    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {\n"
"        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];\n"
"        __syncthreads();\n"
"    }\n"
"    if (threadIdx.x == 0) atomicAdd(out_sum, smem[0]);\n"
"}\n"
"extern \"C\" __global__ void musk_adamw_clip_f32(float* p, const float* g, float* m, float* v, const float* gn2_ptr,\n"
"                                               int n, float lr, float wd, float b1, float b2, float eps,\n"
"                                               float bc1, float bc2, float max_norm) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i >= n) return;\n"
"    float gn = sqrtf(gn2_ptr[0]);\n"
"    float scale = (max_norm > 0.0f && gn > max_norm) ? (max_norm / gn) : 1.0f;\n"
"    float gi = g[i] * scale;\n"
"    float mi = b1 * m[i] + (1.0f - b1) * gi;\n"
"    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;\n"
"    m[i] = mi; v[i] = vi;\n"
"    float mh = mi / bc1;\n"
"    float vh = vi / bc2;\n"
"    float pi = p[i];\n"
"    p[i] = pi * (1.0f - lr * wd) - lr * (mh / (sqrtf(vh) + eps));\n"
"}\n";

static void set_err(char* buf, size_t cap, const char* msg) {
    if (buf && cap > 0) snprintf(buf, cap, "%s", msg);
}

static MuskStatus compile_kernels(MuskCudaCtx* c, char* err_buf, size_t err_cap) {
    if (c->mod) return MUSK_OK;
    double t0 = musk_now_ms();
    nvrtcProgram prog = NULL;
    if (c->p_rtc_create(&prog, kMuskCudaKernels, "musk_kernels.cu", 0, NULL, NULL) != 0) {
        set_err(err_buf, err_cap, "nvrtcCreateProgram failed");
        return MUSK_ERR_CUDA;
    }
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", c->caps.sm_major, c->caps.sm_minor);
    const char* opts[1] = { arch_opt };
    int rc = c->p_rtc_compile(prog, 1, opts);
    if (rc != 0) {
        size_t lsz = 0;
        c->p_rtc_log_sz(prog, &lsz);
        char* log = (char*)calloc(lsz + 1, 1);
        if (log) { c->p_rtc_log(prog, log); set_err(err_buf, err_cap, log); free(log); }
        c->p_rtc_destroy(&prog);
        return MUSK_ERR_CUDA;
    }
    size_t psz = 0;
    c->p_rtc_ptx_sz(prog, &psz);
    char* ptx = (char*)calloc(psz + 1, 1);
    if (!ptx) { c->p_rtc_destroy(&prog); return MUSK_ERR_OOM; }
    c->p_rtc_ptx(prog, ptx);
    c->p_rtc_destroy(&prog);

    rc = c->p_mod_load(&c->mod, ptx);
    free(ptx);
    if (rc != 0) {
        set_err(err_buf, err_cap, "cuModuleLoadData failed");
        return MUSK_ERR_CUDA;
    }
    if (c->p_mod_fn(&c->fn_rmsnorm, c->mod, "musk_rmsnorm_fwd") != 0 ||
        c->p_mod_fn(&c->fn_swiglu, c->mod, "musk_swiglu_fwd") != 0 ||
        c->p_mod_fn(&c->fn_rope, c->mod, "musk_rope_fwd") != 0 ||
        c->p_mod_fn(&c->fn_embed, c->mod, "musk_embed_fwd") != 0 ||
        c->p_mod_fn(&c->fn_add, c->mod, "musk_add_bias") != 0 ||
        c->p_mod_fn(&c->fn_bias_silu, c->mod, "musk_bias_silu_fwd") != 0 ||
        c->p_mod_fn(&c->fn_silu_bwd, c->mod, "musk_silu_bwd") != 0 ||
        c->p_mod_fn(&c->fn_ce_grad, c->mod, "musk_ce_grad_f32") != 0 ||
        c->p_mod_fn(&c->fn_col_sum, c->mod, "musk_col_sum") != 0 ||
        c->p_mod_fn(&c->fn_sq_sum_zero, c->mod, "musk_zero_f32") != 0 ||
        c->p_mod_fn(&c->fn_sq_sum, c->mod, "musk_sq_sum_f32") != 0 ||
        c->p_mod_fn(&c->fn_adamw_clip, c->mod, "musk_adamw_clip_f32") != 0) {
        set_err(err_buf, err_cap, "cuModuleGetFunction failed");
        return MUSK_ERR_CUDA;
    }
    c->compile_ms = musk_now_ms() - t0;
    return MUSK_OK;
}

MuskCudaCtx* musk_cuda_create(int device_id, MuskCudaCaps* out_caps, char* err_buf, size_t err_cap) {
    MuskCudaCtx* c = (MuskCudaCtx*)calloc(1, sizeof(MuskCudaCtx));
    if (!c) { set_err(err_buf, err_cap, "OOM"); return NULL; }
#if defined(_WIN32)
    c->h_drv = musk_dlopen("nvcuda.dll");
    c->h_rt = musk_dlopen("cudart64_12.dll");
    c->h_blas = musk_dlopen("cublas64_12.dll");
    c->h_rtc = musk_dlopen("nvrtc64_120_0.dll");
    if (!c->h_rtc) c->h_rtc = musk_dlopen("nvrtc64_120_0.alt.dll");
#else
    c->h_drv = musk_dlopen("libcuda.so.1");
    c->h_rt = musk_dlopen("libcudart.so.12");
    if (!c->h_rt) c->h_rt = musk_dlopen("libcudart.so");
    c->h_blas = musk_dlopen("libcublas.so.12");
    if (!c->h_blas) c->h_blas = musk_dlopen("libcublas.so");
    c->h_rtc = musk_dlopen("libnvrtc.so.12");
    if (!c->h_rtc) c->h_rtc = musk_dlopen("libnvrtc.so");
#endif
    if (!c->h_drv || !c->h_rt || !c->h_blas || !c->h_rtc) {
        set_err(err_buf, err_cap, "CUDA runtime/cuBLAS/NVRTC libraries not found on loader path");
        musk_cuda_destroy(c);
        return NULL;
    }
    c->p_get_dev_cnt = (fn_cudaGetDeviceCount)musk_dlsym(c->h_rt, "cudaGetDeviceCount");
    c->p_set_dev = (fn_cudaSetDevice)musk_dlsym(c->h_rt, "cudaSetDevice");
    c->p_sync = (fn_cudaDeviceSynchronize)musk_dlsym(c->h_rt, "cudaDeviceSynchronize");
    c->p_malloc = (fn_cudaMalloc)musk_dlsym(c->h_rt, "cudaMalloc");
    c->p_free = (fn_cudaFree)musk_dlsym(c->h_rt, "cudaFree");
    c->p_memcpy = (fn_cudaMemcpy)musk_dlsym(c->h_rt, "cudaMemcpy");
    c->p_mem_info = (fn_cudaMemGetInfo)musk_dlsym(c->h_rt, "cudaMemGetInfo");
    c->p_dev_attr = (fn_cudaDeviceGetAttribute)musk_dlsym(c->h_rt, "cudaDeviceGetAttribute");

    c->p_blas_create = (fn_cublasCreate)musk_dlsym(c->h_blas, "cublasCreate_v2");
    c->p_blas_destroy = (fn_cublasDestroy)musk_dlsym(c->h_blas, "cublasDestroy_v2");
    c->p_sgemm = (fn_cublasSgemm)musk_dlsym(c->h_blas, "cublasSgemm_v2");

    c->p_rtc_create = (fn_nvrtcCreateProgram)musk_dlsym(c->h_rtc, "nvrtcCreateProgram");
    c->p_rtc_compile = (fn_nvrtcCompileProgram)musk_dlsym(c->h_rtc, "nvrtcCompileProgram");
    c->p_rtc_ptx_sz = (fn_nvrtcGetPTXSize)musk_dlsym(c->h_rtc, "nvrtcGetPTXSize");
    c->p_rtc_ptx = (fn_nvrtcGetPTX)musk_dlsym(c->h_rtc, "nvrtcGetPTX");
    c->p_rtc_log_sz = (fn_nvrtcGetProgramLogSize)musk_dlsym(c->h_rtc, "nvrtcGetProgramLogSize");
    c->p_rtc_log = (fn_nvrtcGetProgramLog)musk_dlsym(c->h_rtc, "nvrtcGetProgramLog");
    c->p_rtc_destroy = (fn_nvrtcDestroyProgram)musk_dlsym(c->h_rtc, "nvrtcDestroyProgram");

    c->p_mod_load = (fn_cuModuleLoadData)musk_dlsym(c->h_drv, "cuModuleLoadData");
    c->p_mod_fn = (fn_cuModuleGetFunction)musk_dlsym(c->h_drv, "cuModuleGetFunction");
    c->p_launch = (fn_cuLaunchKernel)musk_dlsym(c->h_drv, "cuLaunchKernel");
    c->p_mod_unload = (fn_cuModuleUnload)musk_dlsym(c->h_drv, "cuModuleUnload");

    if (!c->p_get_dev_cnt || !c->p_set_dev || !c->p_sync || !c->p_malloc || !c->p_free ||
        !c->p_memcpy || !c->p_mem_info || !c->p_dev_attr || !c->p_blas_create || !c->p_sgemm ||
        !c->p_rtc_create || !c->p_rtc_compile || !c->p_mod_load || !c->p_launch) {
        set_err(err_buf, err_cap, "missing required CUDA/cuBLAS/NVRTC symbol");
        musk_cuda_destroy(c);
        return NULL;
    }

    int ndev = 0;
    if (c->p_get_dev_cnt(&ndev) != 0 || ndev <= 0) {
        set_err(err_buf, err_cap, "no CUDA devices detected");
        musk_cuda_destroy(c);
        return NULL;
    }
    if (device_id < 0 || device_id >= ndev) device_id = 0;
    if (c->p_set_dev(device_id) != 0) {
        set_err(err_buf, err_cap, "cudaSetDevice failed");
        musk_cuda_destroy(c);
        return NULL;
    }
    /* Query compute capability using official cudaDevAttr enum (75=major, 76=minor) */
    int maj = 0, min = 0;
    c->p_dev_attr(&maj, 75, device_id);
    c->p_dev_attr(&min, 76, device_id);
    size_t vfree = 0, vtot = 0;
    c->p_mem_info(&vfree, &vtot);

    c->caps.available = 1;
    c->caps.device_count = ndev;
    c->caps.sm_major = maj;
    c->caps.sm_minor = min;
    c->caps.vram_free_bytes = vfree;
    c->caps.vram_total_bytes = vtot;
    c->caps.supports_fp32 = 1;
    c->caps.supports_fp16_tc = (maj >= 7) ? 1 : 0;
    c->caps.supports_bf16 = (maj >= 8) ? 1 : 0;
    c->caps.supports_fp4 = 0; /* honest: T4 sm_75 and RTX 4050 sm_89 do NOT have native FP4 TC */
    snprintf(c->caps.gpu_name, sizeof(c->caps.gpu_name), "CUDA sm_%d%d (%d GPU)", maj, min, ndev);

    if (c->p_blas_create(&c->blas) != 0) {
        set_err(err_buf, err_cap, "cublasCreate_v2 failed");
        musk_cuda_destroy(c);
        return NULL;
    }
    if (out_caps) *out_caps = c->caps;
    return c;
}

void musk_cuda_destroy(MuskCudaCtx* c) {
    if (!c) return;
    if (c->mod && c->p_mod_unload) c->p_mod_unload(c->mod);
    if (c->blas && c->p_blas_destroy) c->p_blas_destroy(c->blas);
    musk_dlclose(c->h_rtc);
    musk_dlclose(c->h_blas);
    musk_dlclose(c->h_rt);
    musk_dlclose(c->h_drv);
    free(c);
}

const MuskCudaCaps* musk_cuda_caps(const MuskCudaCtx* ctx) {
    return ctx ? &ctx->caps : NULL;
}

/* Row-major C[M,N] = A[M,K] @ B[N,K]^T via col-major cublasSgemm(T, N, N, M, K, B, K, A, K, C, N) */
MuskStatus musk_cuda_gemm_nt(MuskCudaCtx* ctx, const float* A_h, const float* B_h, float* C_h,
                             size_t M, size_t K, size_t N, double* out_init_ms, double* out_exec_ms) {
    if (!ctx || !A_h || !B_h || !C_h) return MUSK_ERR_NULL;
    void *dA = NULL, *dB = NULL, *dC = NULL;
    double t0 = musk_now_ms();
    if (ctx->p_malloc(&dA, M * K * sizeof(float)) != 0 ||
        ctx->p_malloc(&dB, N * K * sizeof(float)) != 0 ||
        ctx->p_malloc(&dC, M * N * sizeof(float)) != 0) {
        if (dA) ctx->p_free(dA);
        if (dB) ctx->p_free(dB);
        if (dC) ctx->p_free(dC);
        return MUSK_ERR_OOM;
    }
    ctx->p_memcpy(dA, A_h, M * K * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dB, B_h, N * K * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_sync();
    if (out_init_ms) *out_init_ms = musk_now_ms() - t0;

    float alpha = 1.0f, beta = 0.0f;
    double t1 = musk_now_ms();
    int rc = ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                          (int)N, (int)M, (int)K, &alpha,
                          (const float*)dB, (int)K,
                          (const float*)dA, (int)K,
                          &beta, (float*)dC, (int)N);
    ctx->p_sync();
    if (out_exec_ms) *out_exec_ms = musk_now_ms() - t1;
    ctx->p_memcpy(C_h, dC, M * N * sizeof(float), CUDA_MEMCPY_D2H);
    ctx->p_free(dA); ctx->p_free(dB); ctx->p_free(dC);
    return (rc == 0) ? MUSK_OK : MUSK_ERR_CUDA;
}

MuskStatus musk_cuda_bench_gemm_nt(MuskCudaCtx* ctx, const float* A_h, const float* B_h, float* C_h,
                                   size_t M, size_t K, size_t N, int reps,
                                   double* out_h2d_ms, double* out_exec_ms, double* out_d2h_ms) {
    if (!ctx || !A_h || !B_h || !C_h || reps <= 0) return MUSK_ERR_NULL;
    void *dA = NULL, *dB = NULL, *dC = NULL;
    if (ctx->p_malloc(&dA, M * K * sizeof(float)) != 0 ||
        ctx->p_malloc(&dB, N * K * sizeof(float)) != 0 ||
        ctx->p_malloc(&dC, M * N * sizeof(float)) != 0) {
        if (dA) ctx->p_free(dA);
        if (dB) ctx->p_free(dB);
        if (dC) ctx->p_free(dC);
        return MUSK_ERR_OOM;
    }
    double t0 = musk_now_ms();
    ctx->p_memcpy(dA, A_h, M * K * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dB, B_h, N * K * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_sync();
    if (out_h2d_ms) *out_h2d_ms = musk_now_ms() - t0;

    float alpha = 1.0f, beta = 0.0f;
    int rc = 0;
    /* 3 warmup calls to remove cuBLAS lazy kernel initialization from steady-state measurement */
    for (int w = 0; w < 3; ++w) {
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                           (int)N, (int)M, (int)K, &alpha,
                           (const float*)dB, (int)K,
                           (const float*)dA, (int)K,
                           &beta, (float*)dC, (int)N);
    }
    ctx->p_sync();
    double t1 = musk_now_ms();
    for (int r = 0; r < reps; ++r) {
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                           (int)N, (int)M, (int)K, &alpha,
                           (const float*)dB, (int)K,
                           (const float*)dA, (int)K,
                           &beta, (float*)dC, (int)N);
    }
    ctx->p_sync();
    if (out_exec_ms) *out_exec_ms = (musk_now_ms() - t1) / (double)reps;

    double t2 = musk_now_ms();
    ctx->p_memcpy(C_h, dC, M * N * sizeof(float), CUDA_MEMCPY_D2H);
    ctx->p_sync();
    if (out_d2h_ms) *out_d2h_ms = musk_now_ms() - t2;

    ctx->p_free(dA); ctx->p_free(dB); ctx->p_free(dC);
    return (rc == 0) ? MUSK_OK : MUSK_ERR_CUDA;
}

MuskStatus musk_cuda_selftest_kernels(MuskCudaCtx* ctx, float* out_max_err,
                                      double* out_compile_ms, double* out_exec_ms,
                                      char* err_buf, size_t err_cap) {
    if (!ctx) return MUSK_ERR_NULL;
    MuskStatus st = compile_kernels(ctx, err_buf, err_cap);
    if (st != MUSK_OK) return st;
    if (out_compile_ms) *out_compile_ms = ctx->compile_ms;

    int T = 32, D = 64;
    int n = T * D;
    float* x = (float*)malloc((size_t)n * sizeof(float));
    float* g = (float*)malloc((size_t)D * sizeof(float));
    float* y_ref = (float*)malloc((size_t)n * sizeof(float));
    float* y_gpu = (float*)malloc((size_t)n * sizeof(float));
    float* ir = (float*)malloc((size_t)T * sizeof(float));
    float* up = (float*)malloc((size_t)n * sizeof(float));
    float* sg_ref = (float*)malloc((size_t)n * sizeof(float));
    float* sg_gpu = (float*)malloc((size_t)n * sizeof(float));
    MuskRng rng; musk_rng_seed(&rng, 424242ULL);
    for (int i = 0; i < n; ++i) { x[i] = (float)musk_rng_normal01(&rng); up[i] = (float)musk_rng_normal01(&rng); }
    for (int i = 0; i < D; ++i) g[i] = 1.0f + 0.1f * (float)musk_rng_normal01(&rng);

    const MuskOps* ref = musk_ops_scalar_ref();
    float eps = 1e-5f;
    ref->rmsnorm_fwd(x, g, y_ref, ir, (size_t)T, (size_t)D, eps);
    ref->swiglu_fwd(x, up, sg_ref, (size_t)n);

    void *dx = NULL, *dg = NULL, *dy = NULL, *dup = NULL, *dsg = NULL;
    ctx->p_malloc(&dx, (size_t)n * sizeof(float));
    ctx->p_malloc(&dg, (size_t)D * sizeof(float));
    ctx->p_malloc(&dy, (size_t)n * sizeof(float));
    ctx->p_malloc(&dup, (size_t)n * sizeof(float));
    ctx->p_malloc(&dsg, (size_t)n * sizeof(float));
    ctx->p_memcpy(dx, x, (size_t)n * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dg, g, (size_t)D * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dup, up, (size_t)n * sizeof(float), CUDA_MEMCPY_H2D);

    double t0 = musk_now_ms();
    void* args_rms[] = { &dx, &dg, &dy, &T, &D, &eps };
    int rc1 = ctx->p_launch(ctx->fn_rmsnorm, (unsigned)T, 1, 1, 64, 1, 1, 0, NULL, args_rms, NULL);
    void* args_sg[] = { &dx, &dup, &dsg, &n };
    unsigned grid = (unsigned)((n + 255) / 256);
    int rc2 = ctx->p_launch(ctx->fn_swiglu, grid, 1, 1, 256, 1, 1, 0, NULL, args_sg, NULL);
    ctx->p_sync();
    if (out_exec_ms) *out_exec_ms = musk_now_ms() - t0;

    ctx->p_memcpy(y_gpu, dy, (size_t)n * sizeof(float), CUDA_MEMCPY_D2H);
    ctx->p_memcpy(sg_gpu, dsg, (size_t)n * sizeof(float), CUDA_MEMCPY_D2H);
    ctx->p_free(dx); ctx->p_free(dg); ctx->p_free(dy); ctx->p_free(dup); ctx->p_free(dsg);

    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e1 = fabsf(y_ref[i] - y_gpu[i]);
        float e2 = fabsf(sg_ref[i] - sg_gpu[i]);
        if (e1 > max_err) max_err = e1;
        if (e2 > max_err) max_err = e2;
    }
    free(x); free(g); free(y_ref); free(y_gpu); free(ir); free(up); free(sg_ref); free(sg_gpu);
    if (out_max_err) *out_max_err = max_err;
    if (rc1 != 0 || rc2 != 0) { set_err(err_buf, err_cap, "cuLaunchKernel failed"); return MUSK_ERR_CUDA; }
    return (max_err < 1e-4f) ? MUSK_OK : MUSK_ERR_NAN;
}

/* Measure GPU H2D + embed + RMSNorm + cuBLAS lm_head + bias + D2H steady-state */
MuskStatus musk_cuda_bench_seq_forward(MuskCudaCtx* ctx, const MuskSeqWeights* w,
                                       const int32_t* tokens, size_t B, size_t T,
                                       float* out_logits_sample0,
                                       double* out_h2d_ms, double* out_compute_ms,
                                       double* out_d2h_ms, char* err_buf, size_t err_cap) {
    if (!ctx || !w || !tokens) return MUSK_ERR_NULL;
    MuskStatus st = compile_kernels(ctx, err_buf, err_cap);
    if (st != MUSK_OK) return st;

    int D = (int)w->cfg.d_model, V = (int)w->cfg.vocab_size;
    int BT = (int)(B * T);
    void *d_emb = NULL, *d_tok = NULL, *d_h = NULL, *d_fn = NULL, *d_hn = NULL, *d_lw = NULL, *d_lb = NULL, *d_out = NULL;
    size_t sz_emb = (size_t)V * D * sizeof(float);
    size_t sz_lw = (size_t)V * D * sizeof(float);
    size_t sz_h = (size_t)BT * D * sizeof(float);
    size_t sz_out = (size_t)BT * V * sizeof(float);
    ctx->p_malloc(&d_emb, sz_emb); ctx->p_malloc(&d_tok, (size_t)BT * sizeof(int));
    ctx->p_malloc(&d_h, sz_h); ctx->p_malloc(&d_fn, (size_t)D * sizeof(float));
    ctx->p_malloc(&d_hn, sz_h); ctx->p_malloc(&d_lw, sz_lw);
    ctx->p_malloc(&d_lb, (size_t)V * sizeof(float)); ctx->p_malloc(&d_out, sz_out);

    double t0 = musk_now_ms();
    ctx->p_memcpy(d_emb, w->params + w->layout.byte_emb.offset, sz_emb, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_fn, w->params + w->layout.final_norm.offset, (size_t)D * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_lw, w->params + w->layout.lm_head_w.offset, sz_lw, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_lb, w->params + w->layout.lm_head_b.offset, (size_t)V * sizeof(float), CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_tok, tokens, (size_t)BT * sizeof(int), CUDA_MEMCPY_H2D);
    ctx->p_sync();
    if (out_h2d_ms) *out_h2d_ms = musk_now_ms() - t0;

    double t1 = musk_now_ms();
    int total_h = BT * D;
    void* a_emb[] = { &d_emb, &d_tok, &d_h, &BT, &D, &V };
    ctx->p_launch(ctx->fn_embed, (unsigned)((total_h + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_emb, NULL);
    float eps = w->cfg.eps;
    void* a_rms[] = { &d_h, &d_fn, &d_hn, &BT, &D, &eps };
    ctx->p_launch(ctx->fn_rmsnorm, (unsigned)BT, 1, 1, 64, 1, 1, 0, NULL, a_rms, NULL);
    float alpha = 1.0f, beta = 0.0f;
    ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, V, BT, D, &alpha,
                 (const float*)d_lw, D, (const float*)d_hn, D, &beta, (float*)d_out, V);
    int total_o = BT * V;
    void* a_add[] = { &d_out, &d_lb, &BT, &V };
    ctx->p_launch(ctx->fn_add, (unsigned)((total_o + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_add, NULL);
    ctx->p_sync();
    if (out_compute_ms) *out_compute_ms = musk_now_ms() - t1;

    double t2 = musk_now_ms();
    if (out_logits_sample0) {
        ctx->p_memcpy(out_logits_sample0, d_out, (size_t)T * (size_t)V * sizeof(float), CUDA_MEMCPY_D2H);
    }
    ctx->p_sync();
    if (out_d2h_ms) *out_d2h_ms = musk_now_ms() - t2;

    ctx->p_free(d_emb); ctx->p_free(d_tok); ctx->p_free(d_h); ctx->p_free(d_fn);
    ctx->p_free(d_hn); ctx->p_free(d_lw); ctx->p_free(d_lb); ctx->p_free(d_out);
    return MUSK_OK;
}

/* Full GPU-resident ConceptNet training (matches musk_cnet_train_cls math exactly). */
MuskStatus musk_cuda_cnet_train_cls(MuskCudaCtx* ctx, MuskConceptNet* net,
                                    const float* x_h, const int64_t* y_h,
                                    size_t n, int steps, float lr, float wd,
                                    double* out_h2d_ms, double* out_train_ms,
                                    double* out_d2h_ms, char* err_buf, size_t err_cap) {
    if (!ctx || !net || !x_h || !y_h || n == 0 || steps <= 0) return MUSK_ERR_NULL;
    MuskStatus st = compile_kernels(ctx, err_buf, err_cap);
    if (st != MUSK_OK) return st;

    int N = (int)n;
    int I = (int)net->in_dim, H1 = (int)net->h1, H2 = (int)net->h2, O = (int)net->out_dim;
    int P = (int)net->total_params;
    int use_skip = net->use_skip;

    size_t off_w1 = 0;
    size_t off_b1 = off_w1 + (size_t)H1 * I;
    size_t off_w2 = off_b1 + (size_t)H1;
    size_t off_b2 = off_w2 + (size_t)H2 * H1;
    size_t off_w3 = off_b2 + (size_t)H2;
    size_t off_b3 = off_w3 + (size_t)O * H2;
    size_t off_ws = off_b3 + (size_t)O;
    size_t off_bs = off_ws + (size_t)O * I;

    int* y_i32 = (int*)malloc((size_t)N * sizeof(int));
    if (!y_i32) return MUSK_ERR_OOM;
    for (int i = 0; i < N; ++i) y_i32[i] = (int)y_h[i];

    void *d_p = NULL, *d_g = NULL, *d_m = NULL, *d_v = NULL, *d_gn2 = NULL;
    void *d_x = NULL, *d_y = NULL;
    void *d_z1 = NULL, *d_a1 = NULL, *d_z2 = NULL, *d_a2 = NULL, *d_out = NULL;
    void *d_dout = NULL, *d_da2 = NULL, *d_dz2 = NULL, *d_da1 = NULL, *d_dz1 = NULL;
    int aok = (ctx->p_malloc(&d_p, (size_t)P * 4) == 0) &&
              (ctx->p_malloc(&d_g, (size_t)P * 4) == 0) &&
              (ctx->p_malloc(&d_m, (size_t)P * 4) == 0) &&
              (ctx->p_malloc(&d_v, (size_t)P * 4) == 0) &&
              (ctx->p_malloc(&d_gn2, 4) == 0) &&
              (ctx->p_malloc(&d_x, (size_t)N * I * 4) == 0) &&
              (ctx->p_malloc(&d_y, (size_t)N * 4) == 0) &&
              (ctx->p_malloc(&d_z1, (size_t)N * H1 * 4) == 0) &&
              (ctx->p_malloc(&d_a1, (size_t)N * H1 * 4) == 0) &&
              (ctx->p_malloc(&d_z2, (size_t)N * H2 * 4) == 0) &&
              (ctx->p_malloc(&d_a2, (size_t)N * H2 * 4) == 0) &&
              (ctx->p_malloc(&d_out, (size_t)N * O * 4) == 0) &&
              (ctx->p_malloc(&d_dout, (size_t)N * O * 4) == 0) &&
              (ctx->p_malloc(&d_da2, (size_t)N * H2 * 4) == 0) &&
              (ctx->p_malloc(&d_dz2, (size_t)N * H2 * 4) == 0) &&
              (ctx->p_malloc(&d_da1, (size_t)N * H1 * 4) == 0) &&
              (ctx->p_malloc(&d_dz1, (size_t)N * H1 * 4) == 0);
    if (!aok) {
        free(y_i32);
        void* ptrs[] = { d_p, d_g, d_m, d_v, d_gn2, d_x, d_y, d_z1, d_a1, d_z2, d_a2, d_out, d_dout, d_da2, d_dz2, d_da1, d_dz1 };
        for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i) if (ptrs[i]) ctx->p_free(ptrs[i]);
        return MUSK_ERR_OOM;
    }

    double t0 = musk_now_ms();
    ctx->p_memcpy(d_p, net->params, (size_t)P * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_m, net->m, (size_t)P * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_v, net->v, (size_t)P * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_x, x_h, (size_t)N * I * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(d_y, y_i32, (size_t)N * 4, CUDA_MEMCPY_H2D);
    ctx->p_sync();
    if (out_h2d_ms) *out_h2d_ms = musk_now_ms() - t0;
    free(y_i32);

    float *fp = (float*)d_p, *fg = (float*)d_g;
    float *dw1 = fp + off_w1, *db1 = fp + off_b1, *dw2 = fp + off_w2, *db2 = fp + off_b2;
    float *dw3 = fp + off_w3, *db3 = fp + off_b3, *dws = fp + off_ws, *dbs = fp + off_bs;
    float *dgw1 = fg + off_w1, *dgb1 = fg + off_b1, *dgw2 = fg + off_w2, *dgb2 = fg + off_b2;
    float *dgw3 = fg + off_w3, *dgb3 = fg + off_b3, *dgws = fg + off_ws, *dgbs = fg + off_bs;

    float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f, inv_n = 1.0f / (float)N;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, max_norm = 1.0f;
    int one = 1;
    int n_nh1 = N * H1, n_nh2 = N * H2, n_no = N * O;
    int rc = 0;

    double t1 = musk_now_ms();
    for (int step = 0; step < steps; ++step) {
        /* Layer 1: z1 = x @ w1^T + b1; a1 = silu(z1) */
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, H1, N, I, &alpha, dw1, I, (const float*)d_x, I, &beta0, (float*)d_z1, H1);
        void* a_bs1[] = { &d_z1, &db1, &d_z1, &d_a1, &n_nh1, &H1 };
        rc |= ctx->p_launch(ctx->fn_bias_silu, (unsigned)((n_nh1 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_bs1, NULL);

        /* Layer 2: z2 = a1 @ w2^T + b2; a2 = silu(z2) */
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, H2, N, H1, &alpha, dw2, H1, (const float*)d_a1, H1, &beta0, (float*)d_z2, H2);
        void* a_bs2[] = { &d_z2, &db2, &d_z2, &d_a2, &n_nh2, &H2 };
        rc |= ctx->p_launch(ctx->fn_bias_silu, (unsigned)((n_nh2 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_bs2, NULL);

        /* Layer 3: out = a2 @ w3^T + b3 (+ skip: x @ ws^T + bs) */
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, O, N, H2, &alpha, dw3, H2, (const float*)d_a2, H2, &beta0, (float*)d_out, O);
        void* a_b3[] = { &d_out, &db3, &N, &O };
        rc |= ctx->p_launch(ctx->fn_add, (unsigned)((n_no + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_b3, NULL);
        if (use_skip) {
            rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, O, N, I, &alpha, dws, I, (const float*)d_x, I, &beta1, (float*)d_out, O);
            void* a_bsk[] = { &d_out, &dbs, &N, &O };
            rc |= ctx->p_launch(ctx->fn_add, (unsigned)((n_no + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_bsk, NULL);
        }

        /* CE grad: dout [N, O] */
        void* a_ce[] = { &d_out, &d_y, &d_dout, &N, &O, &inv_n };
        rc |= ctx->p_launch(ctx->fn_ce_grad, (unsigned)((N + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_ce, NULL);

        /* Backward Layer 3: gw3[O,H2] = dout^T @ a2 ; col-major (H2, O) = a2^T @ dout */
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_N, CUBLAS_OP_T, H2, O, N, &alpha, (const float*)d_a2, H2, (const float*)d_dout, O, &beta0, dgw3, H2);
        void* a_cb3[] = { &d_dout, &dgb3, &N, &O };
        rc |= ctx->p_launch(ctx->fn_col_sum, (unsigned)((O + 63) / 64), 1, 1, 64, 1, 1, 0, NULL, a_cb3, NULL);
        if (use_skip) {
            rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_N, CUBLAS_OP_T, I, O, N, &alpha, (const float*)d_x, I, (const float*)d_dout, O, &beta0, dgws, I);
            void* a_cbs[] = { &d_dout, &dgbs, &N, &O };
            rc |= ctx->p_launch(ctx->fn_col_sum, (unsigned)((O + 63) / 64), 1, 1, 64, 1, 1, 0, NULL, a_cbs, NULL);
        }

        /* da2[N,H2] = dout @ w3 ; col-major (H2, N) = w3 @ dout */
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_N, CUBLAS_OP_N, H2, N, O, &alpha, dw3, H2, (const float*)d_dout, O, &beta0, (float*)d_da2, H2);
        void* a_sb2[] = { &d_z2, &d_da2, &d_dz2, &n_nh2 };
        rc |= ctx->p_launch(ctx->fn_silu_bwd, (unsigned)((n_nh2 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_sb2, NULL);

        /* Backward Layer 2 */
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_N, CUBLAS_OP_T, H1, H2, N, &alpha, (const float*)d_a1, H1, (const float*)d_dz2, H2, &beta0, dgw2, H1);
        void* a_cb2[] = { &d_dz2, &dgb2, &N, &H2 };
        rc |= ctx->p_launch(ctx->fn_col_sum, (unsigned)((H2 + 63) / 64), 1, 1, 64, 1, 1, 0, NULL, a_cb2, NULL);
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_N, CUBLAS_OP_N, H1, N, H2, &alpha, dw2, H1, (const float*)d_dz2, H2, &beta0, (float*)d_da1, H1);
        void* a_sb1[] = { &d_z1, &d_da1, &d_dz1, &n_nh1 };
        rc |= ctx->p_launch(ctx->fn_silu_bwd, (unsigned)((n_nh1 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_sb1, NULL);

        /* Backward Layer 1 */
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_N, CUBLAS_OP_T, I, H1, N, &alpha, (const float*)d_x, I, (const float*)d_dz1, H1, &beta0, dgw1, I);
        void* a_cb1[] = { &d_dz1, &dgb1, &N, &H1 };
        rc |= ctx->p_launch(ctx->fn_col_sum, (unsigned)((H1 + 63) / 64), 1, 1, 64, 1, 1, 0, NULL, a_cb1, NULL);

        /* Global grad norm + clipped AdamW completely on GPU */
        void* a_z[] = { &d_gn2, &one };
        rc |= ctx->p_launch(ctx->fn_sq_sum_zero, 1, 1, 1, 32, 1, 1, 0, NULL, a_z, NULL);
        unsigned rgrid = (unsigned)((P + 1023) / 1024);
        if (rgrid < 1) rgrid = 1;
        if (rgrid > 32) rgrid = 32;
        void* a_sq[] = { &d_g, &d_gn2, &P };
        rc |= ctx->p_launch(ctx->fn_sq_sum, rgrid, 1, 1, 256, 1, 1, 0, NULL, a_sq, NULL);

        net->opt_step++;
        float bc1 = 1.0f - powf(b1, (float)net->opt_step);
        float bc2 = 1.0f - powf(b2, (float)net->opt_step);
        void* a_aw[] = { &d_p, &d_g, &d_m, &d_v, &d_gn2, &P, &lr, &wd, &b1, &b2, &eps, &bc1, &bc2, &max_norm };
        rc |= ctx->p_launch(ctx->fn_adamw_clip, (unsigned)((P + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_aw, NULL);
    }
    ctx->p_sync();
    if (out_train_ms) *out_train_ms = musk_now_ms() - t1;

    double t2 = musk_now_ms();
    ctx->p_memcpy(net->params, d_p, (size_t)P * 4, CUDA_MEMCPY_D2H);
    ctx->p_memcpy(net->m, d_m, (size_t)P * 4, CUDA_MEMCPY_D2H);
    ctx->p_memcpy(net->v, d_v, (size_t)P * 4, CUDA_MEMCPY_D2H);
    ctx->p_sync();
    if (out_d2h_ms) *out_d2h_ms = musk_now_ms() - t2;

    void* ptrs[] = { d_p, d_g, d_m, d_v, d_gn2, d_x, d_y, d_z1, d_a1, d_z2, d_a2, d_out, d_dout, d_da2, d_dz2, d_da1, d_dz1 };
    for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i) ctx->p_free(ptrs[i]);
    if (rc != 0) { set_err(err_buf, err_cap, "CUDA kernel/cuBLAS call failed in cnet_train"); return MUSK_ERR_CUDA; }
    return MUSK_OK;
}
