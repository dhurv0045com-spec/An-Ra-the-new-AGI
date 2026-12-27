/* Xavier 15 — Dynamic pure C17 CUDA / cuBLAS / NVRTC backend (Windows & Linux, zero nvcc). */
#include "x15_cuda.h"
#include "x15_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE X15Lib;
static X15Lib x15_dlopen(const char* name) { return LoadLibraryA(name); }
static void* x15_dlsym(X15Lib lib, const char* sym) { return (void*)GetProcAddress(lib, sym); }
static void x15_dlclose(X15Lib lib) { if (lib) FreeLibrary(lib); }
#else
#include <dlfcn.h>
typedef void* X15Lib;
static X15Lib x15_dlopen(const char* name) { return dlopen(name, RTLD_LAZY | RTLD_GLOBAL); }
static void* x15_dlsym(X15Lib lib, const char* sym) { return dlsym(lib, sym); }
static void x15_dlclose(X15Lib lib) { if (lib) dlclose(lib); }
#endif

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
typedef int (*fn_nvrtcDestroyProgram)(nvrtcProgram*);
typedef int (*fn_cuModuleLoadData)(CUmodule*, const void*);
typedef int (*fn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef int (*fn_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                 unsigned, void*, void**, void**);
typedef int (*fn_cuModuleUnload)(CUmodule);

struct X15CudaCtx {
    X15Lib h_drv, h_rt, h_blas, h_rtc;
    X15CudaCaps caps;
    cublasHandle_t blas;
    CUmodule mod;
    CUfunction fn_rmsnorm, fn_swiglu, fn_causal_conv;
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
    fn_nvrtcDestroyProgram p_rtc_destroy;
    fn_cuModuleLoadData p_mod_load;
    fn_cuModuleGetFunction p_mod_fn;
    fn_cuLaunchKernel p_launch;
    fn_cuModuleUnload p_mod_unload;
};

static const char* kX15Kernels =
"extern \"C\" __global__ void x15_rmsnorm(const float* x, const float* g, float* y, int T, int D, float eps) {\n"
"    int t = blockIdx.x; if (t >= T) return;\n"
"    const float* xt = x + t * D; float* yt = y + t * D;\n"
"    float ss = 0.0f;\n"
"    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xt[d] * xt[d];\n"
"    __shared__ float smem[256]; smem[threadIdx.x] = ss; __syncthreads();\n"
"    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s]; __syncthreads(); }\n"
"    float ir = rsqrtf(smem[0] / (float)D + eps);\n"
"    for (int d = threadIdx.x; d < D; d += blockDim.x) yt[d] = xt[d] * ir * g[d];\n"
"}\n"
"extern \"C\" __global__ void x15_swiglu(const float* gate, const float* up, float* out, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) { float g = gate[i]; out[i] = (g / (1.0f + expf(-g))) * up[i]; }\n"
"}\n"
"extern \"C\" __global__ void x15_causal_conv1d(const float* x, const float* w, const float* b, float* y, int T, int D, int K, int G) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx >= T * D) return;\n"
"    int o = idx % D; int t = idx / D;\n"
"    int gch = D / G; int cb = (o / gch) * gch;\n"
"    float s = b[o];\n"
"    for (int k = 0; k < K; ++k) {\n"
"        int st = t + k - (K - 1); if (st < 0) continue;\n"
"        const float* xs = x + st * D + cb;\n"
"        const float* wk = w + (o * K + k) * gch;\n"
"        for (int c = 0; c < gch; ++c) s += xs[c] * wk[c];\n"
"    }\n"
"    y[idx] = s;\n"
"}\n";

static void set_err(char* buf, size_t cap, const char* msg) {
    if (buf && cap > 0) snprintf(buf, cap, "%s", msg);
}

static X15Status compile_kernels(X15CudaCtx* c, char* err_buf, size_t err_cap) {
    if (c->mod) return X15_OK;
    double t0 = x15_now_ms();
    nvrtcProgram prog = NULL;
    if (c->p_rtc_create(&prog, kX15Kernels, "x15_kernels.cu", 0, NULL, NULL) != 0) {
        set_err(err_buf, err_cap, "nvrtcCreateProgram failed"); return X15_ERR_CUDA;
    }
    char opt[64];
    snprintf(opt, sizeof(opt), "--gpu-architecture=compute_%d%d", c->caps.sm_major, c->caps.sm_minor);
    const char* opts[1] = { opt };
    if (c->p_rtc_compile(prog, 1, opts) != 0) {
        c->p_rtc_destroy(&prog); set_err(err_buf, err_cap, "nvrtcCompileProgram failed"); return X15_ERR_CUDA;
    }
    size_t psz = 0; c->p_rtc_ptx_sz(prog, &psz);
    char* ptx = (char*)calloc(psz + 1, 1);
    if (!ptx) { c->p_rtc_destroy(&prog); return X15_ERR_OOM; }
    c->p_rtc_ptx(prog, ptx);
    c->p_rtc_destroy(&prog);
    int rc = c->p_mod_load(&c->mod, ptx);
    free(ptx);
    if (rc != 0 ||
        c->p_mod_fn(&c->fn_rmsnorm, c->mod, "x15_rmsnorm") != 0 ||
        c->p_mod_fn(&c->fn_swiglu, c->mod, "x15_swiglu") != 0 ||
        c->p_mod_fn(&c->fn_causal_conv, c->mod, "x15_causal_conv1d") != 0) {
        set_err(err_buf, err_cap, "cuModuleLoad/GetFunction failed"); return X15_ERR_CUDA;
    }
    c->compile_ms = x15_now_ms() - t0;
    return X15_OK;
}

X15CudaCtx* x15_cuda_create(int device_id, X15CudaCaps* out_caps, char* err_buf, size_t err_cap) {
    X15CudaCtx* c = (X15CudaCtx*)calloc(1, sizeof(X15CudaCtx));
    if (!c) { set_err(err_buf, err_cap, "OOM"); return NULL; }
#if defined(_WIN32)
    c->h_drv = x15_dlopen("nvcuda.dll");
    c->h_rt = x15_dlopen("cudart64_12.dll");
    c->h_blas = x15_dlopen("cublas64_12.dll");
    c->h_rtc = x15_dlopen("nvrtc64_120_0.dll");
    if (!c->h_rtc) c->h_rtc = x15_dlopen("nvrtc64_120_0.alt.dll");
#else
    c->h_drv = x15_dlopen("libcuda.so.1");
    c->h_rt = x15_dlopen("libcudart.so.12"); if (!c->h_rt) c->h_rt = x15_dlopen("libcudart.so.13"); if (!c->h_rt) c->h_rt = x15_dlopen("libcudart.so");
    c->h_blas = x15_dlopen("libcublas.so.12"); if (!c->h_blas) c->h_blas = x15_dlopen("libcublas.so.13"); if (!c->h_blas) c->h_blas = x15_dlopen("libcublas.so");
    c->h_rtc = x15_dlopen("libnvrtc.so.12"); if (!c->h_rtc) c->h_rtc = x15_dlopen("libnvrtc.so.13"); if (!c->h_rtc) c->h_rtc = x15_dlopen("libnvrtc.so");
#endif
    if (!c->h_drv || !c->h_rt || !c->h_blas || !c->h_rtc) {
        set_err(err_buf, err_cap, "CUDA libraries not on loader path"); x15_cuda_destroy(c); return NULL;
    }
    c->p_get_dev_cnt = (fn_cudaGetDeviceCount)x15_dlsym(c->h_rt, "cudaGetDeviceCount");
    c->p_set_dev = (fn_cudaSetDevice)x15_dlsym(c->h_rt, "cudaSetDevice");
    c->p_sync = (fn_cudaDeviceSynchronize)x15_dlsym(c->h_rt, "cudaDeviceSynchronize");
    c->p_malloc = (fn_cudaMalloc)x15_dlsym(c->h_rt, "cudaMalloc");
    c->p_free = (fn_cudaFree)x15_dlsym(c->h_rt, "cudaFree");
    c->p_memcpy = (fn_cudaMemcpy)x15_dlsym(c->h_rt, "cudaMemcpy");
    c->p_mem_info = (fn_cudaMemGetInfo)x15_dlsym(c->h_rt, "cudaMemGetInfo");
    c->p_dev_attr = (fn_cudaDeviceGetAttribute)x15_dlsym(c->h_rt, "cudaDeviceGetAttribute");
    c->p_blas_create = (fn_cublasCreate)x15_dlsym(c->h_blas, "cublasCreate_v2");
    c->p_blas_destroy = (fn_cublasDestroy)x15_dlsym(c->h_blas, "cublasDestroy_v2");
    c->p_sgemm = (fn_cublasSgemm)x15_dlsym(c->h_blas, "cublasSgemm_v2");
    c->p_rtc_create = (fn_nvrtcCreateProgram)x15_dlsym(c->h_rtc, "nvrtcCreateProgram");
    c->p_rtc_compile = (fn_nvrtcCompileProgram)x15_dlsym(c->h_rtc, "nvrtcCompileProgram");
    c->p_rtc_ptx_sz = (fn_nvrtcGetPTXSize)x15_dlsym(c->h_rtc, "nvrtcGetPTXSize");
    c->p_rtc_ptx = (fn_nvrtcGetPTX)x15_dlsym(c->h_rtc, "nvrtcGetPTX");
    c->p_rtc_destroy = (fn_nvrtcDestroyProgram)x15_dlsym(c->h_rtc, "nvrtcDestroyProgram");
    c->p_mod_load = (fn_cuModuleLoadData)x15_dlsym(c->h_drv, "cuModuleLoadData");
    c->p_mod_fn = (fn_cuModuleGetFunction)x15_dlsym(c->h_drv, "cuModuleGetFunction");
    c->p_launch = (fn_cuLaunchKernel)x15_dlsym(c->h_drv, "cuLaunchKernel");
    c->p_mod_unload = (fn_cuModuleUnload)x15_dlsym(c->h_drv, "cuModuleUnload");
    if (!c->p_get_dev_cnt || !c->p_malloc || !c->p_sgemm || !c->p_rtc_compile || !c->p_launch) {
        set_err(err_buf, err_cap, "missing CUDA symbol"); x15_cuda_destroy(c); return NULL;
    }
    int ndev = 0;
    if (c->p_get_dev_cnt(&ndev) != 0 || ndev <= 0) { x15_cuda_destroy(c); return NULL; }
    if (device_id < 0 || device_id >= ndev) device_id = 0;
    c->p_set_dev(device_id);
    int maj = 0, min = 0;
    c->p_dev_attr(&maj, 75, device_id);
    c->p_dev_attr(&min, 76, device_id);
    size_t vf = 0, vt = 0;
    c->p_mem_info(&vf, &vt);
    c->caps.available = 1; c->caps.device_count = ndev;
    c->caps.sm_major = maj; c->caps.sm_minor = min;
    c->caps.vram_free_bytes = vf; c->caps.vram_total_bytes = vt;
    c->caps.supports_fp32 = 1;
    c->caps.supports_fp16_tc = (maj >= 7) ? 1 : 0;
    c->caps.supports_bf16 = (maj >= 8) ? 1 : 0;
    c->caps.supports_fp4 = 0;
    snprintf(c->caps.gpu_name, sizeof(c->caps.gpu_name), "CUDA sm_%d%d (%d GPU)", maj, min, ndev);
    if (c->p_blas_create(&c->blas) != 0) { x15_cuda_destroy(c); return NULL; }
    if (out_caps) *out_caps = c->caps;
    return c;
}

void x15_cuda_destroy(X15CudaCtx* c) {
    if (!c) return;
    if (c->mod && c->p_mod_unload) c->p_mod_unload(c->mod);
    if (c->blas && c->p_blas_destroy) c->p_blas_destroy(c->blas);
    x15_dlclose(c->h_rtc); x15_dlclose(c->h_blas); x15_dlclose(c->h_rt); x15_dlclose(c->h_drv);
    free(c);
}

const X15CudaCaps* x15_cuda_caps(const X15CudaCtx* ctx) { return ctx ? &ctx->caps : NULL; }

X15Status x15_cuda_selftest_kernels(X15CudaCtx* ctx, float* out_max_err,
                                    double* out_compile_ms, double* out_exec_ms,
                                    char* err_buf, size_t err_cap) {
    if (!ctx) return X15_ERR_NULL;
    X15Status st = compile_kernels(ctx, err_buf, err_cap);
    if (st != X15_OK) return st;
    if (out_compile_ms) *out_compile_ms = ctx->compile_ms;

    int T = 32, D = 64, K = 3, G = 8, gch = D / G, n = T * D;
    float* x = (float*)malloc((size_t)n * 4);
    float* g = (float*)malloc((size_t)D * 4);
    float* cw = (float*)malloc((size_t)D * K * gch * 4);
    float* cb = (float*)malloc((size_t)D * 4);
    float* yr = (float*)malloc((size_t)n * 4);
    float* yg = (float*)malloc((size_t)n * 4);
    float* cr = (float*)malloc((size_t)n * 4);
    float* cg = (float*)malloc((size_t)n * 4);
    float* ir = (float*)malloc((size_t)T * 4);
    X15Rng rng; x15_rng_seed(&rng, 15015ULL);
    for (int i = 0; i < n; ++i) x[i] = (float)x15_rng_normal01(&rng);
    for (int i = 0; i < D; ++i) { g[i] = 1.0f + 0.1f * (float)x15_rng_normal01(&rng); cb[i] = 0.05f * (float)x15_rng_normal01(&rng); }
    for (int i = 0; i < D * K * gch; ++i) cw[i] = 0.1f * (float)x15_rng_normal01(&rng);

    const X15Ops* ref = x15_ops_scalar_ref();
    float eps = 1e-5f;
    ref->rmsnorm_fwd(x, g, yr, ir, (size_t)T, (size_t)D, eps);
    x15_causal_conv1d_fwd(x, cw, cb, cr, (size_t)T, (size_t)D, (size_t)K, (size_t)G, 0);

    void *dx = NULL, *dg = NULL, *dy = NULL, *dcw = NULL, *dcb = NULL, *dc = NULL;
    ctx->p_malloc(&dx, (size_t)n * 4); ctx->p_malloc(&dg, (size_t)D * 4); ctx->p_malloc(&dy, (size_t)n * 4);
    ctx->p_malloc(&dcw, (size_t)D * K * gch * 4); ctx->p_malloc(&dcb, (size_t)D * 4); ctx->p_malloc(&dc, (size_t)n * 4);
    ctx->p_memcpy(dx, x, (size_t)n * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dg, g, (size_t)D * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dcw, cw, (size_t)D * K * gch * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dcb, cb, (size_t)D * 4, CUDA_MEMCPY_H2D);

    double t0 = x15_now_ms();
    void* a_rms[] = { &dx, &dg, &dy, &T, &D, &eps };
    int rc1 = ctx->p_launch(ctx->fn_rmsnorm, (unsigned)T, 1, 1, 64, 1, 1, 0, NULL, a_rms, NULL);
    void* a_cv[] = { &dx, &dcw, &dcb, &dc, &T, &D, &K, &G };
    int rc2 = ctx->p_launch(ctx->fn_causal_conv, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a_cv, NULL);
    ctx->p_sync();
    if (out_exec_ms) *out_exec_ms = x15_now_ms() - t0;

    ctx->p_memcpy(yg, dy, (size_t)n * 4, CUDA_MEMCPY_D2H);
    ctx->p_memcpy(cg, dc, (size_t)n * 4, CUDA_MEMCPY_D2H);
    ctx->p_free(dx); ctx->p_free(dg); ctx->p_free(dy); ctx->p_free(dcw); ctx->p_free(dcb); ctx->p_free(dc);

    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e1 = fabsf(yr[i] - yg[i]), e2 = fabsf(cr[i] - cg[i]);
        if (e1 > mx) mx = e1;
        if (e2 > mx) mx = e2;
    }
    free(x); free(g); free(cw); free(cb); free(yr); free(yg); free(cr); free(cg); free(ir);
    if (out_max_err) *out_max_err = mx;
    return (rc1 == 0 && rc2 == 0 && mx < 1e-4f) ? X15_OK : X15_ERR_CUDA;
}

X15Status x15_cuda_bench_gemm_nt(X15CudaCtx* ctx, const float* A_h, const float* B_h, float* C_h,
                                 size_t M, size_t K, size_t N, int reps,
                                 double* out_h2d_ms, double* out_exec_ms, double* out_d2h_ms) {
    if (!ctx || !A_h || !B_h || !C_h || reps <= 0) return X15_ERR_NULL;
    void *dA = NULL, *dB = NULL, *dC = NULL;
    if (ctx->p_malloc(&dA, M * K * 4) != 0 || ctx->p_malloc(&dB, N * K * 4) != 0 || ctx->p_malloc(&dC, M * N * 4) != 0) {
        if (dA) ctx->p_free(dA);
        if (dB) ctx->p_free(dB);
        if (dC) ctx->p_free(dC);
        return X15_ERR_OOM;
    }
    double t0 = x15_now_ms();
    ctx->p_memcpy(dA, A_h, M * K * 4, CUDA_MEMCPY_H2D);
    ctx->p_memcpy(dB, B_h, N * K * 4, CUDA_MEMCPY_H2D);
    ctx->p_sync();
    if (out_h2d_ms) *out_h2d_ms = x15_now_ms() - t0;
    float alpha = 1.0f, beta = 0.0f;
    int rc = 0;
    for (int w = 0; w < 3; ++w) {
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &alpha, (const float*)dB, (int)K, (const float*)dA, (int)K, &beta, (float*)dC, (int)N);
    }
    ctx->p_sync();
    double t1 = x15_now_ms();
    for (int r = 0; r < reps; ++r) {
        rc |= ctx->p_sgemm(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &alpha, (const float*)dB, (int)K, (const float*)dA, (int)K, &beta, (float*)dC, (int)N);
    }
    ctx->p_sync();
    if (out_exec_ms) *out_exec_ms = (x15_now_ms() - t1) / (double)reps;
    double t2 = x15_now_ms();
    ctx->p_memcpy(C_h, dC, M * N * 4, CUDA_MEMCPY_D2H);
    ctx->p_sync();
    if (out_d2h_ms) *out_d2h_ms = x15_now_ms() - t2;
    ctx->p_free(dA); ctx->p_free(dB); ctx->p_free(dC);
    return (rc == 0) ? X15_OK : X15_ERR_CUDA;
}
