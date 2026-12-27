/* Single-stream CPU reference. Inputs are row-major [length,width]. */
#include <math.h>
#include <stddef.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#ifdef __cplusplus
extern "C"
#endif
API void x14_mix(const float *a, const float *b, const float *gate, float bias,
                 size_t length, size_t width, float *out) {
    double running = 0;
    for (size_t i = 0; i < length; ++i) {
        for (size_t j = 0; j < width; ++j)
            running += (double)a[i*width+j] * gate[j];
        double stop = 1.0 / (1.0 + exp(-bias - running/(i+1)));
        for (size_t j = 0; j < width; ++j) {
            size_t k = i*width+j;
            out[k] = (float)(b[k] + stop * (a[k] - b[k]));
        }
    }
}
