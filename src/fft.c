#include "fft.h"

#include <math.h>

#ifndef YO_FFT_PI
#define YO_FFT_PI 3.14159265358979323846f
#endif

static int yo_is_power_of_two(size_t n) {
    return n && ((n & (n - 1)) == 0);
}

static yo_cf32 yo_complex_add(yo_cf32 a, yo_cf32 b) {
    yo_cf32 result = {a.re + b.re, a.im + b.im};
    return result;
}

static yo_cf32 yo_complex_sub(yo_cf32 a, yo_cf32 b) {
    yo_cf32 result = {a.re - b.re, a.im - b.im};
    return result;
}

static yo_cf32 yo_complex_mul(yo_cf32 a, yo_cf32 b) {
    yo_cf32 result = {
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re
    };
    return result;
}

static yo_cf32 yo_complex_scale(yo_cf32 a, float scale) {
    yo_cf32 result = {a.re * scale, a.im * scale};
    return result;
}

static void yo_fft_recursive(const yo_cf32* input,
                              yo_cf32* output,
                              size_t stride,
                              size_t n,
                              int inverse) {
    if (n == 1) {
        output[0] = input[0];
        return;
    }

    size_t half = n / 2;

    yo_fft_recursive(input, output, stride * 2, half, inverse);
    yo_fft_recursive(input + stride, output + half, stride * 2, half, inverse);

    for (size_t k = 0; k < half; ++k) {
        float angle = (inverse ? 2.0f : -2.0f) * YO_FFT_PI * (float)k / (float)n;
        yo_cf32 twiddle = {cosf(angle), sinf(angle)};

        yo_cf32 even = output[k];
        yo_cf32 odd = output[k + half];
        yo_cf32 t = yo_complex_mul(twiddle, odd);

        output[k] = yo_complex_add(even, t);
        output[k + half] = yo_complex_sub(even, t);
    }
}

int yo_fft_radix2(const yo_cf32* input, yo_cf32* output, size_t n) {
    if (!input || !output) {
        return YO_FFT_ERROR_NULL_POINTER;
    }

    if (!yo_is_power_of_two(n)) {
        return YO_FFT_ERROR_INVALID_SIZE;
    }

    yo_fft_recursive(input, output, 1, n, 0);
    return YO_FFT_SUCCESS;
}

int yo_ifft_radix2(const yo_cf32* input, yo_cf32* output, size_t n) {
    if (!input || !output) {
        return YO_FFT_ERROR_NULL_POINTER;
    }

    if (!yo_is_power_of_two(n)) {
        return YO_FFT_ERROR_INVALID_SIZE;
    }

    yo_fft_recursive(input, output, 1, n, 1);

    float scale = 1.0f / (float)n;
    for (size_t i = 0; i < n; ++i) {
        output[i] = yo_complex_scale(output[i], scale);
    }

    return YO_FFT_SUCCESS;
}
