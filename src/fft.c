#include "fft.h"

#include <math.h>
#include <stdlib.h>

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

typedef struct {
    int n;
    int log2n;
    int *shuffle_index_table;
    yo_cf32 *temp;
    yo_cf32 *twiddle_table;
} yo_fft_radix2_t;

void *yo_fft_radix2_init(int n)
{
    if (!yo_is_power_of_two(n)) {
        return NULL;
    }

    yo_fft_radix2_t *fft = (yo_fft_radix2_t *)malloc(sizeof(yo_fft_radix2_t));
    if (!fft) {
        return NULL;
    }

    fft->n = n;

    fft->shuffle_index_table = (int *)malloc(sizeof(int) * n);
    if (!fft->shuffle_index_table) {
        free(fft);
        return NULL;
    }

    int log2n = 0;
    size_t temp = n;
    while (temp >>= 1) log2n++;
    int num_bits = log2n;
    fft->log2n = log2n;

    // shuffle index table
    for (int i = 0; i < n; i++) {
        int reversed = 0;
        for (int j = 0; j < num_bits; j++) {
            if (i & (1 << j)) {
                reversed |= 1 << (num_bits - 1 - j);
            }
        }
        fft->shuffle_index_table[i] = reversed;
    }

    fft->temp = (yo_cf32 *)malloc(sizeof(yo_cf32) * n);
    if (!fft->temp) {
        free(fft->shuffle_index_table);
        free(fft);
        return NULL;
    }

    // Allocate and precompute twiddle factors (only N/2 needed due to symmetry)
    // W_N^(k+N/2) = -W_N^k, so we only store the first N/2 values
    int half_n = n / 2;
    fft->twiddle_table = (yo_cf32 *)malloc(sizeof(yo_cf32) * half_n);
    if (!fft->twiddle_table) {
        free(fft->temp);
        free(fft->shuffle_index_table);
        free(fft);
        return NULL;
    }

    // Precompute twiddle factors for FFT (forward transform)
    // W_N^k = e^(-2πik/N) = cos(-2πk/N) + i*sin(-2πk/N)
    for (int i = 0; i < half_n; i++) {
        float angle = -2.0f * YO_FFT_PI * (float)i / (float)n;
        fft->twiddle_table[i].re = cosf(angle);
        fft->twiddle_table[i].im = sinf(angle);
    }

    return fft;
}

void yo_fft_radix2_shuffle_input(void *fft_hdl, const yo_cf32 *input)
{
    if (!fft_hdl || !input) {
        return;
    }

    yo_fft_radix2_t *fft = (yo_fft_radix2_t *)fft_hdl;
    yo_cf32 *output = fft->temp;
    for (int i = 0; i < fft->n; i++) {
        output[fft->shuffle_index_table[i]] = input[i];
    }
}

void yo_fft_radix2_non_recursive_do(void *fft_hdl, yo_cf32 *output, int is_inverse)
{
    if (!fft_hdl || !output) {
        return;
    }

    yo_fft_radix2_t *fft = (yo_fft_radix2_t *)fft_hdl;
    int n = fft->n;
    int log2n = fft->log2n;
    yo_cf32 *data = fft->temp;

    // stage loop
    for (int s = 1; s <= log2n; s++) {
        int m = 1 << s; // m = 2^s
        int half_m = m >> 1;
        int twiddle_step = n / m;  // Step size in the twiddle table
        
        for (int k = 0; k < n; k += m) {
            for (int j = 0; j < half_m; j++) {
                int twiddle_index = j * twiddle_step;
                
                // Handle twiddle table lookup with N/2 symmetry
                // W_N^(k+N/2) = -W_N^k
                yo_cf32 twiddle;
                int half_n = n / 2;
                if (twiddle_index < half_n) {
                    twiddle = fft->twiddle_table[twiddle_index];
                } else {
                    // Use symmetry: W_N^(k+N/2) = -W_N^k
                    twiddle = fft->twiddle_table[twiddle_index - half_n];
                    twiddle.re = -twiddle.re;
                    twiddle.im = -twiddle.im;
                }
                
                // For inverse FFT, conjugate the twiddle factor
                if (is_inverse) {
                    twiddle.im = -twiddle.im;
                }

                yo_cf32 t = yo_complex_mul(twiddle, data[k + j + half_m]);
                yo_cf32 u = data[k + j];

                data[k + j] = yo_complex_add(u, t);
                data[k + j + half_m] = yo_complex_sub(u, t);
            }
        }
    }

    // Copy result to output
    for (int i = 0; i < n; i++) {
        output[i] = data[i];
    }
}

void yo_fft_radix2_non_recursive(void *fft_hdl, const yo_cf32 *input, yo_cf32 *output)
{
    if (!fft_hdl || !input || !output) {
        return;
    }

    yo_fft_radix2_t *fft = (yo_fft_radix2_t *)fft_hdl;
    yo_fft_radix2_shuffle_input(fft_hdl, input);
    yo_fft_radix2_non_recursive_do(fft_hdl, output, 0);
}

void yo_ifft_radix2_non_recursive(void *fft_hdl, const yo_cf32 *input, yo_cf32 *output)
{
    if (!fft_hdl || !input || !output) {
        return;
    }

    yo_fft_radix2_t *fft = (yo_fft_radix2_t *)fft_hdl;
    yo_fft_radix2_shuffle_input(fft_hdl, input);
    yo_fft_radix2_non_recursive_do(fft_hdl, output, 1);

    // Scale the output
    float scale = 1.0f / (float)fft->n;
    for (int i = 0; i < fft->n; i++) {
        output[i] = yo_complex_scale(output[i], scale);
    }
}

void yo_fft_radix2_free(void * fft_hdl)
{
    if (fft_hdl) {
        yo_fft_radix2_t *fft = (yo_fft_radix2_t *)fft_hdl;
        if (fft->shuffle_index_table) {
            free(fft->shuffle_index_table);
        }
        if (fft->temp) {
            free(fft->temp);
        }
        if (fft->twiddle_table) {
            free(fft->twiddle_table);
        }
        free(fft);
    }
}
