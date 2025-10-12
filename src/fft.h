#ifndef YO_FFT_H
#define YO_FFT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	float re;
	float im;
} yo_cf32;

typedef enum {
	YO_FFT_SUCCESS = 0,
	YO_FFT_ERROR_INVALID_SIZE = -1,
	YO_FFT_ERROR_NULL_POINTER = -2
} yo_fft_result;

int yo_fft_radix2(const yo_cf32* input, yo_cf32* output, size_t n);
int yo_ifft_radix2(const yo_cf32* input, yo_cf32* output, size_t n);

// Non-recursive FFT functions
void *yo_fft_radix2_init(int n);
void yo_fft_radix2_non_recursive(void *fft_hdl, const yo_cf32 *input, yo_cf32 *output);
void yo_ifft_radix2_non_recursive(void *fft_hdl, const yo_cf32 *input, yo_cf32 *output);
void yo_fft_radix2_free(void *fft_hdl);

#ifdef __cplusplus
}
#endif

#endif // YO_FFT_H
