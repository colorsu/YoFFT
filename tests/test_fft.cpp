#include "fft.h"

#include <gtest/gtest.h>
#include <kiss_fft.h>

#include <cmath>
#include <random>
#include <vector>

namespace {

constexpr float kTolerance = 1e-4f;
constexpr float kPi = 3.14159265358979323846f;

yo_cf32 make_sample(float re, float im = 0.0f) {
    yo_cf32 sample;
    sample.re = re;
    sample.im = im;
    return sample;
}

float complex_diff(const yo_cf32& a, const yo_cf32& b) {
    float dr = a.re - b.re;
    float di = a.im - b.im;
    return std::sqrt(dr * dr + di * di);
}

std::vector<yo_cf32> run_yofft(const std::vector<yo_cf32>& input, bool inverse) {
    std::vector<yo_cf32> output(input.size());
    int status = inverse ? yo_ifft_radix2(input.data(), output.data(), input.size())
                         : yo_fft_radix2(input.data(), output.data(), input.size());
    EXPECT_EQ(status, YO_FFT_SUCCESS);
    return output;
}

std::vector<yo_cf32> run_kissfft(const std::vector<yo_cf32>& input, bool inverse) {
    std::vector<yo_cf32> output(input.size());
    std::vector<kiss_fft_cpx> kiss_input(input.size());
    std::vector<kiss_fft_cpx> kiss_output(input.size());

    for (size_t i = 0; i < input.size(); ++i) {
        kiss_input[i].r = input[i].re;
        kiss_input[i].i = input[i].im;
    }

    kiss_fft_cfg cfg = kiss_fft_alloc(static_cast<int>(input.size()), inverse ? 1 : 0, nullptr, nullptr);
    EXPECT_NE(cfg, nullptr);
    if (!cfg) {
        return output;
    }

    kiss_fft(cfg, kiss_input.data(), kiss_output.data());
    kiss_fft_free(cfg);

    float scale = inverse ? 1.0f / static_cast<float>(input.size()) : 1.0f;
    for (size_t i = 0; i < input.size(); ++i) {
        output[i].re = kiss_output[i].r * scale;
        output[i].im = kiss_output[i].i * scale;
    }

    return output;
}

void expect_vectors_close(const std::vector<yo_cf32>& lhs,
                          const std::vector<yo_cf32>& rhs,
                          float tolerance) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        EXPECT_LT(complex_diff(lhs[i], rhs[i]), tolerance)
            << "Mismatch at index " << i
            << ", lhs = (" << lhs[i].re << ", " << lhs[i].im << ")"
            << ", rhs = (" << rhs[i].re << ", " << rhs[i].im << ")";
    }
}

std::vector<yo_cf32> make_random_signal(size_t n, float amplitude = 1.0f) {
    std::vector<yo_cf32> signal(n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    for (size_t i = 0; i < n; ++i) {
        signal[i] = make_sample(dist(rng), dist(rng));
    }
    return signal;
}

} // namespace

class FFTComparisonTest : public ::testing::Test {
protected:
    void compare_with_reference(const std::vector<yo_cf32>& input) {
        ASSERT_FALSE(input.empty());
        ASSERT_EQ(input.size() & (input.size() - 1), 0u) << "Input size must be power of two.";

        auto forward_yofft = run_yofft(input, /*inverse=*/false);
        auto forward_kiss = run_kissfft(input, /*inverse=*/false);
        expect_vectors_close(forward_yofft, forward_kiss, kTolerance);

        auto inverse_yofft = run_yofft(forward_yofft, /*inverse=*/true);
        auto inverse_kiss = run_kissfft(forward_kiss, /*inverse=*/true);
        expect_vectors_close(inverse_yofft, inverse_kiss, kTolerance);

        for (size_t i = 0; i < input.size(); ++i) {
            EXPECT_LT(complex_diff(inverse_yofft[i], input[i]), kTolerance)
                << "Round-trip mismatch at index " << i;
        }
    }
};

TEST_F(FFTComparisonTest, ConstantSignal) {
    std::vector<yo_cf32> input(8, make_sample(1.0f));
    compare_with_reference(input);
}

TEST_F(FFTComparisonTest, ImpulseSignal) {
    std::vector<yo_cf32> input(8, make_sample(0.0f));
    input[0] = make_sample(1.0f);
    compare_with_reference(input);
}

TEST_F(FFTComparisonTest, SingleFrequency) {
    const size_t N = 16;
    std::vector<yo_cf32> input(N);
    const float two_pi_over_n = 2.0f * kPi / static_cast<float>(N);
    for (size_t k = 0; k < N; ++k) {
        input[k] = make_sample(std::cos(two_pi_over_n * static_cast<float>(k)));
    }
    compare_with_reference(input);
}

TEST_F(FFTComparisonTest, RandomSignal) {
    compare_with_reference(make_random_signal(32, 0.5f));
}

TEST_F(FFTComparisonTest, ComplexSignal) {
    std::vector<yo_cf32> input = {
        make_sample(1.0f, 1.0f),
        make_sample(-0.5f, 2.0f),
        make_sample(0.25f, -1.5f),
        make_sample(3.0f, 0.0f),
        make_sample(-2.0f, -0.75f),
        make_sample(0.0f, 1.0f),
        make_sample(1.5f, -0.25f),
        make_sample(-1.0f, 0.5f)
    };
    compare_with_reference(input);
}

TEST(FFTErrorHandlingTest, RejectsNullPointers) {
    yo_cf32 buffer[4] = {};
    EXPECT_EQ(yo_fft_radix2(nullptr, buffer, 4), YO_FFT_ERROR_NULL_POINTER);
    EXPECT_EQ(yo_fft_radix2(buffer, nullptr, 4), YO_FFT_ERROR_NULL_POINTER);
    EXPECT_EQ(yo_ifft_radix2(nullptr, buffer, 4), YO_FFT_ERROR_NULL_POINTER);
    EXPECT_EQ(yo_ifft_radix2(buffer, nullptr, 4), YO_FFT_ERROR_NULL_POINTER);
}

TEST(FFTErrorHandlingTest, RejectsNonPowerOfTwo) {
    std::vector<yo_cf32> input(3, make_sample(1.0f));
    std::vector<yo_cf32> output(3);
    EXPECT_EQ(yo_fft_radix2(input.data(), output.data(), input.size()), YO_FFT_ERROR_INVALID_SIZE);
    EXPECT_EQ(yo_ifft_radix2(input.data(), output.data(), input.size()), YO_FFT_ERROR_INVALID_SIZE);
}
