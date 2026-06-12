#include "include/simd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#else
#error "SIMD backend requires AVX2 or ARM NEON support"
#endif

using namespace std;

namespace
{

    constexpr uint64_t kDefaultBlockRows = 1024ULL;
#if defined(__AVX2__)
    constexpr std::size_t kSimdWidth = 4; // 4 doubles in a 256-bit AVX2 register
#elif defined(__aarch64__) || defined(__ARM_NEON)
    constexpr std::size_t kSimdWidth = 2; // 2 doubles in a 128-bit NEON register
#endif

    uint64_t effective_block_rows(const Config &config)
    {
        if (config.block_rows > 0)
        {
            return static_cast<uint64_t>(config.block_rows);
        }
        return kDefaultBlockRows;
    }

    bool read_block(ifstream &input, vector<double> &buffer, uint64_t rows_to_read, uint64_t cols)
    {
        const size_t values_to_read = static_cast<size_t>(rows_to_read * cols);
        input.read(reinterpret_cast<char *>(buffer.data()),
                   static_cast<streamsize>(values_to_read * sizeof(double)));
        return input.gcount() == static_cast<streamsize>(values_to_read * sizeof(double));
    }

    void update_statistics_simd(const vector<double> &block,
                                uint64_t rows,
                                uint64_t cols,
                                vector<double> &sum,
                                vector<double> &sum_sq,
                                vector<double> &min_val,
                                vector<double> &max_val)
    {
#if defined(__AVX2__)
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * cols);
            uint64_t j = 0;

            for (; j + kSimdWidth <= cols; j += kSimdWidth)
            {
                const size_t idx = row_offset + static_cast<size_t>(j);
                const __m256d values = _mm256_loadu_pd(&block[idx]);
                const __m256d values_sq = _mm256_mul_pd(values, values);
                __m256d sum_vec = _mm256_loadu_pd(&sum[static_cast<size_t>(j)]);
                __m256d sum_sq_vec = _mm256_loadu_pd(&sum_sq[static_cast<size_t>(j)]);
                __m256d min_vec = _mm256_loadu_pd(&min_val[static_cast<size_t>(j)]);
                __m256d max_vec = _mm256_loadu_pd(&max_val[static_cast<size_t>(j)]);

                sum_vec = _mm256_add_pd(sum_vec, values);
                sum_sq_vec = _mm256_add_pd(sum_sq_vec, values_sq);
                min_vec = _mm256_min_pd(min_vec, values);
                max_vec = _mm256_max_pd(max_vec, values);

                _mm256_storeu_pd(&sum[static_cast<size_t>(j)], sum_vec);
                _mm256_storeu_pd(&sum_sq[static_cast<size_t>(j)], sum_sq_vec);
                _mm256_storeu_pd(&min_val[static_cast<size_t>(j)], min_vec);
                _mm256_storeu_pd(&max_val[static_cast<size_t>(j)], max_vec);
            }

            for (; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const double value = block[row_offset + col_idx];
                sum[col_idx] += value;
                sum_sq[col_idx] += value * value;
                min_val[col_idx] = min(min_val[col_idx], value);
                max_val[col_idx] = max(max_val[col_idx], value);
            }
        }
#elif defined(__aarch64__) || defined(__ARM_NEON)
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * cols);
            uint64_t j = 0;

            for (; j + kSimdWidth <= cols; j += kSimdWidth)
            {
                const size_t idx = row_offset + static_cast<size_t>(j);
                const float64x2_t values = vld1q_f64(&block[idx]);
                const float64x2_t values_sq = vmulq_f64(values, values);

                float64x2_t sum_vec = vld1q_f64(&sum[static_cast<size_t>(j)]);
                float64x2_t sum_sq_vec = vld1q_f64(&sum_sq[static_cast<size_t>(j)]);
                float64x2_t min_vec = vld1q_f64(&min_val[static_cast<size_t>(j)]);
                float64x2_t max_vec = vld1q_f64(&max_val[static_cast<size_t>(j)]);

                sum_vec = vaddq_f64(sum_vec, values);
                sum_sq_vec = vaddq_f64(sum_sq_vec, values_sq);
                min_vec = vminq_f64(min_vec, values);
                max_vec = vmaxq_f64(max_vec, values);

                vst1q_f64(&sum[static_cast<size_t>(j)], sum_vec);
                vst1q_f64(&sum_sq[static_cast<size_t>(j)], sum_sq_vec);
                vst1q_f64(&min_val[static_cast<size_t>(j)], min_vec);
                vst1q_f64(&max_val[static_cast<size_t>(j)], max_vec);
            }

            for (; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const double value = block[row_offset + col_idx];
                sum[col_idx] += value;
                sum_sq[col_idx] += value * value;
                min_val[col_idx] = min(min_val[col_idx], value);
                max_val[col_idx] = max(max_val[col_idx], value);
            }
        }
#endif
    }

    void apply_standard_scaler_simd(vector<double> &block,
                                    uint64_t rows,
                                    uint64_t cols,
                                    const vector<double> &mean,
                                    const vector<double> &stddev)
    {
#if defined(__AVX2__)
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * cols);
            uint64_t j = 0;
            for (; j + kSimdWidth <= cols; j += kSimdWidth)
            {
                const size_t idx = row_offset + static_cast<size_t>(j);
                const __m256d values = _mm256_loadu_pd(&block[idx]);
                const __m256d mean_vec = _mm256_loadu_pd(&mean[static_cast<size_t>(j)]);
                const __m256d std_vec = _mm256_loadu_pd(&stddev[static_cast<size_t>(j)]);
                const __m256d ones = _mm256_set1_pd(1.0);
                const __m256d zero = _mm256_set1_pd(0.0);
                const __m256d denom = _mm256_blendv_pd(std_vec, ones, _mm256_cmp_pd(std_vec, zero, _CMP_EQ_OQ));
                const __m256d centered = _mm256_sub_pd(values, mean_vec);
                const __m256d scaled = _mm256_div_pd(centered, denom);
                _mm256_storeu_pd(&block[idx], scaled);
            }
            for (; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const size_t idx = row_offset + col_idx;
                const double denom = (stddev[col_idx] == 0.0) ? 1.0 : stddev[col_idx];
                block[idx] = (block[idx] - mean[col_idx]) / denom;
            }
        }
#elif defined(__aarch64__) || defined(__ARM_NEON)
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * cols);
            uint64_t j = 0;
            for (; j + kSimdWidth <= cols; j += kSimdWidth)
            {
                const size_t idx = row_offset + static_cast<size_t>(j);
                const float64x2_t values = vld1q_f64(&block[idx]);
                const float64x2_t mean_vec = vld1q_f64(&mean[static_cast<size_t>(j)]);
                const float64x2_t std_vec = vld1q_f64(&stddev[static_cast<size_t>(j)]);
                const float64x2_t ones = vdupq_n_f64(1.0);
                const uint64x2_t zero_mask = vceqq_f64(std_vec, vdupq_n_f64(0.0));
                const float64x2_t denom = vbslq_f64(zero_mask, ones, std_vec);
                const float64x2_t centered = vsubq_f64(values, mean_vec);
                const float64x2_t scaled = vdivq_f64(centered, denom);
                vst1q_f64(&block[idx], scaled);
            }
            for (; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const size_t idx = row_offset + col_idx;
                const double denom = (stddev[col_idx] == 0.0) ? 1.0 : stddev[col_idx];
                block[idx] = (block[idx] - mean[col_idx]) / denom;
            }
        }
#endif
    }

    void apply_minmax_scaler_simd(vector<double> &block,
                                  uint64_t rows,
                                  uint64_t cols,
                                  const vector<double> &min_val,
                                  const vector<double> &max_val)
    {
#if defined(__AVX2__)
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * cols);
            uint64_t j = 0;
            for (; j + kSimdWidth <= cols; j += kSimdWidth)
            {
                const size_t idx = row_offset + static_cast<size_t>(j);
                const __m256d values = _mm256_loadu_pd(&block[idx]);
                const __m256d min_vec = _mm256_loadu_pd(&min_val[static_cast<size_t>(j)]);
                const __m256d max_vec = _mm256_loadu_pd(&max_val[static_cast<size_t>(j)]);
                const __m256d range = _mm256_sub_pd(max_vec, min_vec);
                const __m256d ones = _mm256_set1_pd(1.0);
                const __m256d zero = _mm256_set1_pd(0.0);
                const __m256d denom = _mm256_blendv_pd(range, ones, _mm256_cmp_pd(range, zero, _CMP_EQ_OQ));
                const __m256d centered = _mm256_sub_pd(values, min_vec);
                const __m256d scaled = _mm256_div_pd(centered, denom);
                _mm256_storeu_pd(&block[idx], scaled);
            }
            for (; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const size_t idx = row_offset + col_idx;
                const double denom = (max_val[col_idx] - min_val[col_idx] == 0.0)
                                         ? 1.0
                                         : (max_val[col_idx] - min_val[col_idx]);
                block[idx] = (block[idx] - min_val[col_idx]) / denom;
            }
        }
#elif defined(__aarch64__) || defined(__ARM_NEON)
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * cols);
            uint64_t j = 0;
            for (; j + kSimdWidth <= cols; j += kSimdWidth)
            {
                const size_t idx = row_offset + static_cast<size_t>(j);
                const float64x2_t values = vld1q_f64(&block[idx]);
                const float64x2_t min_vec = vld1q_f64(&min_val[static_cast<size_t>(j)]);
                const float64x2_t max_vec = vld1q_f64(&max_val[static_cast<size_t>(j)]);
                const float64x2_t range = vsubq_f64(max_vec, min_vec);
                const float64x2_t ones = vdupq_n_f64(1.0);
                const uint64x2_t zero_mask = vceqq_f64(range, vdupq_n_f64(0.0));
                const float64x2_t denom = vbslq_f64(zero_mask, ones, range);
                const float64x2_t centered = vsubq_f64(values, min_vec);
                const float64x2_t scaled = vdivq_f64(centered, denom);
                vst1q_f64(&block[idx], scaled);
            }
            for (; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const size_t idx = row_offset + col_idx;
                const double denom = (max_val[col_idx] - min_val[col_idx] == 0.0)
                                         ? 1.0
                                         : (max_val[col_idx] - min_val[col_idx]);
                block[idx] = (block[idx] - min_val[col_idx]) / denom;
            }
        }
#endif
    }

} // namespace

int run_simd_scaler(const Config &config)
{
    const uint64_t block_rows = effective_block_rows(config);
    const uint64_t rows_to_buffer = min(block_rows, config.rows);

    ifstream input_file(config.input_path, ios::binary);
    if (!input_file)
    {
        cerr << "Failed to open input file: " << config.input_path << '\n';
        return EXIT_FAILURE;
    }

    vector<double> buffer(static_cast<size_t>(rows_to_buffer * config.cols));
    vector<double> sum(static_cast<size_t>(config.cols), 0.0);
    vector<double> sum_sq(static_cast<size_t>(config.cols), 0.0);
    vector<double> min_val(static_cast<size_t>(config.cols), numeric_limits<double>::infinity());
    vector<double> max_val(static_cast<size_t>(config.cols), -numeric_limits<double>::infinity());

    chrono::microseconds load_time{0};
    chrono::microseconds stats_time{0};
    chrono::microseconds transform_time{0};
    chrono::microseconds save_time{0};

    const auto start_time = chrono::steady_clock::now();
    uint64_t rows_processed = 0;
    while (rows_processed < config.rows)
    {
        const uint64_t current_rows = min(block_rows, config.rows - rows_processed);
        const auto load_start = chrono::steady_clock::now();
        if (!read_block(input_file, buffer, current_rows, config.cols))
        {
            cerr << "Unexpected end of file while reading statistics block\n";
            return EXIT_FAILURE;
        }
        load_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - load_start);
        const auto stats_start = chrono::steady_clock::now();
        update_statistics_simd(buffer, current_rows, config.cols, sum, sum_sq, min_val, max_val);
        stats_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - stats_start);
        rows_processed += current_rows;
    }

    vector<double> mean(static_cast<size_t>(config.cols), 0.0);
    vector<double> stddev(static_cast<size_t>(config.cols), 0.0);
    for (uint64_t j = 0; j < config.cols; ++j)
    {
        const size_t idx = static_cast<size_t>(j);
        mean[idx] = sum[idx] / static_cast<double>(config.rows);
        const double variance = (sum_sq[idx] / static_cast<double>(config.rows)) - (mean[idx] * mean[idx]);
        stddev[idx] = sqrt(max(variance, 0.0));
    }

    input_file.clear();
    input_file.seekg(0, ios::beg);
    if (!input_file)
    {
        cerr << "Failed to rewind input file\n";
        return EXIT_FAILURE;
    }

    ofstream output_file;
    if (!config.disable_output)
    {
        output_file.open(config.output_path, ios::binary);
        if (!output_file)
        {
            cerr << "Failed to open output file: " << config.output_path << '\n';
            return EXIT_FAILURE;
        }
    }

    rows_processed = 0;
    while (rows_processed < config.rows)
    {
        const uint64_t current_rows = min(block_rows, config.rows - rows_processed);
        const auto load_start = chrono::steady_clock::now();
        if (!read_block(input_file, buffer, current_rows, config.cols))
        {
            cerr << "Unexpected end of file while reading transform block\n";
            return EXIT_FAILURE;
        }
        load_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - load_start);

        const auto transform_start = chrono::steady_clock::now();
        if (config.mode == Mode::Standard)
        {
            apply_standard_scaler_simd(buffer, current_rows, config.cols, mean, stddev);
        }
        else
        {
            apply_minmax_scaler_simd(buffer, current_rows, config.cols, min_val, max_val);
        }
        transform_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - transform_start);

        if (!config.disable_output)
        {
            const auto save_start = chrono::steady_clock::now();
            output_file.write(reinterpret_cast<const char *>(buffer.data()),
                              static_cast<streamsize>(current_rows * config.cols * sizeof(double)));
            if (!output_file)
            {
                cerr << "Failed while writing output file\n";
                return EXIT_FAILURE;
            }
            save_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - save_start);
        }

        rows_processed += current_rows;
    }

    const auto end_time = chrono::steady_clock::now();
    const auto elapsed_ms = chrono::duration_cast<chrono::milliseconds>(end_time - start_time).count();
    cout << "SIMD runtime: " << elapsed_ms << " ms\n";
    cout << "SIMD load_us: " << load_time.count() << " us\n";
    cout << "SIMD stats_us: " << stats_time.count() << " us\n";
    cout << "SIMD transform_us: " << transform_time.count() << " us\n";
    cout << "SIMD save_us: " << save_time.count() << " us\n";
    return EXIT_SUCCESS;
}
