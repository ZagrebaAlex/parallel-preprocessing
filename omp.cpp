#include "include/openmp.h"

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

#include <omp.h>

using namespace std;

namespace
{

    constexpr uint64_t kDefaultBlockRows = 1024ULL;

    uint64_t effective_block_rows(const Config &config)
    {
        if (config.block_rows > 0)
        {
            return static_cast<uint64_t>(config.block_rows);
        }
        return kDefaultBlockRows;
    }

    int requested_threads(const Config &config)
    {
        if (config.threads > 0)
        {
            return static_cast<int>(config.threads);
        }
        return omp_get_max_threads();
    }

    bool read_block(ifstream &input, vector<double> &buffer, uint64_t rows_to_read, uint64_t cols)
    {
        const size_t values_to_read = static_cast<size_t>(rows_to_read * cols);
        input.read(reinterpret_cast<char *>(buffer.data()),
                   static_cast<streamsize>(values_to_read * sizeof(double)));
        return input.gcount() == static_cast<streamsize>(values_to_read * sizeof(double));
    }

    void reduce_partials(vector<double> &sum,
                         vector<double> &sum_sq,
                         vector<double> &min_val,
                         vector<double> &max_val,
                         const vector<vector<double>> &local_sum,
                         const vector<vector<double>> &local_sum_sq,
                         const vector<vector<double>> &local_min,
                         const vector<vector<double>> &local_max,
                         int thread_count,
                         uint64_t cols)
    {
        for (int t = 0; t < thread_count; ++t)
        {
            for (uint64_t j = 0; j < cols; ++j)
            {
                const size_t idx = static_cast<size_t>(j);
                sum[idx] += local_sum[t][idx];
                sum_sq[idx] += local_sum_sq[t][idx];
                min_val[idx] = min(min_val[idx], local_min[t][idx]);
                max_val[idx] = max(max_val[idx], local_max[t][idx]);
            }
        }
    }

    void apply_standard_scaler_omp(vector<double> &block,
                                   uint64_t rows,
                                   uint64_t cols,
                                   const vector<double> &mean,
                                   const vector<double> &stddev,
                                   int thread_count)
    {
#pragma omp parallel for schedule(static) num_threads(thread_count)
        for (int64_t i = 0; i < static_cast<int64_t>(rows); ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * static_cast<int64_t>(cols));
            for (uint64_t j = 0; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const size_t idx = row_offset + col_idx;
                const double denom = (stddev[col_idx] == 0.0) ? 1.0 : stddev[col_idx];
                block[idx] = (block[idx] - mean[col_idx]) / denom;
            }
        }
    }

    void apply_minmax_scaler_omp(vector<double> &block,
                                 uint64_t rows,
                                 uint64_t cols,
                                 const vector<double> &min_val,
                                 const vector<double> &max_val,
                                 int thread_count)
    {
#pragma omp parallel for schedule(static) num_threads(thread_count)
        for (int64_t i = 0; i < static_cast<int64_t>(rows); ++i)
        {
            const size_t row_offset = static_cast<size_t>(i * static_cast<int64_t>(cols));
            for (uint64_t j = 0; j < cols; ++j)
            {
                const size_t col_idx = static_cast<size_t>(j);
                const size_t idx = row_offset + col_idx;
                const double range = max_val[col_idx] - min_val[col_idx];
                const double denom = (range == 0.0) ? 1.0 : range;
                block[idx] = (block[idx] - min_val[col_idx]) / denom;
            }
        }
    }

} // namespace

int run_omp_scaler(const Config &config)
{
    const int thread_count = requested_threads(config);
    const int actual_threads = max(1, thread_count);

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
        vector<vector<double>> local_sum(actual_threads, vector<double>(static_cast<size_t>(config.cols), 0.0));
        vector<vector<double>> local_sum_sq(actual_threads, vector<double>(static_cast<size_t>(config.cols), 0.0));
        vector<vector<double>> local_min(actual_threads, vector<double>(static_cast<size_t>(config.cols), numeric_limits<double>::infinity()));
        vector<vector<double>> local_max(actual_threads, vector<double>(static_cast<size_t>(config.cols), -numeric_limits<double>::infinity()));

#pragma omp parallel num_threads(actual_threads)
        {
            const int tid = omp_get_thread_num();
#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(current_rows); ++i)
            {
                const size_t row_offset = static_cast<size_t>(i * static_cast<int64_t>(config.cols));
                for (uint64_t j = 0; j < config.cols; ++j)
                {
                    const size_t col_idx = static_cast<size_t>(j);
                    const double value = buffer[row_offset + col_idx];
                    local_sum[tid][col_idx] += value;
                    local_sum_sq[tid][col_idx] += value * value;
                    local_min[tid][col_idx] = min(local_min[tid][col_idx], value);
                    local_max[tid][col_idx] = max(local_max[tid][col_idx], value);
                }
            }
        }

        reduce_partials(sum, sum_sq, min_val, max_val,
                        local_sum, local_sum_sq, local_min, local_max,
                        actual_threads, config.cols);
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
            apply_standard_scaler_omp(buffer, current_rows, config.cols, mean, stddev, actual_threads);
        }
        else
        {
            apply_minmax_scaler_omp(buffer, current_rows, config.cols, min_val, max_val, actual_threads);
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
    cout << "OpenMP runtime: " << elapsed_ms << " ms\n";
    cout << "OpenMP threads: " << thread_count << '\n';
    cout << "OpenMP load_us: " << load_time.count() << " us\n";
    cout << "OpenMP stats_us: " << stats_time.count() << " us\n";
    cout << "OpenMP transform_us: " << transform_time.count() << " us\n";
    cout << "OpenMP save_us: " << save_time.count() << " us\n";
    return EXIT_SUCCESS;
}
