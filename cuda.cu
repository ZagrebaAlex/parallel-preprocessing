#include "include/cuda_scaler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

namespace {

constexpr uint64_t kDefaultBlockRows = 1024ULL;

uint64_t effective_block_rows(const Config& config) {
    if (config.block_rows > 0) {
        return static_cast<uint64_t>(config.block_rows);
    }
    return kDefaultBlockRows;
}

bool read_block(ifstream& input, vector<double>& buffer, uint64_t rows_to_read, uint64_t cols) {
    const size_t values_to_read = static_cast<size_t>(rows_to_read * cols);
    input.read(reinterpret_cast<char*>(buffer.data()),
               static_cast<streamsize>(values_to_read * sizeof(double)));
    return input.gcount() == static_cast<streamsize>(values_to_read * sizeof(double));
}

void update_statistics(const vector<double>& block,
                       uint64_t rows,
                       uint64_t cols,
                       vector<double>& sum,
                       vector<double>& sum_sq,
                       vector<double>& min_val,
                       vector<double>& max_val) {
    for (uint64_t i = 0; i < rows; ++i) {
        const size_t row_offset = static_cast<size_t>(i * cols);
        for (uint64_t j = 0; j < cols; ++j) {
            const size_t idx = static_cast<size_t>(j);
            const double value = block[row_offset + idx];
            sum[idx] += value;
            sum_sq[idx] += value * value;
            min_val[idx] = min(min_val[idx], value);
            max_val[idx] = max(max_val[idx], value);
        }
    }
}

void update_statistics_parallel(const vector<double>& block,
                                uint64_t rows,
                                uint64_t cols,
                                vector<double>& sum,
                                vector<double>& sum_sq,
                                vector<double>& min_val,
                                vector<double>& max_val) {
#ifdef _OPENMP
    const int thread_count = max(1, omp_get_max_threads());
    vector<double> local_sum(static_cast<size_t>(thread_count) * static_cast<size_t>(cols), 0.0);
    vector<double> local_sum_sq(static_cast<size_t>(thread_count) * static_cast<size_t>(cols), 0.0);
    vector<double> local_min(static_cast<size_t>(thread_count) * static_cast<size_t>(cols), numeric_limits<double>::infinity());
    vector<double> local_max(static_cast<size_t>(thread_count) * static_cast<size_t>(cols), -numeric_limits<double>::infinity());

#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        double* tid_sum = local_sum.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
        double* tid_sum_sq = local_sum_sq.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
        double* tid_min = local_min.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
        double* tid_max = local_max.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);

#pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(rows); ++i) {
            const size_t row_offset = static_cast<size_t>(i * static_cast<int64_t>(cols));
            for (uint64_t j = 0; j < cols; ++j) {
                const size_t idx = static_cast<size_t>(j);
                const double value = block[row_offset + idx];
                tid_sum[idx] += value;
                tid_sum_sq[idx] += value * value;
                tid_min[idx] = min(tid_min[idx], value);
                tid_max[idx] = max(tid_max[idx], value);
            }
        }
    }

    for (int t = 0; t < thread_count; ++t) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(cols);
        for (uint64_t j = 0; j < cols; ++j) {
            const size_t idx = static_cast<size_t>(j);
            sum[idx] += local_sum[base + idx];
            sum_sq[idx] += local_sum_sq[base + idx];
            min_val[idx] = min(min_val[idx], local_min[base + idx]);
            max_val[idx] = max(max_val[idx], local_max[base + idx]);
        }
    }
#else
    update_statistics(block, rows, cols, sum, sum_sq, min_val, max_val);
#endif
}

__global__ void scale_standard_kernel(double* data,
                                      std::uint64_t rows,
                                      std::uint64_t cols,
                                      const double* mean,
                                      const double* stddev) {
    const std::uint64_t row = static_cast<std::uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) return;
    const std::uint64_t idx = row * cols + col;
    const double denom = (stddev[col] == 0.0) ? 1.0 : stddev[col];
    data[idx] = (data[idx] - mean[col]) / denom;
}

__global__ void scale_minmax_kernel(double* data,
                                    std::uint64_t rows,
                                    std::uint64_t cols,
                                    const double* min_val,
                                    const double* max_val) {
    const std::uint64_t row = static_cast<std::uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) return;
    const std::uint64_t idx = row * cols + col;
    const double range = max_val[col] - min_val[col];
    const double denom = (range == 0.0) ? 1.0 : range;
    data[idx] = (data[idx] - min_val[col]) / denom;
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        cerr << what << ": " << cudaGetErrorString(err) << '\n';
        throw runtime_error(what);
    }
}

} // namespace

int run_cuda_scaler(const Config& config) {
    try {
        const uint64_t block_rows = effective_block_rows(config);
        const uint64_t rows_to_buffer = min(block_rows, config.rows);

        ifstream input_file(config.input_path, ios::binary);
        if (!input_file) {
            cerr << "Failed to open input file: " << config.input_path << '\n';
            return EXIT_FAILURE;
        }

        vector<double> buffer(static_cast<size_t>(rows_to_buffer * config.cols));
        const size_t buffer_bytes = static_cast<size_t>(rows_to_buffer * config.cols * sizeof(double));
        check_cuda(cudaHostRegister(buffer.data(), buffer_bytes, cudaHostRegisterDefault), "cudaHostRegister buffer");
        vector<double> sum(static_cast<size_t>(config.cols), 0.0);
        vector<double> sum_sq(static_cast<size_t>(config.cols), 0.0);
        vector<double> min_val(static_cast<size_t>(config.cols), numeric_limits<double>::infinity());
        vector<double> max_val(static_cast<size_t>(config.cols), -numeric_limits<double>::infinity());

        chrono::microseconds load_time{0};
        chrono::microseconds stats_time{0};
        chrono::microseconds transform_time{0};
        chrono::microseconds save_time{0};

        uint64_t rows_processed = 0;
        while (rows_processed < config.rows) {
            const uint64_t current_rows = min(block_rows, config.rows - rows_processed);
            const auto load_start = chrono::steady_clock::now();
            if (!read_block(input_file, buffer, current_rows, config.cols)) {
                cerr << "Unexpected end of file while reading statistics block\n";
                return EXIT_FAILURE;
            }
            load_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - load_start);
            const auto stats_start = chrono::steady_clock::now();
            update_statistics_parallel(buffer, current_rows, config.cols, sum, sum_sq, min_val, max_val);
            stats_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - stats_start);
            rows_processed += current_rows;
        }

        vector<double> mean(static_cast<size_t>(config.cols), 0.0);
        vector<double> stddev(static_cast<size_t>(config.cols), 0.0);
        for (uint64_t j = 0; j < config.cols; ++j) {
            const size_t idx = static_cast<size_t>(j);
            mean[idx] = sum[idx] / static_cast<double>(config.rows);
            const double variance = (sum_sq[idx] / static_cast<double>(config.rows)) - (mean[idx] * mean[idx]);
            stddev[idx] = sqrt(max(variance, 0.0));
        }

        input_file.clear();
        input_file.seekg(0, ios::beg);
        if (!input_file) {
            cerr << "Failed to rewind input file\n";
            return EXIT_FAILURE;
        }

        ofstream output_file;
        if (!config.disable_output) {
            output_file.open(config.output_path, ios::binary | ios::trunc);
            if (!output_file) {
                cerr << "Failed to open output file: " << config.output_path << '\n';
                return EXIT_FAILURE;
            }
        }

        const auto start_time = chrono::steady_clock::now();
        double *d_data = nullptr;
        double *d_mean = nullptr;
        double *d_stddev = nullptr;
        double *d_min = nullptr;
        double *d_max = nullptr;
        const size_t bytes = static_cast<size_t>(rows_to_buffer * config.cols * sizeof(double));
        const size_t stats_bytes = static_cast<size_t>(config.cols * sizeof(double));
        check_cuda(cudaMalloc(&d_data, bytes), "cudaMalloc d_data");
        check_cuda(cudaMalloc(&d_mean, stats_bytes), "cudaMalloc d_mean");
        check_cuda(cudaMalloc(&d_stddev, stats_bytes), "cudaMalloc d_stddev");
        check_cuda(cudaMalloc(&d_min, stats_bytes), "cudaMalloc d_min");
        check_cuda(cudaMalloc(&d_max, stats_bytes), "cudaMalloc d_max");

        check_cuda(cudaMemcpy(d_mean, mean.data(), stats_bytes, cudaMemcpyHostToDevice), "cudaMemcpy mean");
        check_cuda(cudaMemcpy(d_stddev, stddev.data(), stats_bytes, cudaMemcpyHostToDevice), "cudaMemcpy stddev");
        check_cuda(cudaMemcpy(d_min, min_val.data(), stats_bytes, cudaMemcpyHostToDevice), "cudaMemcpy min");
        check_cuda(cudaMemcpy(d_max, max_val.data(), stats_bytes, cudaMemcpyHostToDevice), "cudaMemcpy max");

        const dim3 threads_per_block(32, 8);
        rows_processed = 0;
        while (rows_processed < config.rows) {
            const uint64_t current_rows = min(block_rows, config.rows - rows_processed);
            const auto load_start = chrono::steady_clock::now();
            if (!read_block(input_file, buffer, current_rows, config.cols)) {
                cerr << "Unexpected end of file while reading transform block\n";
                return EXIT_FAILURE;
            }
            load_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - load_start);

            const auto transform_start = chrono::steady_clock::now();
            const size_t current_bytes = static_cast<size_t>(current_rows * config.cols * sizeof(double));
            check_cuda(cudaMemcpy(d_data, buffer.data(), current_bytes, cudaMemcpyHostToDevice), "cudaMemcpy input block");

            const dim3 blocks_per_grid(
                static_cast<unsigned int>((config.cols + threads_per_block.x - 1) / threads_per_block.x),
                static_cast<unsigned int>((current_rows + threads_per_block.y - 1) / threads_per_block.y));
            if (config.mode == Mode::Standard) {
                scale_standard_kernel<<<blocks_per_grid, threads_per_block>>>(d_data, current_rows, config.cols, d_mean, d_stddev);
            } else {
                scale_minmax_kernel<<<blocks_per_grid, threads_per_block>>>(d_data, current_rows, config.cols, d_min, d_max);
            }
            check_cuda(cudaGetLastError(), "kernel launch");
            check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            if (!config.disable_output) {
                check_cuda(cudaMemcpy(buffer.data(), d_data, current_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy output block");
            }
            transform_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - transform_start);

            if (!config.disable_output) {
                const auto save_start = chrono::steady_clock::now();
                output_file.write(reinterpret_cast<const char*>(buffer.data()),
                                  static_cast<streamsize>(current_bytes));
                if (!output_file) {
                    cerr << "Failed while writing output file\n";
                    return EXIT_FAILURE;
                }
                save_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - save_start);
            }

            rows_processed += current_rows;
        }

        cudaFree(d_data);
        cudaFree(d_mean);
        cudaFree(d_stddev);
        cudaFree(d_min);
        cudaFree(d_max);
        cudaHostUnregister(buffer.data());

        const auto end_time = chrono::steady_clock::now();
        const auto elapsed_ms = chrono::duration_cast<chrono::milliseconds>(end_time - start_time).count();
        cout << "CUDA runtime: " << elapsed_ms << " ms\n";
        cout << "CUDA load_us: " << load_time.count() << " us\n";
        cout << "CUDA stats_us: " << stats_time.count() << " us\n";
        cout << "CUDA transform_us: " << transform_time.count() << " us\n";
        cout << "CUDA save_us: " << save_time.count() << " us\n";
        return EXIT_SUCCESS;
    } catch (const exception&) {
        return EXIT_FAILURE;
    }
}
