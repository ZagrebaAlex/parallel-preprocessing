#include "include/mpi_scaler.h"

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

#if __has_include(<mpi.h>)
#include <mpi.h>
#define PROJECT_HAS_MPI 1
#else
#define PROJECT_HAS_MPI 0
#endif

using namespace std;

#if PROJECT_HAS_MPI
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

    uint64_t rows_for_rank(uint64_t total_rows, int size, int rank)
    {
        const uint64_t base = total_rows / static_cast<uint64_t>(size);
        const uint64_t rem = total_rows % static_cast<uint64_t>(size);
        return base + (static_cast<uint64_t>(rank) < rem ? 1ULL : 0ULL);
    }

    uint64_t start_row_for_rank(uint64_t total_rows, int size, int rank)
    {
        const uint64_t base = total_rows / static_cast<uint64_t>(size);
        const uint64_t rem = total_rows % static_cast<uint64_t>(size);
        return static_cast<uint64_t>(rank) * base + min<uint64_t>(static_cast<uint64_t>(rank), rem);
    }

    size_t offset_for_row(uint64_t row, uint64_t cols)
    {
        return static_cast<size_t>(row * cols);
    }

    void update_local_stats(const vector<double> &block,
                            uint64_t rows,
                            uint64_t cols,
                            vector<double> &sum,
                            vector<double> &sum_sq,
                            vector<double> &min_val,
                            vector<double> &max_val)
    {
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = offset_for_row(i, cols);
            for (uint64_t j = 0; j < cols; ++j)
            {
                const size_t idx = static_cast<size_t>(j);
                const double value = block[row_offset + idx];
                sum[idx] += value;
                sum_sq[idx] += value * value;
                min_val[idx] = min(min_val[idx], value);
                max_val[idx] = max(max_val[idx], value);
            }
        }
    }

    void apply_standard(vector<double> &block,
                        uint64_t rows,
                        uint64_t cols,
                        const vector<double> &mean,
                        const vector<double> &stddev)
    {
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = offset_for_row(i, cols);
            for (uint64_t j = 0; j < cols; ++j)
            {
                const size_t idx = static_cast<size_t>(j);
                const size_t pos = row_offset + idx;
                const double denom = (stddev[idx] == 0.0) ? 1.0 : stddev[idx];
                block[pos] = (block[pos] - mean[idx]) / denom;
            }
        }
    }

    void apply_minmax(vector<double> &block,
                      uint64_t rows,
                      uint64_t cols,
                      const vector<double> &min_val,
                      const vector<double> &max_val)
    {
        for (uint64_t i = 0; i < rows; ++i)
        {
            const size_t row_offset = offset_for_row(i, cols);
            for (uint64_t j = 0; j < cols; ++j)
            {
                const size_t idx = static_cast<size_t>(j);
                const size_t pos = row_offset + idx;
                const double range = max_val[idx] - min_val[idx];
                const double denom = (range == 0.0) ? 1.0 : range;
                block[pos] = (block[pos] - min_val[idx]) / denom;
            }
        }
    }

    bool read_rows(ifstream &in, vector<double> &buffer, uint64_t rows, uint64_t cols)
    {
        const size_t values = static_cast<size_t>(rows * cols);
        in.read(reinterpret_cast<char *>(buffer.data()),
                static_cast<streamsize>(values * sizeof(double)));
        return in.gcount() == static_cast<streamsize>(values * sizeof(double));
    }

    void write_rows(ofstream &out, const vector<double> &buffer, uint64_t rows, uint64_t cols)
    {
        out.write(reinterpret_cast<const char *>(buffer.data()),
                  static_cast<streamsize>(rows * cols * sizeof(double)));
    }

} // namespace

int run_mpi_scaler(const Config &config)
{
    const auto start_time = chrono::steady_clock::now();

    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized)
    {
        MPI_Init(nullptr, nullptr);
    }

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const uint64_t local_rows = rows_for_rank(config.rows, size, rank);
    const uint64_t local_start_row = start_row_for_rank(config.rows, size, rank);
    const uint64_t block_rows = effective_block_rows(config);
    const uint64_t rows_to_buffer = min(block_rows, local_rows);

    vector<double> buffer(static_cast<size_t>(rows_to_buffer * config.cols));
    vector<double> sum(static_cast<size_t>(config.cols), 0.0);
    vector<double> sum_sq(static_cast<size_t>(config.cols), 0.0);
    vector<double> min_val(static_cast<size_t>(config.cols), numeric_limits<double>::infinity());
    vector<double> max_val(static_cast<size_t>(config.cols), -numeric_limits<double>::infinity());

    ifstream input_file;
    if (rank == 0)
    {
        input_file.open(config.input_path, ios::binary);
        if (!input_file)
        {
            cerr << "Failed to open input file: " << config.input_path << '\n';
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    for (uint64_t processed = 0; processed < local_rows;)
    {
        const uint64_t current_rows = min(block_rows, local_rows - processed);
        const uint64_t global_row = local_start_row + processed;

        if (rank == 0)
        {
            input_file.seekg(static_cast<std::streamoff>(global_row * config.cols * sizeof(double)), ios::beg);
            if (!read_rows(input_file, buffer, current_rows, config.cols))
            {
                cerr << "Unexpected end of file while reading MPI statistics block\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        else
        {
            // Non-root ranks read their assigned rows from the shared input file.
            input_file.open(config.input_path, ios::binary);
            if (!input_file)
            {
                cerr << "Rank " << rank << " failed to open input file: " << config.input_path << '\n';
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            input_file.seekg(static_cast<std::streamoff>(global_row * config.cols * sizeof(double)), ios::beg);
            if (!read_rows(input_file, buffer, current_rows, config.cols))
            {
                cerr << "Rank " << rank << " failed while reading MPI statistics block\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            input_file.close();
        }

        update_local_stats(buffer, current_rows, config.cols, sum, sum_sq, min_val, max_val);
        processed += current_rows;
    }

    vector<double> global_sum(static_cast<size_t>(config.cols), 0.0);
    vector<double> global_sum_sq(static_cast<size_t>(config.cols), 0.0);
    vector<double> global_min(static_cast<size_t>(config.cols), numeric_limits<double>::infinity());
    vector<double> global_max(static_cast<size_t>(config.cols), -numeric_limits<double>::infinity());

    MPI_Allreduce(sum.data(), global_sum.data(), static_cast<int>(config.cols), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(sum_sq.data(), global_sum_sq.data(), static_cast<int>(config.cols), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(min_val.data(), global_min.data(), static_cast<int>(config.cols), MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(max_val.data(), global_max.data(), static_cast<int>(config.cols), MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    vector<double> mean(static_cast<size_t>(config.cols), 0.0);
    vector<double> stddev(static_cast<size_t>(config.cols), 0.0);
    for (uint64_t j = 0; j < config.cols; ++j)
    {
        const size_t idx = static_cast<size_t>(j);
        mean[idx] = global_sum[idx] / static_cast<double>(config.rows);
        const double variance = (global_sum_sq[idx] / static_cast<double>(config.rows)) - (mean[idx] * mean[idx]);
        stddev[idx] = sqrt(max(variance, 0.0));
    }

    if (rank == 0)
    {
        input_file.clear();
        input_file.close();
    }

    ifstream transform_input(config.input_path, ios::binary);
    if (!transform_input)
    {
        cerr << "Rank " << rank << " failed to reopen input file\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    uint64_t processed = 0;
    while (processed < local_rows)
    {
        const uint64_t current_rows = min(block_rows, local_rows - processed);
        const uint64_t global_row = local_start_row + processed;

        transform_input.seekg(static_cast<std::streamoff>(global_row * config.cols * sizeof(double)), ios::beg);
        if (!read_rows(transform_input, buffer, current_rows, config.cols))
        {
            cerr << "Rank " << rank << " failed while reading transform block\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (config.mode == Mode::Standard)
        {
            apply_standard(buffer, current_rows, config.cols, mean, stddev);
        }
        else
        {
            apply_minmax(buffer, current_rows, config.cols, global_min, global_max);
        }

        transform_input.clear();

        const std::string tmp_path = config.output_path + ".rank" + to_string(rank);
        ofstream local_out(tmp_path, ios::binary | ios::trunc);
        if (!local_out)
        {
            cerr << "Rank " << rank << " failed to open temporary output file\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        write_rows(local_out, buffer, current_rows, config.cols);
        local_out.close();
        processed += current_rows;
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0)
    {
        ofstream final_out(config.output_path, ios::binary | ios::trunc);
        if (!final_out)
        {
            cerr << "Failed to finalize output file\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        for (int r = 0; r < size; ++r)
        {
            const std::string part = config.output_path + ".rank" + to_string(r);
            ifstream part_in(part, ios::binary);
            if (!part_in)
            {
                cerr << "Missing temporary output shard: " << part << '\n';
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            vector<char> shard_buffer(1 << 20);
            while (part_in)
            {
                part_in.read(shard_buffer.data(), static_cast<streamsize>(shard_buffer.size()));
                const streamsize got = part_in.gcount();
                if (got > 0)
                {
                    final_out.write(shard_buffer.data(), got);
                }
            }
            part_in.close();
            std::remove(part.c_str());
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (!initialized)
    {
        MPI_Finalize();
    }

    const auto end_time = chrono::steady_clock::now();
    const auto elapsed_ms = chrono::duration_cast<chrono::milliseconds>(end_time - start_time).count();
    if (rank == 0)
    {
        cout << "MPI runtime: " << elapsed_ms << " ms\n";
        cout << "MPI ranks: " << size << '\n';
    }
    return EXIT_SUCCESS;
}
#else

int run_mpi_scaler(const Config & /*config*/)
{
    cerr << "MPI support is not available in this build environment.\n";
    cerr << "Install an MPI implementation (e.g. OpenMPI) and rebuild with MPI headers/libraries.\n";
    return EXIT_FAILURE;
}

#endif
