#include "include/mpi_scaler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cerrno>
#include <fstream>
#include <iostream>
#include <limits>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <string>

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

    void report_mpi_error(int errcode, const char *context)
    {
        char error_string[MPI_MAX_ERROR_STRING];
        int error_length = 0;
        MPI_Error_string(errcode, error_string, &error_length);
        cerr << context << ": " << string(error_string, static_cast<size_t>(error_length)) << '\n';
    }

    void report_file_probe(const std::string &path, int rank, const char *label)
    {
        struct stat st;
        char cwd_buf[4096];
        const char *cwd = getcwd(cwd_buf, sizeof(cwd_buf));
        const int stat_rc = stat(path.c_str(), &st);
        cerr << label << " rank=" << rank
             << " path=" << path
             << " cwd=" << (cwd ? cwd : "?")
             << " stat_rc=" << stat_rc;
        if (stat_rc == 0)
        {
            cerr << " size=" << static_cast<unsigned long long>(st.st_size)
                 << " mode=" << oct << (st.st_mode & 0777) << dec;
        }
        cerr << '\n';
    }

    int open_file_serialized(MPI_Comm comm,
                             const Config &config,
                             bool read_only,
                             MPI_File *file,
                             int rank,
                             int size,
                             const char *label)
    {
        int open_err = MPI_SUCCESS;
        for (int turn = 0; turn < size; ++turn)
        {
            if (turn == rank)
            {
                const int amode = read_only ? MPI_MODE_RDONLY : (MPI_MODE_CREATE | MPI_MODE_WRONLY);
                open_err = MPI_File_open(MPI_COMM_SELF,
                                         const_cast<char *>(read_only ? config.input_path.c_str()
                                                                      : config.output_path.c_str()),
                                         amode,
                                         MPI_INFO_NULL,
                                         file);
                if (open_err != MPI_SUCCESS)
                {
                    report_file_probe(read_only ? config.input_path : config.output_path, rank, label);
                    report_mpi_error(open_err, "MPI_File_open failed");
                    cerr << "errno=" << errno << " strerror=" << strerror(errno) << '\n';
                }
            }
            MPI_Barrier(comm);
        }
        return open_err;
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

    bool mpi_read_rows(MPI_File file,
                       vector<double> &buffer,
                       uint64_t rows,
                       uint64_t cols,
                       uint64_t global_row)
    {
        const MPI_Offset offset = static_cast<MPI_Offset>(global_row * cols * sizeof(double));
        const int count = static_cast<int>(rows * cols);
        return MPI_File_read_at(file,
                                offset,
                                buffer.data(),
                                count,
                                MPI_DOUBLE,
                                MPI_STATUS_IGNORE) == MPI_SUCCESS;
    }

    bool mpi_write_rows(MPI_File file,
                        const vector<double> &buffer,
                        uint64_t rows,
                        uint64_t cols,
                        uint64_t global_row)
    {
        const MPI_Offset offset = static_cast<MPI_Offset>(global_row * cols * sizeof(double));
        const int count = static_cast<int>(rows * cols);
        return MPI_File_write_at(file,
                                 offset,
                                 const_cast<double *>(buffer.data()),
                                 count,
                                 MPI_DOUBLE,
                                 MPI_STATUS_IGNORE) == MPI_SUCCESS;
    }

} // namespace

int run_mpi_scaler(const Config &config)
{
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

    MPI_File input_file;
    const int input_open_err = open_file_serialized(MPI_COMM_WORLD,
                                                    config,
                                                    true,
                                                    &input_file,
                                                    rank,
                                                    size,
                                                    "MPI input probe");
    if (input_open_err != MPI_SUCCESS)
    {
        cerr << "Failed to open input file with MPI-IO: " << config.input_path << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_File output_file;
    const bool write_output = !config.disable_output;
    if (write_output)
    {
        const int output_open_err = open_file_serialized(MPI_COMM_WORLD,
                                                         config,
                                                         false,
                                                         &output_file,
                                                         rank,
                                                         size,
                                                         "MPI output probe");
        if (output_open_err != MPI_SUCCESS)
        {
            cerr << "Failed to open output file with MPI-IO: " << config.output_path << '\n';
            MPI_File_close(&input_file);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    const auto start_time = chrono::steady_clock::now();
    chrono::microseconds load_time{0};
    chrono::microseconds stats_time{0};
    chrono::microseconds transform_time{0};
    chrono::microseconds save_time{0};

    for (uint64_t processed = 0; processed < local_rows;)
    {
        const uint64_t current_rows = min(block_rows, local_rows - processed);
        const uint64_t global_row = local_start_row + processed;

        const auto load_start = chrono::steady_clock::now();
        if (!mpi_read_rows(input_file, buffer, current_rows, config.cols, global_row))
        {
            cerr << "Rank " << rank << " failed while reading MPI statistics block\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        load_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - load_start);

        const auto stats_start = chrono::steady_clock::now();
        update_local_stats(buffer, current_rows, config.cols, sum, sum_sq, min_val, max_val);
        stats_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - stats_start);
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

    uint64_t processed = 0;
    while (processed < local_rows)
    {
        const uint64_t current_rows = min(block_rows, local_rows - processed);
        const uint64_t global_row = local_start_row + processed;

        const auto load_start = chrono::steady_clock::now();
        if (!mpi_read_rows(input_file, buffer, current_rows, config.cols, global_row))
        {
            cerr << "Rank " << rank << " failed while reading transform block\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        load_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - load_start);

        const auto transform_start = chrono::steady_clock::now();
        if (config.mode == Mode::Standard)
        {
            apply_standard(buffer, current_rows, config.cols, mean, stddev);
        }
        else
        {
            apply_minmax(buffer, current_rows, config.cols, global_min, global_max);
        }
        transform_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - transform_start);

        if (write_output)
        {
            const auto save_start = chrono::steady_clock::now();
            if (!mpi_write_rows(output_file, buffer, current_rows, config.cols, global_row))
            {
                cerr << "Rank " << rank << " failed while writing transform block\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            save_time += chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - save_start);
        }
        processed += current_rows;
    }

    MPI_Barrier(MPI_COMM_WORLD);

    MPI_File_close(&input_file);
    if (write_output)
    {
        MPI_File_close(&output_file);
    }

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
        cout << "MPI load_us: " << load_time.count() << " us\n";
        cout << "MPI stats_us: " << stats_time.count() << " us\n";
        cout << "MPI transform_us: " << transform_time.count() << " us\n";
        cout << "MPI save_us: " << save_time.count() << " us\n";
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
