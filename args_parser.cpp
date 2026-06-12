#include <exception>
#include <iostream>
#include "include/args_parser.h"

void print_usage(const char *program_name)
{
    std::cerr
        << "Usage:\n"
        << "  " << program_name
        << " input.bin output.bin N D mode [backend] [backend_value] [block_rows]\n\n"
        << "Arguments:\n"
        << "  input.bin       Raw binary input file\n"
        << "  output.bin      Raw binary output file\n"
        << "  N               Number of rows (samples)\n"
        << "  D               Number of columns (features)\n"
        << "  mode            standard | minmax\n"
        << "  backend         optional: serial | simd | omp | mpi | cuda\n"
        << "  backend_value   optional: threads for omp, rank info later if needed\n"
        << "  block_rows      optional: rows processed per block\n"
        << "  --no-output     optional: skip writing output files during benchmarking\n";
}

static bool parse_u64(const std::string &text, std::uint64_t &value)
{
    try
    {
        std::size_t pos = 0;
        const unsigned long long parsed = std::stoull(text, &pos, 10);
        if (pos != text.size())
        {
            return false;
        }
        value = static_cast<std::uint64_t>(parsed);
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

static bool parse_i64(const std::string &text, std::int64_t &value)
{
    try
    {
        std::size_t pos = 0;
        const long long parsed = std::stoll(text, &pos, 10);
        if (pos != text.size())
        {
            return false;
        }
        value = static_cast<std::int64_t>(parsed);
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

static bool parse_mode(const std::string &text, Mode &mode)
{
    if (text == "standard")
    {
        mode = Mode::Standard;
        return true;
    }
    if (text == "minmax")
    {
        mode = Mode::MinMax;
        return true;
    }
    return false;
}

static bool parse_backend(const std::string &text, Backend &backend)
{
    if (text == "serial")
    {
        backend = Backend::Serial;
        return true;
    }
    if (text == "simd")
    {
        backend = Backend::Simd;
        return true;
    }
    if (text == "omp")
    {
        backend = Backend::OpenMP;
        return true;
    }
    if (text == "mpi")
    {
        backend = Backend::Mpi;
        return true;
    }
    if (text == "cuda")
    {
        backend = Backend::Cuda;
        return true;
    }
    return false;
}

bool parse_args(int argc, char **argv, Config &config)
{
    if (argc < 6)
    {
        return false;
    }

    config.input_path = argv[1];
    config.output_path = argv[2];

    if (!parse_u64(argv[3], config.rows) || config.rows == 0)
    {
        std::cerr << "Invalid N: " << argv[3] << '\n';
        return false;
    }
    if (!parse_u64(argv[4], config.cols) || config.cols == 0)
    {
        std::cerr << "Invalid D: " << argv[4] << '\n';
        return false;
    }
    if (!parse_mode(argv[5], config.mode))
    {
        std::cerr << "Invalid mode: " << argv[5] << '\n';
        return false;
    }

    if (argc >= 7)
    {
        if (!parse_backend(argv[6], config.backend))
        {
            std::cerr << "Invalid backend: " << argv[6] << '\n';
            return false;
        }
    }
    int next_arg = 7;
    if (argc > next_arg && std::string(argv[next_arg]) != "--no-output")
    {
        if (!parse_i64(argv[next_arg], config.threads))
        {
            std::cerr << "Invalid backend value: " << argv[next_arg] << '\n';
            return false;
        }
        ++next_arg;
    }
    if (argc > next_arg && std::string(argv[next_arg]) != "--no-output")
    {
        if (!parse_i64(argv[next_arg], config.block_rows))
        {
            std::cerr << "Invalid block_rows: " << argv[next_arg] << '\n';
            return false;
        }
        if (config.block_rows <= 0)
        {
            std::cerr << "block_rows must be positive\n";
            return false;
        }
        ++next_arg;
    }

    for (int i = next_arg; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--no-output")
        {
            config.disable_output = true;
        }
        else
        {
            std::cerr << "Invalid extra argument: " << argv[i] << '\n';
            return false;
        }
    }

    if (argc > 10)
    {
        std::cerr << "Too many arguments\n";
        return false;
    }

    return true;
}

const char *mode_to_string(Mode mode)
{
    switch (mode)
    {
    case Mode::Standard:
        return "standard";
    case Mode::MinMax:
        return "minmax";
    }
    return "unknown";
}

const char *backend_to_string(Backend backend)
{
    switch (backend)
    {
    case Backend::Serial:
        return "serial";
    case Backend::Simd:
        return "simd";
    case Backend::OpenMP:
        return "omp";
    case Backend::Mpi:
        return "mpi";
    case Backend::Cuda:
        return "cuda";
    }
    return "unknown";
}
