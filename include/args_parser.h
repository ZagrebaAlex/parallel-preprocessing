#ifndef ARGS_PARSER_H
#define ARGS_PARSER_H

#include <cstdint>
#include <string>

enum class Mode {
    Standard,
    MinMax
};

enum class Backend {
    Serial,
    Simd,
    OpenMP,
    Mpi,
    Cuda
};

struct Config {
    std::string input_path;
    std::string output_path;
    std::uint64_t rows = 0;
    std::uint64_t cols = 0;
    Mode mode = Mode::Standard;
    Backend backend = Backend::Serial;
    std::int64_t threads = -1;
    std::int64_t block_rows = -1;
    bool disable_output = false;
};

bool parse_args(int argc, char** argv, Config& config);
void print_usage(const char* program_name);
const char* mode_to_string(Mode mode);
const char* backend_to_string(Backend backend);

#endif
