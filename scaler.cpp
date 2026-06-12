#include <cstdlib>
#include <iostream>

#include "include/args_parser.h"
#include "include/cuda_scaler.h"
#include "include/mpi_scaler.h"
#include "include/openmp.h"
#include "include/serial.h"
#include "include/simd.h"

int main(int argc, char **argv)
{
    Config config;
    if (!parse_args(argc, argv, config))
    {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    std::cout << "Parsed configuration:\n";
    std::cout << "  input:   " << config.input_path << '\n';
    std::cout << "  output:  " << config.output_path << '\n';
    std::cout << "  rows:    " << config.rows << '\n';
    std::cout << "  cols:    " << config.cols << '\n';
    std::cout << "  mode:    " << mode_to_string(config.mode) << '\n';
    std::cout << "  backend: " << backend_to_string(config.backend) << '\n';

    if (config.threads > 0)
    {
        std::cout << "  threads: " << config.threads << '\n';
    }

    if (config.block_rows > 0)
    {
        std::cout << "  block_rows: " << config.block_rows << '\n';
    }

    std::cout << "  disable_output: " << (config.disable_output ? "true" : "false") << '\n';

    switch (config.backend)
    {
    case Backend::Serial:
        return run_serial_scaler(config);
    case Backend::Simd:
        return run_simd_scaler(config);
    case Backend::OpenMP:
        return run_omp_scaler(config);
    case Backend::Mpi:
        return run_mpi_scaler(config);
    case Backend::Cuda:
        return run_cuda_scaler(config);
    default:
        std::cerr << "Backend not implemented yet: "
                  << backend_to_string(config.backend) << '\n';
        return EXIT_FAILURE;
    }
}
