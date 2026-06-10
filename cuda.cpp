#include "include/cuda_scaler.h"

#include <cstdlib>
#include <iostream>

int run_cuda_scaler(const Config& config) {
    (void)config;
    std::cerr << "CUDA support is not available in this build environment.\n";
    std::cerr << "Install the CUDA toolkit and rebuild on a CUDA-enabled machine.\n";
    return EXIT_FAILURE;
}
