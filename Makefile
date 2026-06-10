CXX ?= clang++
MPICXX ?= mpicxx
NVCC ?= nvcc
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -pedantic -Iinclude
OMPFLAGS ?= -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include
OMPLIBS ?= -L/opt/homebrew/opt/libomp/lib -lomp
CUDAFLAGS ?= -std=c++17 -O2 -Iinclude

SCALER_TARGET := scaler
CHECKER_TARGET := checker

ifneq ($(shell command -v $(NVCC) 2>/dev/null),)
CUDA_SOURCE := cuda.cu
CUDA_OBJECT := cuda.o
CUDA_ENABLED := 1
else
CUDA_SOURCE := cuda.cpp
CUDA_OBJECT := cuda.o
CUDA_ENABLED := 0
endif

SCALER_SOURCES := scaler.cpp args_parser.cpp serial.cpp simd.cpp omp.cpp mpi.cpp $(CUDA_SOURCE)
SCALER_OBJECTS := $(SCALER_SOURCES:.cpp=.o)
SCALER_OBJECTS := $(SCALER_OBJECTS:.cu=.o)

CHECKER_SOURCES := Verify/checker.cpp
CHECKER_OBJECTS := $(CHECKER_SOURCES:.cpp=.o)

all: $(SCALER_TARGET) $(CHECKER_TARGET)

$(SCALER_TARGET): $(SCALER_OBJECTS)
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) $(SCALER_OBJECTS) $(OMPLIBS) -o $(SCALER_TARGET)

$(CHECKER_TARGET): $(CHECKER_OBJECTS)
	$(CXX) $(CXXFLAGS) $(CHECKER_OBJECTS) -o $(CHECKER_TARGET)

%.o: %.cpp include/args_parser.h include/serial.h include/simd.h include/openmp.h include/mpi_scaler.h include/cuda_scaler.h
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

%.o: %.cu include/args_parser.h include/serial.h include/simd.h include/openmp.h include/mpi_scaler.h include/cuda_scaler.h
	$(NVCC) $(CUDAFLAGS) -c $< -o $@

clean:
	rm -f $(SCALER_OBJECTS) $(CHECKER_OBJECTS) $(SCALER_TARGET) $(CHECKER_TARGET)

.PHONY: all clean
