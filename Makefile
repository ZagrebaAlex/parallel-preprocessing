CXX ?= clang++
MPICXX ?= mpicxx
NVCC ?= nvcc

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -pedantic -Iinclude

ifeq ($(UNAME_S),Darwin)
OMPFLAGS ?= -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include
OMPLIBS ?= -L/opt/homebrew/opt/libomp/lib -lomp
else
OMPFLAGS ?= -fopenmp
OMPLIBS ?=
endif

ifeq ($(UNAME_M),x86_64)
SIMDARCHFLAGS ?= -mavx2
else
SIMDARCHFLAGS ?=
endif

CUDAFLAGS ?= --std=c++14 -O2 -Iinclude
CUDA_LIBCUDART ?= $(shell $(NVCC) --print-file-name libcudart.so 2>/dev/null)
CUDA_LIBDIR ?= $(if $(CUDA_LIBCUDART),$(patsubst %/,%,$(dir $(CUDA_LIBCUDART))),/usr/lib/x86_64-linux-gnu)
CUDALIBS ?= -L$(CUDA_LIBDIR) -lcudadevrt -lcudart
MPI_LINK_RAW ?= $(shell $(MPICXX) --showme:link 2>/dev/null || $(MPICXX) -show 2>/dev/null)
MPI_LINK_LIBS ?= $(filter -L% -l%,$(MPI_LINK_RAW))

SCALER_TARGET := scaler
CHECKER_TARGET := checker

SCALER_SOURCES := scaler.cpp args_parser.cpp serial.cpp simd.cpp omp.cpp mpi.cpp
SCALER_OBJECTS := $(SCALER_SOURCES:.cpp=.o) cuda.o

CHECKER_SOURCES := Verify/checker.cpp
CHECKER_OBJECTS := $(CHECKER_SOURCES:.cpp=.o)

all: $(SCALER_TARGET) $(CHECKER_TARGET)

$(SCALER_TARGET): $(SCALER_OBJECTS)
	$(NVCC) -ccbin $(CXX) $(SCALER_OBJECTS) -Xcompiler "$(OMPFLAGS) $(SIMDARCHFLAGS)" $(OMPLIBS) $(MPI_LINK_LIBS) $(CUDALIBS) -o $(SCALER_TARGET)

$(CHECKER_TARGET): $(CHECKER_OBJECTS)
	$(CXX) $(CXXFLAGS) $(CHECKER_OBJECTS) -o $(CHECKER_TARGET)

cuda.o: cuda.cu include/args_parser.h include/serial.h include/simd.h include/openmp.h include/mpi_scaler.h include/cuda_scaler.h
	$(NVCC) $(CUDAFLAGS) -Xcompiler $(OMPFLAGS) -c cuda.cu -o cuda.o

%.o: %.cpp include/args_parser.h include/serial.h include/simd.h include/openmp.h include/mpi_scaler.h include/cuda_scaler.h
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) $(SIMDARCHFLAGS) -c $< -o $@

clean:
	rm -f $(SCALER_OBJECTS) $(CHECKER_OBJECTS) $(SCALER_TARGET) $(CHECKER_TARGET)

.PHONY: all clean
