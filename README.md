# Parallel Processing Project

## Setup

Create the Python environment in `Generator/` and install the generator dependencies:

```bash
cd Generator
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If you are on `krylov100`, load the CUDA toolchain first:

```bash
module load nvhpc
```

## Build

```bash
make
```

## Run `scaler`

Syntax:

```bash
./scaler input.bin output.bin N D [mode] [backend] [backend_value] [block_rows]
```

Options:

- `mode`: `standard` or `minmax`
- `backend`: `serial`, `simd`, `omp`, `mpi`, or `cuda`
- `backend_value`: optional
  - `omp`: number of threads
  - other backends: leave empty
- `block_rows`: optional batch size in rows
  - common values used in experiments: `100000`, `500000`

Example:

```bash
./scaler Data/data_10M_128.bin Data/output.bin 10000000 128 standard cuda 100000
```

To skip writing the output file during benchmarking, add `--no-output`.

## Generate Python Reference

```bash
python3 reference_scaler.py \
  --input Data/data_10M_128.bin \
  --output Data/reference.bin \
  --samples 10000000 \
  --features 128 \
  --mode standard \
  --dtype float64
```

## Run Checker

```bash
./checker Data/reference.bin Data/output.bin 1e-9
```

## Run Experiments

```bash
./run_experiments.sh
```
