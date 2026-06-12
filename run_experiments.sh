#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${ROOT_DIR}/Data"
GEN_DIR="${ROOT_DIR}/Generator"
RESULTS_DIR="${ROOT_DIR}/results"
LOG_DIR="${RESULTS_DIR}/logs"

mkdir -p "${DATA_DIR}" "${LOG_DIR}"

CUDA_AVAILABLE=0
if command -v nvcc >/dev/null 2>&1; then
  CUDA_AVAILABLE=1
fi

datasets=(
  "small:1000000:32:Data/data_1M_32.bin"
  "medium:5000000:64:Data/data_5M_64.bin"
  "large:10000000:128:Data/data_10M_128.bin"
)

modes=("standard" "minmax")
backends=("serial" "simd" "omp" "mpi")
if [[ "${CUDA_AVAILABLE}" -eq 1 ]]; then
  backends+=("cuda")
fi
block_rows_list=(100000 500000)
omp_threads_list=(24)
mpi_procs_list=(24)

run_cmd() {
  local log_file="$1"
  shift
  echo "Running: $*" | tee "${log_file}"
  if /usr/bin/time -p "$@" >>"${log_file}" 2>&1; then
    echo "Status: OK" >>"${log_file}"
    return 0
  fi
  local status=$?
  echo "Status: FAILED (${status})" >>"${log_file}"
  return "${status}"
}

output_name() {
  local size_label="$1"
  local features="$2"
  local algo="$3"
  echo "${DATA_DIR}/scaler_output_${size_label}_${features}_${algo}.bin"
}

generate_data() {
  local name="$1"
  local samples="$2"
  local features="$3"
  local output="$4"

  if [[ -f "${ROOT_DIR}/${output}" ]]; then
    echo "Skipping existing dataset ${output}"
    return
  fi

  python3 "${GEN_DIR}/generate_data.py" \
    --samples "${samples}" \
    --features "${features}" \
    --output "${ROOT_DIR}/${output}" \
    --dtype float64 \
    --seed 42
}

echo "Generating datasets..."
for entry in "${datasets[@]}"; do
  IFS=":" read -r name samples features output <<< "${entry}"
  generate_data "${name}" "${samples}" "${features}" "${output}"
done

echo "Building project..."
make clean
make

echo "Running experiments..."
for entry in "${datasets[@]}"; do
  IFS=":" read -r dataset_name samples features input_path <<< "${entry}"
  input_abs="${ROOT_DIR}/${input_path}"

  for mode in "${modes[@]}"; do
    for backend in "${backends[@]}"; do
        case "${backend}" in
        serial|simd|cuda)
          for block_rows in "${block_rows_list[@]}"; do
            output_file="$(output_name "${dataset_name}" "${features}" "${mode}")"
            log_file="${LOG_DIR}/${dataset_name}_${mode}_${backend}_br${block_rows}.log"
            if [[ "${backend}" == "cuda" ]]; then
              if ! OMP_NUM_THREADS=24 run_cmd "${log_file}" \
                "${ROOT_DIR}/scaler" \
                "${input_abs}" "${output_file}" "${samples}" "${features}" "${mode}" "${backend}" "${block_rows}" --no-output; then
                echo "Continuing after CUDA failure: ${log_file}"
              fi
            else
              run_cmd "${log_file}" \
                "${ROOT_DIR}/scaler" \
                "${input_abs}" "${output_file}" "${samples}" "${features}" "${mode}" "${backend}" "${block_rows}" --no-output
            fi
          done
          ;;
        omp)
          for threads in "${omp_threads_list[@]}"; do
            for block_rows in "${block_rows_list[@]}"; do
              output_file="$(output_name "${dataset_name}" "${features}" "${mode}")"
              log_file="${LOG_DIR}/${dataset_name}_${mode}_${backend}_t${threads}_br${block_rows}.log"
              if ! OMP_NUM_THREADS="${threads}" run_cmd "${log_file}" \
                "${ROOT_DIR}/scaler" \
                "${input_abs}" "${output_file}" "${samples}" "${features}" "${mode}" "${backend}" "${threads}" "${block_rows}" --no-output; then
                echo "Continuing after OpenMP failure: ${log_file}"
              fi
            done
          done
          ;;
        mpi)
          for procs in "${mpi_procs_list[@]}"; do
            for block_rows in "${block_rows_list[@]}"; do
              output_file="$(output_name "${dataset_name}" "${features}" "${mode}")"
              log_file="${LOG_DIR}/${dataset_name}_${mode}_${backend}_p${procs}_br${block_rows}.log"
              if ! run_cmd "${log_file}" \
                mpirun --tag-output --mca io romio321 -np "${procs}" \
                "${ROOT_DIR}/scaler" \
                "${input_abs}" "${output_file}" "${samples}" "${features}" "${mode}" "${backend}" "${block_rows}" --no-output; then
                echo "Continuing after MPI failure: ${log_file}"
              fi
            done
          done
          ;;
      esac
    done
  done
done

echo "All experiments completed."
