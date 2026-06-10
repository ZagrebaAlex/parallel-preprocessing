#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${ROOT_DIR}/Data"
GEN_DIR="${ROOT_DIR}/Generator"
RESULTS_DIR="${ROOT_DIR}/results"
LOG_DIR="${RESULTS_DIR}/logs"
OUT_DIR="${RESULTS_DIR}/outputs"

mkdir -p "${DATA_DIR}" "${LOG_DIR}" "${OUT_DIR}"

datasets=(
  "small:1000000:32:Data/data_1M_32.bin"
  "medium:5000000:64:Data/data_5M_64.bin"
  "large:10000000:128:Data/data_10M_128.bin"
  "very_large:50000000:128:Data/data_50M_128.bin"
)

modes=("standard" "minmax")
backends=("serial" "simd" "omp" "mpi" "cuda")
block_rows_list=(100000 500000)
omp_threads_list=(1 2 4 8 16)
mpi_procs_list=(1 2 4 8 16)

run_cmd() {
  local log_file="$1"
  shift
  echo "Running: $*" | tee "${log_file}"
  /usr/bin/time -p "$@" >>"${log_file}" 2>&1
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
            output_file="${OUT_DIR}/${dataset_name}_${mode}_${backend}_br${block_rows}.bin"
            log_file="${LOG_DIR}/${dataset_name}_${mode}_${backend}_br${block_rows}.log"
            run_cmd "${log_file}" \
              "${ROOT_DIR}/scaler" \
              "${input_abs}" "${output_file}" "${samples}" "${features}" "${mode}" "${backend}" "${block_rows}"
          done
          ;;
        omp)
          for threads in "${omp_threads_list[@]}"; do
            for block_rows in "${block_rows_list[@]}"; do
              output_file="${OUT_DIR}/${dataset_name}_${mode}_${backend}_t${threads}_br${block_rows}.bin"
              log_file="${LOG_DIR}/${dataset_name}_${mode}_${backend}_t${threads}_br${block_rows}.log"
              OMP_NUM_THREADS="${threads}" run_cmd "${log_file}" \
                "${ROOT_DIR}/scaler" \
                "${input_abs}" "${output_file}" "${samples}" "${features}" "${mode}" "${backend}" "${threads}" "${block_rows}"
            done
          done
          ;;
        mpi)
          for procs in "${mpi_procs_list[@]}"; do
            for block_rows in "${block_rows_list[@]}"; do
              output_file="${OUT_DIR}/${dataset_name}_${mode}_${backend}_p${procs}_br${block_rows}.bin"
              log_file="${LOG_DIR}/${dataset_name}_${mode}_${backend}_p${procs}_br${block_rows}.log"
              run_cmd "${log_file}" \
                mpirun -np "${procs}" \
                "${ROOT_DIR}/scaler" \
                "${input_abs}" "${output_file}" "${samples}" "${features}" "${mode}" "${backend}" "${block_rows}"
            done
          done
          ;;
      esac
    done
  done
done

echo "All experiments completed."
