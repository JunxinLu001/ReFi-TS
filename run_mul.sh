#!/bin/bash
PYTHON=/root/miniconda3/bin/python3.12
SCRIPT=/root/ReFi-TS/main.py
DATA_DIR=/root/ReFi-TS/data/TSB-AD-M
FILE_LIST=/root/ReFi-TS/data/File_List/TSB-AD-M-Eva.csv

OUTPUT_DIR=/root/ReFi-TS/results/mul

PATCH_SIZE=96
NUM_ITERS=100
BATCH_SIZE=512
LR=1e-4
SEED=2027

SCORES_DIR="${OUTPUT_DIR}/Filewise_scores"
mkdir -p "${SCORES_DIR}"

done_count=0
fail_count=0
missing_count=0
idx=0


mapfile -t file_names < <(
    awk -F',' 'NR > 1 {
        gsub(/\r/, "", $1)
        gsub(/^"|"$/, "", $1)
        if ($1 != "") print $1
    }' "${FILE_LIST}"
)

csv_files=()

for filename in "${file_names[@]}"; do
    csv_path="${DATA_DIR}/${filename}"

    if [ -f "${csv_path}" ]; then
        csv_files+=("${csv_path}")
    else
        echo "WARNING: file not found: ${csv_path}" >&2
        missing_count=$((missing_count + 1))
    fi
done

total=${#csv_files[@]}

echo "=========================================="
echo "Dataset directory : ${DATA_DIR}"
echo "File list         : ${FILE_LIST}"
echo "Selected datasets : ${total}"
echo "Missing datasets  : ${missing_count}"
echo "=========================================="

printf '%s\n' "${csv_files[@]}"

echo ""
echo "===== Start processing ====="


for csv_path in "${csv_files[@]}"; do

    filename=$(basename "${csv_path}")
    idx=$((idx + 1))

    out_file="${SCORES_DIR}/${filename}_output.csv"

    if [ -f "${out_file}" ]; then
        echo "[${idx}/${total}] skip (done): ${filename}"
        done_count=$((done_count + 1))
        continue
    fi

    echo "[${idx}/${total}] processing: ${filename}"

    "${PYTHON}" "${SCRIPT}" \
        --data_dir "${DATA_DIR}" \
        --output_dir "${OUTPUT_DIR}" \
        --file_name "${filename}" \
        --num_iters "${NUM_ITERS}" \
        --batch_size "${BATCH_SIZE}" \
        --lr "${LR}" \
        --seed "${SEED}" \
        --lambda_argument 0\
        --use_revin

    if [ $? -eq 0 ]; then
        done_count=$((done_count + 1))
        echo "    done: ${filename}"
    else
        fail_count=$((fail_count + 1))
        echo "    FAILED: ${filename}" >&2
    fi

done

echo ""
echo "=========================================="
echo "All selected files processed"
echo "Total   : ${total}"
echo "Done    : ${done_count}"
echo "Failed  : ${fail_count}"
echo "Missing : ${missing_count}"
echo "=========================================="

echo ""
echo "Running aggregate..."

"${PYTHON}" "$(dirname "${SCRIPT}")/aggregate.py" \
    --output_dir "${OUTPUT_DIR}"