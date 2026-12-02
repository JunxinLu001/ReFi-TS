# ReFi-TS

**Temporal Relational Fingerprint-Guided Normality Learning for Time-Series Anomaly Detection**

## Abstract

Effective time series anomaly detection (TSAD) relies on learning discriminative temporal representations that capture the underlying regularities of normal behaviors. However, existing representation-based methods predominantly rely on implicit feature similarities, which may fail to preserve contextual statistical relationships and intrinsic temporal structures. This obscures subtle anomaly patterns and hinders the characterization of heterogeneous normal behaviors. To address these limitations, we propose ReFi-TS, a novel method that integrates explicit temporal relational statistical semantics into deep representation learning for TSAD. Specifically, ReFi-TS constructs a five-dimensional Temporal Relational Fingerprint (ReFi) to characterize contextual statistical variations and intrinsic temporal structures for each patch. A bidirectional cross-view alignment mechanism is introduced to preserve these statistical semantics in deep patch representations. Furthermore, a ReFi-guided Comparator establishes correspondence between deep patch representations and statistical normal modes, while soft mode-conditional hypersphere learning constrains mode-specific representation distributions. During inference, ReFi-TS derives complementary anomaly evidence from deep representation discrepancy, global ReFi rarity, and local ReFi disaffinity, which is integrated through a two-stage fusion strategy. Extensive experiments on TSB-AD-U and TSB-AD-M demonstrate that ReFi-TS achieves the best performance across all evaluation metrics, improving VUS-PR over the strongest baselines by 7% and 3%, respectively, with only approximately 0.4M trainable parameters. Code is available at https://github.com/JunxinLu001/ReFi-TS.

## Framework Overview

[![ReFi-TS training framework with patch augmentation, fingerprint extraction, bidirectional alignment, and mode-conditioned hyperspheres](assets/refi-ts-framework.png)](assets/refi-ts-framework.png)

## Inference Pipeline

[![ReFi-TS inference pipeline combining deep representation discrepancy, global ReFi rarity, and local ReFi disaffinity into point-wise anomaly scores](assets/refi-ts-inference.png)](assets/refi-ts-inference.png)

## Installation

From the repository root, create a Python environment and install the dependencies. Python 3.12 matches the interpreter version used by the batch scripts.

```bash
conda create -n refi-ts python=3.12 -y
conda activate refi-ts
python -m pip install torch numpy pandas scipy scikit-learn statsmodels tqdm
```

The code uses CUDA when available and falls back to CPU.

## Dataset

Download and extract the [TSB-AD benchmark](https://github.com/TheDatumOrg/TSB-AD). Place the univariate CSVs directly in `data/TSB-AD-U/` and the multivariate CSVs in `data/TSB-AD-M/`.

Keep the original filenames. The loader reads the training prefix length from the integer after `_tr_`, and evaluation uses the second underscore-delimited field as the series category. In each CSV, the last column contains binary anomaly labels, and the preceding columns contain numeric observations.

## Quick Start

Run the commands from the repository root. Replace `FILENAME.csv` with the basename of a CSV in the corresponding data directory.

```bash
# Univariate
python main.py --data_dir data/TSB-AD-U --file_name FILENAME.csv \
  --output_dir results/uni --num_iters 100 --lambda_argument 0 --use_revin

# Multivariate
python main.py --data_dir data/TSB-AD-M --file_name FILENAME.csv \
  --output_dir results/mul --num_iters 100 --lambda_argument 0 --use_revin
```

These commands use the training settings in the batch scripts. To see all options and CLI defaults, run `python main.py --help`.

## Batch Evaluation

1. Copy `TSB-AD-U-Eva.csv` and `TSB-AD-M-Eva.csv` from the benchmark's evaluation file lists into `data/File_List/`.
2. In `run_un.sh` and `run_mul.sh`, update `PYTHON`, `SCRIPT`, `DATA_DIR`, `FILE_LIST`, and `OUTPUT_DIR` for your machine.
3. Run the script for the benchmark split you want. The scripts use `mapfile`, which requires Bash 4 or later.

```bash
bash run_un.sh
bash run_mul.sh
```

Each script processes the filenames in its evaluation list, skips files with existing score CSVs, and aggregates the metrics. Use a fresh output directory for a different experiment configuration so scores from previous runs do not affect which files are skipped. Run the scripts sequentially when they share a working directory, since training writes `best_trained_model.pth` there.

## Results

With `--output_dir` set, each run writes:

| Output | Contents |
| --- | --- |
| `Filewise_scores/<filename>_output.csv` | Point-level anomaly scores and labels across the full series, including the training prefix. |
| `summary_metrics.csv` | Per-file AUC-ROC, AUC-PR, VUS-PR, VUS-ROC, BestF1, and RangeF1, with parameter counts and inference times. |
| `categorical_metrics.csv` | Mean metrics by dataset category, produced by the batch aggregation step. |

To aggregate results from individual runs, use:

```bash
python aggregate.py --output_dir results/uni
```

## Project Structure

| Path | Purpose |
| --- | --- |
| `main.py` | Training, scoring, and evaluation entry point |
| `model.py`, `train.py` | Patch encoder and training loop |
| `utils/refi.py` | ReFi descriptors and global and local scoring |
| `utils/`, `affiliation/` | Data preparation, score processing, and evaluation utilities |
| `run_un.sh`, `run_mul.sh` | Benchmark batch runners |
| `aggregate.py`, `check_mul_results.py` | Result aggregation and multivariate output checks |
| `evidence.py`, `aggregate_evidence.py` | Utilities for anomaly evidence analysis |

## Citation

If you use ReFi-TS in your research, please cite the manuscript.

```bibtex
@misc{lu2026temporalrelationalfingerprintguidednormality,
      title={Temporal Relational Fingerprint-Guided Normality Learning for Time-Series Anomaly Detection}, 
      author={Junxin Lu and Siyan Zhu and Xingjian Tian and Zhijun Fang and Shiliang Sun and Dan Zeng},
      year={2026},
      eprint={2611.40311},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.40311}, 
}
```

## Acknowledgements

ReFi-TS builds on the [PaAno implementation](https://github.com/jinnnju/PaAno) and uses the [TSB-AD benchmark](https://github.com/TheDatumOrg/TSB-AD).

## License

This project is distributed under the [MIT License](LICENSE).
