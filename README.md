# TableCross on MiniCPM

This repository contains the original MiniCPM experiment code for TableCross on HiTab, FeTaQA and ColType. The scripts train a model, generate answers and compute task metrics. This is a code-only release. Supply the pretrained checkpoint and prepared JSON files separately.

## Model

The main setting augments one-based even decoder layers (2, 4, ..., 40) with independent table selective scan branches. Each branch pools the tokens of each cell, scans the grid in forward and reverse row-major and column-major order, aligns and sums the outputs, and broadcasts the resulting features back to the corresponding tokens. Causal attention and the table branch share the normalized input. A learnable scalar per selected layer scales the table update. Training uses answer-only cross-entropy.

| Dataset key | Metric used for comparison | Initial residual scale |
|---|---|---:|
| hitab | Accuracy | 0.001 |
| fetaqa | ROUGE-1 | 0.001 |
| col_type | Precision | 0.01 |

## Environment

Run Bash commands from the repository root on Linux with NVIDIA GPUs supporting BF16. The training launchers use torchrun and DeepSpeed ZeRO-2. The dependency list is a focused extraction from the original environment, not a fully tested lockfile.

```bash
conda create -n torch212 python=3.9 -y
conda activate torch212
# Install the PyTorch 2.1.2 build for your CUDA runtime first.
python -m pip install -r requirements.txt
```

For accelerated scanning, install a compatible mamba-ssm build exposing selective_scan_cuda and mamba_ssm.ops.selective_scan_interface. The default SS2D_BACKEND=auto falls back to the PyTorch reference scan when the extension is unavailable. Use SS2D_BACKEND=cuda to require the extension or SS2D_BACKEND=reference for debugging. The matched FFN wrapper explicitly activates the torch212 Conda environment.

## Local files

Place files at the following paths. The checkpoint must use the MiniCPM-2B-SFT Llama-format conversion with its matching tokenizer and special token IDs. The original launchers expect this directory name.

```text
model/MiniCPM-2B-sft-bf16-llama-format/
    config.json
    tokenizer.model
    tokenizer_config.json
    ... model weights, shard index if applicable, and tokenizer files
data/
    hitab_train_7417.json
    fetaqa_train_7325.json
    col_type_train_628254.json
eval_data/
    hitab_test.json
    fetaqa_test.json
    col_type_test.json
```

Each dataset file is a JSON array. Use the prepared split and task-specific answer format. The input contains a [TAB] marker, with rows separated by [SEP] and fields separated by pipes. An optional rectangular table_array supplies the grid directly. The example below illustrates the structure only.

```json
[
  {
    "instruction": "Answer the question using the table.",
    "question": "What is the value for A?",
    "input_seg": "[TLE] Example [TAB] | Item | Value | [SEP] | A | 12 |",
    "table_array": [["Item", "Value"], ["A", "12"]],
    "output": "12"
  }
]
```

The scripts expect prepared files. Raw dataset conversion, weights, logs and result files are outside this release. ColType samples 20,000 training records by default. The MiniCPM pipeline skips nonrectangular and overlength examples. Report evaluation coverage alongside the metrics.

## Main experiment

Use the following loop to select the paper's parallel even-layer schedule and dataset-specific initialization. The parallel launcher defaults to other schedules and alpha values if these variables are omitted.

```bash
set -e
for dataset in hitab fetaqa col_type; do
    alpha=0.001
    if [[ "$dataset" == col_type ]]; then alpha=0.01; fi
    CUDA_DEVICES=0,1,2,3 PARALLEL_EXPERIMENTS=even SS2D_ALPHA_VALUES="$alpha" \
        bash "src/run_${dataset}_ss2d_parallel_ablation.sh"
done
```

For a command preview, set DRY_RUN=1 in the environment. The test file must be readable even in dry-run mode. A preview does not launch training or check CUDA compatibility.

```bash
DRY_RUN=1 CUDA_DEVICES=0,1 PARALLEL_EXPERIMENTS=even SS2D_ALPHA_VALUES=0.001 \
    bash src/run_hitab_ss2d_parallel_ablation.sh
```

The main launcher uses the GPUs specified by CUDA_DEVICES directly. Without it, the parallel launcher waits for four idle GPUs by default. The default inference worker count is four per GPU for this launcher. Set INFERENCE_WORKERS_PER_GPU=1 to reduce concurrent inference memory use. Keep the effective training batch size consistent when comparing runs.

## Ablations

### Residual initialization and parallel layer selection

```bash
CUDA_DEVICES=0,1,2,3 PARALLEL_EXPERIMENTS=even \
    SS2D_ALPHA_VALUES='0.1 0.01 0.001 0.0001' \
    bash src/run_hitab_ss2d_parallel_ablation.sh

CUDA_DEVICES=0,1,2,3 PARALLEL_EXPERIMENTS='first_half second_half odd even' \
    SS2D_ALPHA_VALUES=0.001 bash src/run_hitab_ss2d_parallel_ablation.sh
```

Replace hitab in the launcher name with fetaqa or col_type as needed. Alpha is learned after initialization. The separate run_hitab_ss2d_parallel_alpha.sh sweeps all-layer parallel injection. The older run_<dataset>_ss2d_alpha.sh wrappers use the embedding setting unless injection is explicitly specified.

### Scan directions

```bash
GPU_CANDIDATES=0,1,2,3 bash src/run_ss2d_direction_ablation.sh
```

This runs row_forward, row_reverse, column_forward, column_reverse, row_bidir and column_bidir on each of the three datasets. This particular wrapper always waits for four idle GPUs, even when CUDA_DEVICES is set. It checks every five seconds. GPU 7 is excluded by default. Set GPU_ALLOW_7=1 to make it eligible.

### Layer count, placement and shared pre-layer injection

```bash
CUDA_DEVICES=0,1,2,3 bash src/run_hitab_ss2d_count_ablation.sh
CUDA_DEVICES=0,1,2,3 bash src/run_hitab_ss2d_placement_ablation.sh
CUDA_DEVICES=0,1,2,3 DATASETS=hitab SS2D_RESIDUAL_INIT=0.001 \
    bash src/run_ss2d_layer_ablation.sh
```

The first two wrappers vary the number and placement of independent parallel branches. The third uses a shared module before the selected decoder layers. It is a separate injection ablation.

### Selective versus input-independent state parameters

```bash
CUDA_DEVICES=0,1,2,3 DATASETS=hitab SS2D_EXPERIMENTS='ss2d ssm' \
    SS2D_INJECTION=attention_parallel_even SS2D_RESIDUAL_INIT=0.001 \
    OUTPUT_ROOT="$PWD/output/hitab_scan_type" bash src/run_ss2d.sh
```

### Attention and parameter-matched controls

```bash
CUDA_DEVICES=0,1,2,3 PREFIX_EXPERIMENTS='baseline prefix_full prefix_rowcol' \
    bash src/run_minicpm_prefix_lm_baselines.sh
CUDA_DEVICES=0,1,2,3 bash src/run_matched_ffn_serial.sh
```

The first command runs causal attention and the two table-only bidirectional masks. The second runs only causal_ffn and rowcol_ffn on MiniCPM. These controls replace the four scans with a cell-wise FFN of width 676 and retain pooling, gating, broadcast and even-layer injection. Each adds 380,897,300 parameters, matching the main MiniCPM setting. Use DATASETS=hitab to run these controls on HiTab alone.

## Results and resuming

The main HiTab run writes to
`output/hitab_ss2d_parallel_layer_ablation/alpha_0p001/even/hitab/ss2d/`.
The per-task result subdirectory is `<dataset>_test/` and contains predictions.json, metrics.json and details.json. Checks use experiment manifests, final weights and evaluation artifacts. Re-running the same command skips completed evaluations and can continue from inference or scoring when the required artifacts are present. Intermediate optimizer-step recovery is not guaranteed. Choose a fresh OUTPUT_ROOT for changed settings.

## Code map

- `circle_rope_hitab/table_ss2d.py` implements selective scans, pooling, broadcast and the matched FFN.
- `circle_rope_hitab/model.py` implements decoder fusion and cached generation.
- `circle_rope_hitab/data.py` and `raster.py` build the token-to-cell mapping.
- `src/sft_minicpm_block_textmeta.py` is the training entry point.
- `src/run_circle_baselines.sh` orchestrates training, inference and scoring.
- `ds_configs/stage2.json` and `eval_scripts/` provide the distributed configuration and task scorers.

Shared modules keep their original names and imports, including TPE_Llama. The supported entry points are those documented above. Optional analysis, plotting and unrelated experiment modes in shared source files are outside this distribution.
