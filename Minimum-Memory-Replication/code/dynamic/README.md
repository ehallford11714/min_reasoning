# Dynamic compression at five reasoning steps

Run all commands from the archive root, the directory containing `DYNAMIC-PROTOCOL.md`. This extension uses a separate set of model keys and results under `results/dynamic/`. The pilot reuses the original GPT-2 checkpoint for an implementation check. The four other checkpoints provide the reported evaluations. Each uses its own layout-zero calibration examples. Model families overlap across experiments.

## Audit the supplied data offline

Use Python 3.12. The independent checker uses only the standard library. It checks tree coverage, packed payload sizes, walk addresses, calibration choices, held-out replay and row-level metrics. It cannot verify the original logits without inference.

```sh
sha256sum --check protocol-digests.txt
python code/dynamic/check.py --raw check
python code/dynamic/check.py
```

To regenerate the derived tables from the supplied branches, use a working copy with the pinned NumPy and pandas versions in `requirements.txt`. Running `python code/dynamic/analyze.py` rewrites the policy and summary files in `results/dynamic/`. Run the checker again afterward. The separate exploratory analysis `python code/dynamic/nested.py` computes the minimum cumulative bits for a decoder reproducing one fixed FP32 probability trace per input with public lookup tables. It writes `nested.csv` and `nested.json`. This calculation omits the memory required to restart model inference.

## Reproduce inference

Use a dedicated environment. The archived runs used Python 3.12.16, CPU PyTorch 2.7.1, eager attention and FP32 model computation. Install the CPU wheel first, then the remaining dependencies. Keep Python assertions enabled.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/dynamic/fetch.py
python code/dynamic/fetch.py --verify-only
```

The download requires curl on PATH and HTTPS access to Hugging Face and its file delivery hosts. The archive excludes the model files. Consult the linked model cards and licenses before use. The 15 files take 2,967,055,212 bytes on disk before filesystem overhead. GPT-2 can reuse the first study's directory, reducing additional downloads to 2,417,594,120 bytes. Allow additional memory for FP32 weights, work tensors and the evaluation tree.

| Key | Checkpoint at the pinned revision | Role |
| --- | --- | --- |
| check | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) | ABCD pilot only |
| distil | [distilbert/distilgpt2](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa) | Evaluation |
| neo | [EleutherAI/gpt-neo-125m](https://huggingface.co/EleutherAI/gpt-neo-125m/tree/21def0189f5705e2521767faed922f1f15e7d7db) | Evaluation |
| smol | [HuggingFaceTB/SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M/tree/1d461723eec654e65efdc40cf49301c89c0c92f4) | Evaluation |
| qbase | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | Evaluation |

`tree.py` pins the repository and commit. The archived `results/dynamic/KEY/config.json` supplies SHA-256 digests for the checkpoint's `config.json`, `tokenizer.json` and `model.safetensors`. The fetcher checks that both sources agree, verifies existing files and installs missing files only after a digest match. A mismatched file stops the run. Inspect it and use a new model directory if needed. No moving-branch fallback is used. Pass keys such as `check distil` to fetch a subset. For an offline installation, place the files under `weights/REPOSITORY_BASENAME/`, preserving capitalization, then run the verification command. Both fetch and experiment accept `--weights DIRECTORY`.

The following commands create a fresh result tree so the reference manifests and observations remain intact. Use an unused directory name for each new run. Thread counts match each model's saved configuration. No network access is needed after model verification.

```sh
set -e
mkdir rerun-dynamic
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1
python code/dynamic/experiment.py --threads 4 --out rerun-dynamic/results/dynamic --pilot check
python code/dynamic/experiment.py --threads 3 --out rerun-dynamic/results/dynamic distil neo smol
python code/dynamic/experiment.py --threads 4 --out rerun-dynamic/results/dynamic qbase
(
    cd rerun-dynamic
    python ../code/dynamic/check.py --raw check
    python ../code/dynamic/analyze.py
    python ../code/dynamic/check.py
    python ../code/dynamic/nested.py
)
```

The experiment's default output path points into the supplied results. Retain the explicit `--out` option for fresh runs. Compare `rerun-dynamic/results/dynamic/bymodel.csv` with `results/dynamic/bymodel.csv`. Small floating-point changes can affect ties, median bins and subsequent walk addresses. Timing is hardware and load dependent.

## Reading the records

* Each `branches.csv` has one row per task, layout, four-bit pattern and distinct nonempty action prefix. Fifteen schedules share 49 prefixes. Expect 1,568 data rows for `check` and 6,272 per evaluation checkpoint. A successful run writes a `complete` marker. The action `F` keeps FP32. Each digit 4, 6 or 8 specifies packed bits per scalar across the entire cache, including previously compressed positions.
* A path has five boundaries at 16, 20, 24, 28 and 32 tokens. Nine schedules have the same sum of length times precision, 720. Each packed 64-vector adds two FP32 metadata scalars. Summing over the five boundaries gives `8 × (720 + 120) = 6,720` bytes for the keys of one KV head in one layer. Multiply by `2 × layers × KV heads` for cumulative committed KV bytes including values. This sum differs from peak committed payload and from process memory. The full counterfactual evaluation holds multiple branches.
* `main` and the chain-only `other` are probabilities of digit 1 normalized over digits 0 and 1. A tie chooses 0. The walk updates the address externally. A trajectory may track the FP32 model exactly and still be wrong. Inspect `mae`, `agree` and `exact` for fidelity, and `correct` and `solved` for task performance. The latter pair measures per-probe and complete-trajectory accuracy, respectively. In summary tables `exact` and `solved` are counts.
* The adaptive policy uses a pre-action cache reconstruction feature. `calbest` selects one fixed schedule from calibration. `oracle` uses the complete held-out reference trace and serves only as a hindsight comparison. The raw logs contain shared branches and repeated batch timings. Do not treat branch rows as independent trials or sum timing columns across examples.
* The four evaluation checkpoints produce 6,912 held-out path records and 34,560 step records, including the three derived arms. Calibration uses ABCD, and evaluation uses EFGH, IJKL and MNOP. These short forced-choice tasks test memory fidelity and task correctness in a restricted setting. They do not establish improvements in free-form reasoning or end-to-end serving efficiency.

## Additional checks and measurements

The following commands use the archived data from the root, without weights.

```sh
python code/dynamic/check.py --exhaustive
python code/dynamic/check_nested.py
python code/dynamic/example.py
python code/dynamic/paired.py
python code/dynamic/exhibits.py
```

The first check evaluates all 20,736 threshold-to-action tables on ABCD for each model and task. They induce 841 behaviors when unreachable nodes are ignored. The second check independently reconstructs all suffix graphs and validates the witnesses of the retrospective minimum. The example script enumerates partitions of five histories. The paired analysis checks a separate model run against the selected action-tree paths, and computes the signed effects of adding a six-bit schedule one write at a time. The last script creates the dynamic exhibits, sensitivity and first-disagreement tables.

The following additional inference pass is required to regenerate live.csv and hybrids.csv. Run it in a fresh copy after the main action-tree study. It uses exactly the batch layout of the original run. From the archive root, with rerun-dynamic/results/dynamic populated as above, run

```sh
(
  cd rerun-dynamic
  python ../code/dynamic/live.py --weights ../weights distil neo smol qbase
  python ../code/dynamic/paired.py
  python ../code/dynamic/check.py --exhaustive
  python ../code/dynamic/check_nested.py
)
```

The live pass fits its controller from the ABCD rows in the branch file. Each history then follows just its chosen action, packing one disjoint payload and discarding the parent before restoring. The hybrid pass runs 0 through 5 consecutive six-bit writes from the start with the remaining writes at FP32. A suffix makes its own decisions. One output slot is a scalar terminal probability, two per chain and one per walk. Attribution columns jump1 through jump5 are signed differences between consecutive write counts. Their sum equals the signed difference between fully compressed and native terminal scores. This analysis, the fixed trace costs, leave-one-checkpoint-out sensitivity and policy enumeration are exploratory. No new rule was selected by the extra analyses.
