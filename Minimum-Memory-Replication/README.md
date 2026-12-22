# The Minimum Memory of Reasoning

**kineteq.ai research • 22 December 2026**

This archive contains the source, raw observations and replication code for the research article. Open the compiled PDF first. The Lean proof development and its audit are included under `lean/`. The models are public downloads with their own licenses. Their weights are not redistributed.

## Related work and the decision audit

Sections 6 and 27 compare the framework with state minimization, successive refinement, risk-controlled eviction and work on preserving or erasing source information. Section 35.2 adds an exploratory decomposition of threshold failures among four allowed actions. The original protocol, raw predictions and Lean sources are unchanged. The new calculations are outside the Lean proof scope.

## Intelligent forgetting

Sections 25 onward add a decision rule for the future value of information, tests on Qwen2.5-1.5B and SmolLM2-1.7B, and an optimal time to forget. Read code/forget/README.md for checkpoint verification, inference, the data dictionary and the scope of exploratory analyses. FORGETTING-PROTOCOL.md is the internal design record. The two weights are new to these studies and the families overlap. All twelve proof modules, 225 declarations including helper results, the reproducible dependency audit and the build log are under lean/.

## Dynamic memory extension

Sections 15 onward add finite-horizon schedules, proofs, three complementary experiments and a policy audit. Read code/dynamic/README.md for exactly pinned checkpoint downloads and new inference commands. The internal design note is DYNAMIC-PROTOCOL.md. All four evaluation checkpoints differ from those in the first study. GPT-2 is reused as a pilot. The protocols share some model families and text patterns. The new experiments test five writes to persistent memory on two structured tasks. The actual KV allocation and the retrospective probability-table costs have different units and decoders.

## Quick reproduction without model weights

Use Python 3.12. The numerical analysis needs NumPy, pandas and matplotlib. The graph solver, independent check and Lean audit driver use only the standard library. Use a working copy because the analysis regenerates derived files.

```sh
sha256sum --check --quiet SHA256SUMS
python -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8
python code/graphs.py
python code/analyze.py
python code/verify_tables.py
python code/contrasts.py
python code/exhibits.py
sha256sum --check protocol-digests.txt
python code/dynamic/analyze.py
python code/dynamic/check.py --raw check
python code/dynamic/check.py --exhaustive
python code/dynamic/nested.py
python code/dynamic/check_nested.py
python code/dynamic/example.py
python code/dynamic/paired.py
python code/dynamic/exhibits.py
sha256sum --check forgetting-digests.txt
python code/forget/analyze.py
python code/forget/audit.py --self-test
python code/forget/audit.py
python code/forget/routing.py
python code/forget/merges.py
python code/forget/waiting.py
python code/forget/audit_options.py
python code/forget/report.py
python code/forget/feasibility.py
cd paper
python figures.py
sh build.sh
```

The article also compiles directly from the supplied tables and figures. Use XeLaTeX with the packages in preamble.tex. The original fonts are Liberation Serif, IBM Plex Sans, Latin Modern Math and Latin Modern Mono. Recheck line breaks after substituting fonts. For verification of the mathematical results, see lean/README.md.

## Run the original single-restart study

The first inference study requires about 2.3 GB of model files plus a working PyTorch installation. Use a dedicated Python 3.12 environment. The run used CPU PyTorch 2.7.1+cpu. To select CPU wheels, install torch first from the PyTorch CPU wheel index and then install requirements.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/fetch.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python code/run.py --threads 5 --out rerun pilot coder
python code/run.py --threads 3 --out rerun gpt instruct base
```

The fetch script needs curl on PATH and checks every weight, tokenizer and architecture file against the SHA-256 in results/MODEL/config.json. The original transfers used the main branch with resolved revisions recorded in the HTTP response. fetch.py pins those revisions. No model hub call is needed after download. In a copy of this tree, move the original results aside and copy the corresponding model subfolders from rerun into results to regenerate the analyses, retaining the dynamic and forget subfolders. The script deliberately stores no validation losses or generated text because it scores two digit logits per suffix. CPU kernels, thread scheduling and floating-point variation can affect very small margins, time, order near cutoffs and exact graph optima. All figures in the article use the archived predictions, not a rerun.

## Files and accounting

* PROTOCOL.md records the internal design before the four transfer checkpoints were scored. Pilot format exploration used Pythia-70M. The note has no third-party timestamp. The extra target flips and the cross-format replay diagnostic are exploratory.
* code/run.py contains the exact prefix/suffix generator, cache interventions, quantizer, fitted transforms and the restart boundary. A row is a lexicographic binary pattern, with the leftmost bit most significant. Layout 0 uses ABCD, then layouts 1–4 use EFGH, IJKL, MNOP, QRST. Query indices 0–3 refer to the four symbols in order, WXYZ for aliases. The repeated inputs are a subset of direct inputs. Never treat all rows, templates or methods as independent observations.
* results/MODEL/predictions.csv contains native and intervention scores per row/question. Calibration has 144 decisions per condition. Held-out layouts have 1,152. The 432 extra uncut scores check cache equivalence on layouts 0 and 1. Column p is the normalized probability of digit 1 versus 0. A tie chooses zero. Correctness labels enter evaluation only. The per-checkpoint fitted bases use calibration probabilities and activations without labels.
* results/MODEL/timing.csv holds elapsed seconds per batch. Pack once for nrows contexts. Restore and answer times are averaged over query styles when there are two. Each answer call processes four questions per context as a batch. Prefix time is repeated across method rows and must not be summed over those rows. Shared bytes include the fixed matrices and mean for each separately loaded codec. Run setup and model weight storage are excluded. Timings include CPU scheduling noise and concurrent jobs. They are not isolated hardware benchmarks.
* Atoms for retained projections contain rank 8, 16 or 32 out of 64 float32 channels. Rates for quant are 4 or 8 packed bits, plus two float32 metadata values per 64-vector. Rates for tail and recon are denominators, so recon4 keeps 25% of positions per head. none discards the prefix but uses the public position. half stores FP16 and restores FP32. native stores FP32. Both uncut and native are controls.
* code/analyze.py records maxima, means, flips, accuracy, decision agreement, forecasts and thresholds. Fractions refer to the FP32 KV payload. Accuracy passes if it loses at most one percentage point. acc_close additionally excludes absolute changes over one point in either direction. both combines the one-sided accuracy floor with MAE at most 0.05. Ranks are tested in increasing order, with 64 denoting full identity. energy is a common PCA-variance heuristic, not a fit to the compressed scores.
* results/analysis/minima.csv and the per-model witness files contain exact table-specific coloring, clique and representative information. Each finite problem fixes layout, task family and question menu. known_b is the worst per-question bit cost with the question given to both parties before encoding. joint includes both renderings. b and br are offline fixed-length bits with free shared lookup tables. These are not direct bounds on peak tensor memory.
* code/verify_tables.py checks the finite joint and individual-format results independently using exact fractions, fixed-order coloring feasibility and a subset dynamic program for covers, and checks actual storage formulas. code/graphs.py includes exhaustive tests on all simple labeled graphs through five vertices.
* results/analysis/replay-transfer.csv evaluates the plain-score assignments on the corresponding native comment responses. It uses the complete finite catalog of previously run cache restarts. This diagnostic does not learn an encoder for new prefixes.
* code/contrasts.py and results/analysis/target-summary.csv give paired effects of flipping a target source bit. They include no tests on repeated inputs because the four questions do not have independent targets there. results/analysis/cases.csv contains all eligible pairs for the example in the article.

The author line is kineteq.ai research. The archive is a research snapshot. No external publication or independent peer review is implied.

## Fresh-process test

After fetching GPT-2, run `python code/process_check.py` from the archive root. This extra check encodes the EFGH alias contexts in shuffled order and exits. A new worker loads the six payloads one at a time, with any required fixed transforms. It evaluates both question styles without reading the order key, previous predictions or prefix. Only the evaluator restores the original order. Compare results/process-check.json against the original record. The numbers quantify agreement on this audit subset.
