# Intelligent forgetting during reasoning

This directory contains the third experiment in The Minimum Memory of Reasoning. Work from a copy of the archive root with Python 3.12. The root design note FORGETTING-PROTOCOL.md was fixed before evaluation. The hashes are an internal record without an external timestamp. The selection protocol and forecasting rule do not use correct answers. The experiment measures how a model responds to cache interventions on a short two-digit task.

## Audit the archived predictions

Run in the root of an extracted copy. The independent tabulation check needs only Python's standard library. The other scripts require NumPy and pandas. The final report also requires matplotlib. See requirements.txt for versions.

```sh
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
```

The main analysis reads the two committed prediction tables, validates their SHA-256 digests, recomputes the forecasts, follows the model's own path, and separately calculates the true path. Ties within 1e-12 share equal weight. Within a decision, rank comparisons omit ties in measured effect and give half credit for a tied prediction. For the optional rule the cutoff is 0.05 on the average under a known demand law. The post hoc margin certificate uses the realized maximum forecast error within a decision. It cannot be used by the deployed policy.

The separate audit_options.py checker enumerates the two-stage plans, then checks the source-pair minima by rational vertex enumeration. The primary independent checker enumerates all cases for both models, all three operations and five policies from plain CSV files. It checks probability ranges, routing, action rankings for selection, mean absolute change, decision flips and terminal accuracy. Passing this test does not certify the model logits. The reproducible plots use the original finite design without inferential error bars.

## Reproduce inference

Use a CPU with at least 10 GiB available RAM or reduce the batch. You will also need curl and about 7 GB for the two snapshots. The scripts use PyTorch without gradients, BF16 and eager attention. The runs used eight CPU threads and a batch of 128. The script assumes access to the listed public snapshots. The original model files are excluded from the archive.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/forget/fetch.py
python code/forget/fetch.py --verify-only
export MALLOC_ARENA_MAX=2
python code/forget/run.py qwen --weights weights --threads 8 --batch 128 --out rerun-forget
python code/forget/run.py smol --weights weights --threads 8 --batch 128 --out rerun-forget
python code/forget/analyze.py --root rerun-forget
python code/forget/audit.py --root rerun-forget
python code/forget/routing.py --root rerun-forget
python code/forget/merges.py --root rerun-forget
python code/forget/waiting.py --root rerun-forget
python code/forget/audit_options.py --root rerun-forget
```

Use a fresh destination for each rerun. To regenerate paper exhibits from new runs, use a separate working copy with the contents of rerun-forget as results/forget. Then run report.py from the archive root as above. The mock switch is solely for development checks and mock output is rejected by the main analysis. CPU kernels, batching and floating-point precision can affect comparisons near ties. Wall time varies with machine and load.

## Data dictionary

Each model folder within results/forget contains the following files.

* config.json records checkpoint, exact revision, file digests, software, payloads and stage times. kept_bytes is the intact per-history KV payload. deleted_bytes is the remaining payload after deletion. Subtract to obtain bytes saved. The uncut check compares an unsplit direct read with a cached direct read at the first address for all 64 histories.
* direct.csv records the 1,280 immediate probabilities per model. Index i is 16 times the layout number plus the four-bit word interpreted most significant bit first. Action a is -1 for an intact cache or 0 through 3 for the zero-based assignment to delete. Index j is the zero-based starting address. For intact actions, att, mass and norm store direct last-position attention, prefill attention and squared KV norm for each candidate block.
* forecasts.csv contains one row per history, priority and candidate block. The two columns direct and walk are predicted weighted absolute effects. Both Delay and Alias use direct. The seal.json hashes were written before scoring the corresponding model's later prompts and checked again at the end. Hashes ensure consistency, without proving external chronology.
* future.csv records matched terminal readouts for Delay, Alias and Walk. The delay readout is also the first walk step. j1 and j2 record the two updated addresses. The column second contains the intermediate probability.

Aggregate files under results/forget include the following.

* summary.csv and choices.csv give policies and per-profile decisions. forecasts-evaluated.csv and risk.csv summarize forecast errors, thresholds and oracle comparisons. pairing.csv, bylayout.csv, leave-one-out.csv and calibration-bins.csv give paired and descriptive summaries. The four priorities share measured branches.
* The routing, source-pair, waiting and leave-one-layout checks are exploratory analyses of these same outputs. In merges.csv, block is one-based for display. Pairs differ solely at the deleted source bit. The complete and partial merging bounds and the signed inequality are checked with exact fractions on the stored floating-point values.
* In waiting.csv each additional revealed address bit costs 0.005 in expected absolute probability units. The first bit identifies the pair of addresses, the second identifies the individual address. The controller can stop early and choose a deletion at any node. This is a decision experiment on a fixed measured table. It involves no additional transformer calls. Oracle columns use all measured future effects. The policy only uses the forecast table. Fees and observation order were chosen for illustration.
* checks.txt is a run log. Figures fforecast and fcal and tables beginning with f in the article are generated by report.py. Lean checks abstract claims independently of all numerical analysis.

## Exploratory failure analysis

The feasibility script checks all observed actions in forecasts-evaluated.csv, reconciles six sets of counts with risk.csv, and writes results/forget/feasibility.csv and paper/tables/feasibility.tex. For an approved deletion that violates 0.05, a selection error means at least one alternative was within the target. Otherwise no deletion in the four-action menu qualified. Feasibility is assessed on the conditional mean before the start is known. This post hoc calculation uses existing observations without changing predictions or treating the profiles as independent trials.
