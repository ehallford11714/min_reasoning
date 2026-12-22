# The Minimum Memory of Reasoning

kineteq.ai research, 22 December 2026. Preprint, Lean proofs, and replication archive.

Paper: [Minimum-Memory-of-Reasoning.pdf](Minimum-Memory-of-Reasoning.pdf)

## Takeaways

The paper asks which facts a model can discard before it knows the next question. Memory cost depends on the contract: a known query, a message formed before the query, or an online state that keeps updating.

- For a fixed message, two histories conflict when some shared question forces answers more than \(2\varepsilon\) apart. The minimum number of symbols is the chromatic number of that conflict graph.
- Online execution can need more state than a static code. Feasible schedules over time are layered covers; independently cheap cuts can be incompatible.
- With uncertain future requests, a deletion is valued by its expected change to later answers. The proofs give a storage-price threshold, a sharp forecast-regret bound, the minimum loss from merging two histories, and a rule for when waiting for a clue is worth its price.
- Eight-bit cache storage changed **32 of 4,608** decisions. Putting higher precision first reduced mean probability error by **61.4%** versus putting it last, at equal cumulative storage.
- A label-free deletion rule on Qwen2.5-1.5B and SmolLM2-1.7B used **21.05%** less persistent cache and reduced probability distortion versus random deletion in all six model–task comparisons. Accuracy still fell versus intact inference in all six.
- Immediate probes ranked delayed-retrieval choices usefully, then failed often when answers determined the next question: **297 of 463** approved deletions exceeded a 0.05 distortion threshold.

Lean 4 checks the finite mathematical results. It does not certify transformer accuracy, peak memory, or latency.

## Layout

| Path | Contents |
| --- | --- |
| `Minimum-Memory-Lean/` | Twelve Lean modules and the axiom audit |
| `Minimum-Memory-Replication/` | Paper source, code, logs, and figures |
| `*.zip` | Original Lean and replication archives |

See the nested READMEs for rebuild and reproduction commands. Model weights are not included.
