# Checkpoint Result Interpretation

## Experiment Nodes

| Step | Eval loss | Observation |
| ---: | ---: | --- |
| 0 | 4.3379 | Random initialization. Output is mostly random characters and punctuation. |
| 300 | 2.5939 | The model learns basic character frequency, spaces, short word-like fragments, and line breaks. Text is still mostly incoherent. |
| 3000 | 1.9661 | The model begins to imitate Shakespeare-like surface structure: speaker names, line breaks, short sentence fragments, and local English-like patterns. Semantics remain unstable. |

## Runtime Estimate

- Actual 3000-step runtime on this machine: 85.0 seconds.
- Average runtime per step: 0.0283 seconds.
- Estimated 30000-step runtime: about 14.2 minutes.
- Conclusion: a 30000-step run is likely feasible within 30 minutes on the current CPU setup.

## Key Evidence for Monthly Report

1. Loss decreases clearly from step 0 to step 3000.
2. Generation quality changes visibly across checkpoints.
3. The model learns local character-level statistics before it learns coherent language.
4. The skeleton architecture is sufficient to form a minimal decoder-only GPT training loop.

## Important Controls

- Same corpus: Tiny Shakespeare.
- Same tokenizer: character-level `stoi` / `itos`.
- Same sampling settings across checkpoints.
- Same model instance trained continuously from step 0 to step 3000.

## Limitations

- No validation split yet.
- No perplexity or benchmark metric.
- Character-level tokenization makes long-range semantic quality limited.
- The model is small and trained for a short time.
- Generated text shows style and structure before stable meaning.
