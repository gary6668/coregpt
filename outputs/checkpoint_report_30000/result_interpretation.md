# Checkpoint Result Interpretation

## Experiment Nodes

| Step | Eval loss | Observation |
| ---: | ---: | --- |
| 0 | 4.3379 | Random initialization. Output is mostly random characters, punctuation, and unstable capitalization. |
| 300 | 2.5939 | The model learns character frequency, spaces, line breaks, and short word-like fragments. Text is still mostly incoherent. |
| 3000 | 1.9661 | The model begins to imitate Shakespeare-like surface structure: speaker names, short sentence fragments, and dialogue-style line breaks. |
| 30000 | 1.4338 | The model generates much more stable play-like structure, including plausible speaker names and multi-line dialogue. Local syntax improves, but semantic consistency is still limited. |

## Runtime

- Actual 30000-step runtime on this machine: 852.6 seconds.
- Actual runtime in minutes: 14.2 minutes.
- Average runtime per step: 0.0284 seconds.
- Conclusion: the 30000-step run is feasible within a 30-minute monthly-report workflow.

## Key Evidence for Monthly Report

1. Loss decreases from 4.3379 to 1.4338 across the four checkpoints.
2. Generated samples move from random characters to recognizable dramatic dialogue structure.
3. The biggest qualitative change happens between step 300 and step 3000, where line breaks and speaker-like formatting emerge.
4. By step 30000, the model has learned surface style better than meaning: names and sentence rhythm improve, while long-range semantics remain unreliable.

## Important Controls

- Same corpus: Tiny Shakespeare.
- Same tokenizer: character-level `stoi` / `itos`.
- Same model instance trained continuously from step 0 to step 30000.
- Same context and sampling settings across checkpoints.

## Limitations

- No validation split yet, so the report should call this training-loss and qualitative-generation analysis.
- No perplexity or external benchmark.
- Character-level modeling learns spelling and style slowly compared with subword tokenization.
- The model is intentionally small and lacks dropout or advanced training schedules.
- Generation quality should be described as surface-form improvement, not semantic understanding.
