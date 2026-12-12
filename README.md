# WaitLess

**English** | [한국어](README.ko.md)

**Stop reasoning LLMs from looping under KV cache eviction: a training-free logit penalty on hesitation tokens.**

Under KV cache eviction, reasoning models often fail to finish: they keep re-checking finished steps with "Wait", "Hmm", ... until they hit the generation limit. We show that almost all of these failures start with a hesitation token, and that subtracting a constant from the logits of 33 hesitation tokens at every decoding step cuts them sharply, with no training, no extra memory and no accuracy loss.

김나연 (na495), 박예림 (pyr27) · Kyung Hee University, ENC Lab

## Key results

DeepSeek-R1-Distill-Qwen-1.5B, 100 MATH-500 problems, generation limit 8,192 tokens. Numbers are counts out of 100. *Non-termination* = the generation hits the limit without finishing.

| Condition  | Non-termination λ=0 → 2 (seed 42) | Non-termination λ=0 → 2 (seed 43) | Accuracy λ=0 → 2 (seed 42) | Generated tokens |
| ---------- | --------------------------------- | --------------------------------- | -------------------------- | ---------------- |
| Full cache | 49 → 23                           | 60 → 25                           | 45 → 54                    | −32%             |
| H2O 128    | 79 → 44                           | 81 → 48                           | 20 → 30                    | −23%             |
| H2O 256    | 79 → 38                           | 78 → 37                           | 30 → 41                    | −25%             |
| H2O 512    | 73 → 31                           | 73 → 26                           | 31 → 43                    | −31%             |
| Random 128 | 81 → 58                           | 77 → 59                           | 29 → 29                    | −16%             |
| Random 256 | 65 → 33                           | 65 → 29                           | 33 → 45                    | −26%             |
| Random 512 | 65 → 17                           | 61 → 24                           | 42 → 55                    | −39%             |

- **Eviction increases non-termination**: 49 (full cache) → 65–81 under eviction (paired McNemar, p ≤ 0.001).
- **The penalty reduces it everywhere**: with λ=2, non-termination drops in all 7 conditions for both seeds (seed 42 p ≤ 0.0012, seed 43 p < 0.0001), and accuracy never drops.
- **It does not depend on the eviction method**: it also works with Random eviction, which computes no attention scores.

## What we found

1. **Cause.** 98–100% of non-terminating generations under eviction (442 cases) start with a hesitation token that re-opens a finished step. Only 3 collapse into repetition from the start.
2. **Why a small penalty is enough.** At these points the hesitation token leads the best non-hesitation token by only 1.00–1.88 logits (median), but leads `</think>` by 19–22. A penalty of λ=2 flips the top choice in 50–74% of entries without forcing the model to stop thinking.
3. **It must be hesitation tokens.** The same λ=2 on 33 frequency-matched function words does not reduce non-termination (full 49 → 57, H2O 128 79 → 82).
4. **Strength.** The effect starts at λ=1–2 and saturates at λ=4–8. Banning the 33 tokens outright (λ=∞) is identical to λ=16.
5. **Adaptive penalties (preliminary).** Rules that lower hesitation probability regardless of rank match or beat fixed λ=2; rules that act only when hesitation is ranked first, or only on low-probability hesitation, are weaker (table below). A linear schedule λ = min(0.25k, 8), where k is the number of hesitation tokens so far, reduces non-termination vs. fixed λ=2 on 300 problems (full 72 → 58, p = 0.043; H2O 128 130 → 104, p = 0.0005) with the same number of correct answers (160 → 161, 92 → 102).
6. **What remains.** After the penalty, the remaining failures are mostly *answer-stage* loops: the model closes `</think>` but keeps repeating its answer. Stopping at the first completed `\boxed{}` would cut Random 128 (λ=2) from 58 to 25 non-terminations (simulation on existing generations).

| Rule (seed 42)                                   | Full: non-term. / acc. | H2O 128: non-term. / acc. |
| ------------------------------------------------ | ---------------------- | ------------------------- |
| λ=0                                              | 49 / 45                | 79 / 20                   |
| Fixed λ=2                                        | 23 / 54                | 44 / 30                   |
| Fixed λ=4                                        | 15 / 47                | 32 / 32                   |
| Linear schedule (A)                              | 17 / 55                | 36 / 34                   |
| Probability rule: cap hesitation prob. at 0.1 (C) | 20 / 52                | 36 / 32                   |
| Only when hesitation is ranked first (B)         | 26 / 53                | 52 / 25                   |
| Remove only low-probability hesitation (D)       | 39 / 50                | 75 / 15                   |

## Method

Let H be the 33 token ids of 17 hesitation words (with and without a leading space): Wait, Maybe, Hmm, Actually, Alternatively, Perhaps, But, Suppose, Or, Oh, Hold, perhaps, maybe, actually, hold, wait, check. Right before sampling, at every decoding step:

```
z'_t(v) = z_t(v) − λ · 1[v ∈ H]        # logits[PENALTY_IDS] -= λ
```

The word list was chosen from a different model (R1-Distill-Qwen-7B) by comparing word frequencies of finished vs. non-terminating generations, so it was not tuned on the evaluation data.

## Setup

| Item           | Value                                                                                         |
| -------------- | --------------------------------------------------------------------------------------------- |
| Model          | DeepSeek-R1-Distill-Qwen-1.5B (bf16, eager attention)                                         |
| Data           | 100 MATH-500 problems (fixed `unique_id` list); 100 new problems for replication             |
| Decoding       | temperature 0.6, top-p 0.95, per-problem seed 42×1000+i (seed 43 for replication), limit 8,192 |
| Eviction       | prompt and the most recent 64 generated tokens are never evicted; the budget applies to generated tokens |
| Methods        | Full cache, H2O (accumulated attention), Random; budgets 128 / 256 / 512                     |
| Grading        | last `\boxed{}` scored with Math-Verify; no answer = wrong                                    |
| Statistics     | paired comparisons on the same problems; one-sided exact McNemar test                         |

## Repository structure

```
waitless-kv/
├── analysis/       analysis scripts (read result files only)
├── experiments/
│   ├── core/       generation engine with eviction and penalty (code_hash 51bd4ac1d8)
│   ├── replay/     logit replay for the margin analysis
│   ├── slurm/      cluster submission scripts
│   └── chain.sh    resubmits long jobs across the 4-hour limit
├── results/        summary results (h1–h6, A–D adaptive rules, answer_cut, configs)
├── figures/
└── docs/
    └── hypotheses.md   full results per hypothesis (Korean)
```

## Reproduce

1. Environment: Python 3.10, torch 2.5.1+cu121, transformers 4.53.3, math-verify, KVPress.
2. Generate one condition at a time, e.g. `run_nonterm.py --tasks 42:h2o:128 --penalty_lambda 2`. Adaptive rules use `experiments/core/run_schedule.py` with `SCHEDULE=linear|margin|prob|lowprob`.
3. Analyze with the scripts in `analysis/` (they only read result files).

Default paths point to our research server; override them with arguments or environment variables.

## Limitations

One 1.5B model and one benchmark. Full-cache accuracy (45%) is below the published number because we sample once per problem with an 8,192-token limit (see the appendix of `docs/hypotheses.md`). We did not measure on-device memory or latency; the compute saving shown here is the 16–39% drop in generated tokens. Adaptive rules other than the linear schedule use one seed.

## Related work

| Paper | Relation |
| ----- | -------- |
| Quantized Reasoning Models Think They Need to Think Longer (arXiv 2606.00206) | Logit penalty on overthinking words under quantization; we study KV cache eviction and analyze the failure types |
| Fewer Tokens, Smaller Cache: ReCo (arXiv 2608.04771) | Uses a separate 30M reward estimator to drive cache compression, a reflection-token penalty and early stopping; ours uses one constant and no extra model |
| Spend Bytes on Breadth (arXiv 2610.05685) | Reports that eviction derails reasoning and raises "wait" frequency; no decoding-time intervention |
| NoWait (arXiv 2506.08343) | Hard-banning thinking tokens; reports accuracy drops on distilled models |
| Suppression of Self-Affirmation Reflections (arXiv 2506.12353) | Removes low-probability "Wait"; our rule D tests this direction under eviction |
| Hold Onto That Thought (arXiv 2512.12008) | Benchmarks KV compression on reasoning; motivates H2O as the representative score-based method |