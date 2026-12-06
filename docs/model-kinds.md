# Three kinds of model: dense, looped and mixture of experts

All three start from the same pretrained model, SmolLM2-135M-Instruct. It has 30 layers, and each
layer has two parts: attention (which looks at the other words) and a feed-forward part (which
processes each word on its own). `train.py --arch` picks the kind; `architectures.py` builds it.

## Dense (`--arch dense`)

The model as it comes: 30 different layers, each used once. 134,515,008<!--speed_c1/dense/weights--> weights
([`runs/speed_tests_c1.txt`](../runs/speed_tests_c1.txt)).

## Looped (`--arch loop`)

The same layers are used more than once, so the model computes "deeper" without new weights. This
is the idea behind Universal Transformers [1].

```text
layers 1, 2, ..., 30              as in the dense model
then layers 16, ..., 30 again     the same weights; each extra pass:
                                  new = old + gate x (what the layer would make of old - old)
```

- **Each gate is one learned number that starts at 0.** At the start, the extra passes change
  nothing, so the looped model gives exactly the dense model's answers. Training then decides how
  much each extra pass counts. Starting from the old answers follows the idea of growing a model
  without changing what it does [2, 3].
- **Size and speed:** 134,515,023<!--loop_v2/weights--> weights, the dense model's plus 15 gate numbers, but 45 layer passes
  instead of 30, so each training step takes longer.
- **The generation cache.** When the model writes an answer token by token, each pass keeps its own
  saved keys and values. A test checks that writing step by step gives the same scores as computing
  everything at once (`test_architectures.py`).

### The first looped design, which failed

The first design kept every second layer (15 of 30) and ran that stack twice: the same depth with
81,413,568<!--speed_c1/loop/weights--> weights. But that scrambles what the model knew, because each layer now follows a layer
it was never trained to follow.

- Its loss started at 20.3999<!--loop_v1/loss@1-->, against 1.9316<!--dense_c1/loss@1--> for dense, and was still 0.3457<!--loop_v1/loss@117--> after 117 steps, when
  dense was at 0.0031<!--dense_c1/loss@117--> ([`runs/loop_v1/run.json`](../runs/loop_v1/run.json),
  [`runs/dense_c1/run.json`](../runs/dense_c1/run.json)).
- It learned to write JSON in the right shape, but not to read the message, and scored 0% on all
  three tests.

Bae et al. [4] study how to turn pretrained models into layer-sharing ones without losing much
quality. A quick version with 7 minutes of training lost almost everything, which is why the gated
design replaced it.

## Mixture of experts (`--arch moe`)

In every second layer (15 of 30), the feed-forward part becomes 4 copies, called experts. A small
router picks 2 of them for each word and mixes their outputs with two weights that add up to 1.

- **It starts with the dense model's answers.** The 4 copies start equal, so whichever 2 the router
  picks, the output is the same as the dense model's. This is "sparse upcycling" [5].
- **The router starts random,** so different words go to different experts, and the copies drift
  apart as they train.
- **A load-balancing loss** keeps the experts evenly used [6].
- **Padding is skipped.** In a batch, shorter messages are filled with padding at the end. In the
  fixed code, padding skips the experts and does not count in the balance loss; comparison 1 still
  sent it through.
- **Size and speed:** 253,988,928<!--speed_c1/moe/weights--> weights, and every word runs 2 experts in 15 layers, so each step
  takes longer.

## Speed on the training server

Seconds per training step of 8 messages: the 6-step speed test before comparison 1
([`runs/speed_tests_c1.txt`](../runs/speed_tests_c1.txt)), and the real average over each run (from its
`run.json`):

| Kind | Weights | Speed test | Comparison 1 | Comparison 2 |
|---|---|---|---|---|
| dense | 134,515,008<!--speed_c1/dense/weights--> | 3.39<!--speed_c1/dense/speed--> s | 3.94<!--dense_c1/sec_per_step--> s | 3.66<!--dense_c2/sec_per_step--> s |
| first looped design | 81,413,568<!--speed_c1/loop/weights--> | 4.33<!--speed_c1/loop/speed--> s | 3.70<!--loop_v1/sec_per_step--> s | - |
| gated looped design | 134,515,023<!--loop_v2/weights--> | - | - | 5.69<!--loop_v2/sec_per_step--> s |
| mixture of experts | 253,988,928<!--speed_c1/moe/weights--> | 6.92<!--speed_c1/moe/speed--> s | 7.74<!--moe_c1/sec_per_step--> s | 5.26<!--moe_c2/sec_per_step--> s |

- **A 6-step speed test is only a rough guide.** It read low for dense and the mixture of experts, and
  high for the first looped design. Comparison 2 therefore gives every kind the same minutes with
  `--schedule time` instead of planning steps from a speed test.
- **Comparison 2 runs faster** because of two review fixes: no generation cache during training (all
  kinds), and padding that skips the experts (mixture of experts only).
- **The gated looped model is slower per step than dense,** because it runs 45 layer passes instead of 30.

## References

All checked on arXiv on 6 December 2026.

1. M. Dehghani et al. *Universal Transformers.* 2018. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
2. T. Chen, I. Goodfellow, J. Shlens. *Net2Net: Accelerating Learning via Knowledge Transfer.* 2015.
   [arXiv:1511.05641](https://arxiv.org/abs/1511.05641)
3. C. Wu et al. *LLaMA Pro: Progressive LLaMA with Block Expansion.* 2024.
   [arXiv:2401.02415](https://arxiv.org/abs/2401.02415)
4. S. Bae et al. *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA.* 2024.
   [arXiv:2410.20672](https://arxiv.org/abs/2410.20672)
5. A. Komatsuzaki et al. *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints.* 2022.
   [arXiv:2212.05055](https://arxiv.org/abs/2212.05055)
6. W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with
   Simple and Efficient Sparsity.* 2021. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
