# HierOneRec: Two-Stage Post-Training for Generative Recommendation

HierOneRec implements supervised fine-tuning (SFT) and reinforcement learning (RL)
for short-video recommendation, built on [MiniOneRec](https://github.com/AkaliKong/MiniOneRec).

## Method

<p align="center">
  <a href="https://byerscipt.github.io/HierOneRec/">
    <img src="assets/architecture.svg" alt="HierOneRec Two-Stage Generative Recommendation Architecture" width="440">
  </a>
  <br>
  <sub>
    <a href="https://byerscipt.github.io/HierOneRec/"><strong>Open Interactive Diagram &amp; PyTorch Code Sync ↗</strong></a>
    · Click blocks to expand and jump to source lines
  </sub>
</p>

- **Item indexing.** RQ-Kmeans+ produces hierarchical semantic IDs, using ordinal
  tie-breaking to disambiguate items sharing the same semantic-ID path.
- **SFT.** Continuous SID-Tier features summarize long-term interests. Max-idle
  interval tokens and watch/skip feedback add temporal and behavioral context
  to recent interactions.
- **RL.** Full-DASO guides sampling across the semantic-ID tree. Sibling Relative
  Credit assigns relative credit among actions sharing the same prefix.

**Baseline SFT** uses RQ-VAE indexing and MiniOneRec's three-task SFT recipe;
**Baseline SFT+RL** adds the original GRPO stage.

## Dataset and Evaluation

Experiments use [KuaiRec](https://kuairec.com/) and Qwen2.5-1.5B-Instruct.
The default user-disjoint split contains 5,740 training, 718 validation,
and 718 test users. SFT uses 400,000 training windows. Validation predicts
each validation user's penultimate positive event; testing predicts each test
user's final positive event. Positive events have `watch_ratio > 1`.

Predictions use up to 50 recent positive interactions; SID-Tier summarizes
older positive history. All context precedes the target. Feedback boundaries
are fitted on training users and shared by SFT and RL. Both models use the
same physical samples with their respective semantic-ID indices.

Evaluation uses beam-50 Trie-constrained decoding and collision-corrected
ItemHR/ItemNDCG, accounting for items that share a semantic-ID path.

## Results

SFT results use the released split; RL and ablation results were measured on an earlier split.

### SFT

| Model | ItemHR@10 | ItemNDCG@10 | ItemHR@50 | ItemNDCG@50 |
|---|---:|---:|---:|---:|
| Baseline SFT | 0.0571031 | 0.0296503 | 0.1726414 | 0.0544772 |
| HierOneRec SFT | **0.1016713** | **0.0555257** | **0.2116992** | **0.0793672** |

HierOneRec SFT improves ItemHR@10 by **78.05%** and ItemNDCG@10 by **87.27%**
over Baseline SFT (paired p = 0.000040 and 0.000020, respectively).

### RL

Relative changes against matched SFT controls:

| Comparison | Δ ItemHR@10 | Δ ItemNDCG@10 |
|---|---:|---:|
| Baseline SFT+RL vs Baseline SFT | −1.16% | −0.19% |
| HierOneRec SFT+RL vs HierOneRec SFT | +2.40% | +2.48% |

> **Checkpoint selection protocol:** Following the upstream MiniOneRec RL recipe, Baseline SFT+RL disables intermediate checkpointing (`save_strategy: "no"`) and evaluates the end-of-training checkpoint. HierOneRec SFT+RL runs periodic Beam-50 validation (6 times per epoch) and selects the best validation checkpoint subject to HR regression guards.

### Ablation

**HierOneRec SFT ablation** removes
watch/skip feedback. **HierOneRec SFT+RL ablation** uses Full-DASO without
sibling-credit mixing and serves as a recipe-level control.

| Comparison | Δ ItemHR@10 | Δ ItemNDCG@10 |
|---|---:|---:|
| HierOneRec SFT vs HierOneRec SFT ablation | +9.47% | +8.49% |
| HierOneRec SFT+RL vs HierOneRec SFT+RL ablation | +4.58% | +2.75% |

## How to start

Run commands from the repository root with Python 3.10+:

```bash
pip install -r requirements.txt
```

### Data preparation

Place the KuaiRec `big_matrix`, `user_features_raw`, `kuairec_caption_category`,
and `video_raw_categories_multi` CSV tables under `artifacts/raw/`.
Cleaning creates the item metadata for embedding and text alignment.

```bash
python prepare.py clean --input-dir artifacts/raw --output-dir artifacts/clean --report artifacts/clean/cleaning.json
python prepare.py embed --item-file artifacts/clean/index/KuaiRec.item.json --output artifacts/index/items.npy
python prepare.py index --variant baseline
python prepare.py index --variant hieronerec
python prepare.py sft
```

Item embeddings use Qwen3-Embedding-4B with title–description text and masked
mean pooling. The index commands train RQ-VAE or RQ-Kmeans+; pass `--checkpoint`
to reuse an index-model checkpoint. The final command creates the shared
user split and prepares both SFT datasets.

### Training

The commands below use four GPUs (tested on 4×A800 80GB). SFT keeps a global batch of 256;
HierOneRec RL uses 128 prompt groups per optimizer update.

```bash
torchrun --standalone --nproc_per_node=4 sft.py --config config/baseline_sft.yaml
torchrun --standalone --nproc_per_node=4 sft.py --config config/hieronerec_sft.yaml
python prepare.py rl --variant baseline
python prepare.py rl --variant hieronerec
torchrun --standalone --nproc_per_node=4 rl.py --config config/baseline_rl.yaml
torchrun --standalone --nproc_per_node=4 rl.py --config config/hieronerec_rl.yaml
```

Baseline RL samples its multi-task pool from training rows. HierOneRec RL
selects new and overlapping training-user targets and rebuilds their causal
context. Both use the frozen user partition and SFT validation users.
For a different HierOneRec RL global batch, set `prepare.py rl --alignment`
to the configured number of prompt groups per update.

### Evaluation

```bash
python evaluate.py --variant baseline --checkpoint outputs/baseline_sft/final_checkpoint
python evaluate.py --variant hieronerec --checkpoint outputs/hieronerec_sft/final_checkpoint
python evaluate.py --variant baseline --checkpoint outputs/baseline_rl/final_checkpoint
python evaluate.py --variant hieronerec --checkpoint "$(cat outputs/hieronerec_rl/best_checkpoint.txt)"
```

Evaluation defaults to the test partition and 50 beams. Use `--split valid`
for validation and `--output-dir` to choose the prediction directory.
Training paths can be overridden with `--data-root`, `--model`, and `--output-dir`;
`--check` resolves the data and configuration without training.
Data, checkpoints, and predictions are written to `artifacts/` and `outputs/`
(excluded by `.gitignore`).

## References

- [MiniOneRec: An Open-Source Framework for Scaling Generative Recommendation](https://arxiv.org/abs/2510.24431) — upstream framework and training pipeline; [code](https://github.com/AkaliKong/MiniOneRec).
- [KuaiRec: A Fully-Observed Dataset and Insights for Evaluating Recommender Systems](https://doi.org/10.1145/3511808.3557220) — dataset; [project page](https://kuairec.com/).
- [GPR: Towards a Generative Pre-trained One-Model Paradigm for Large-Scale Advertising Recommendation](https://arxiv.org/abs/2511.10138) — semantic indexing.
- [Coarse-to-Fine Long-term Interest Modeling for Generative Recommendation](https://arxiv.org/abs/2602.05663) (GLASS) — SID-Tier long-history modeling.
- [Beyond Item Order: Temporal Gap Tokenization for Generative Recommendation with Semantic IDs](https://arxiv.org/abs/2607.03918) (ChronoSID) — temporal context.
- [Difficulty-Aware Semantic-ID Optimization for Generative Recommendation](https://arxiv.org/abs/2608.20611) (DASO) — prefix-guided sampling.
- [Spend Search Where It Pays: Value-Guided Structured Sampling and Optimization for Generative Recommendation](https://arxiv.org/abs/2602.10699) (V-STAR) — sibling-relative optimization.
- [Reinforced Preference Optimization for Recommendation](https://arxiv.org/abs/2510.12211) (ReRe) — recommendation-oriented RL.
- [Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation](https://arxiv.org/abs/2605.25330) — collision-corrected evaluation.

<p align="center">
  <img src="video/HierOneRec.gif" alt="HierOneRec demonstration">
</p>
