# MemTok on Kaggle

This directory contains Vraj Shah’s two Kaggle experiment rounds. The repository root documents the separate HPC pipeline. The runs use different training and evaluation subsets, so their reported scores should be kept separate.

## Reproduce the experiments

1. Import [MemTok_Kaggle.ipynb](MemTok_Kaggle.ipynb) in a fresh Kaggle notebook with Internet and two T4 GPUs. This is the source notebook. Saved predictions and logs are in the [results archive](results/memtok_v2_report.zip).
2. Keep the project profile, both experiment flags and seeds 0, 1 and 2. Run sections 1–8. Round one downloads [FindingDory 96](https://huggingface.co/datasets/yali30/findingdory-subsampled-96) and [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). It caches features and checkpoints in the Kaggle working directory.
3. In the same kernel, paste [MemTok_Round2_Kaggle.py](MemTok_Round2_Kaggle.py) into one new cell after section 8. Run that cell. It uses the original variables and checkpoints. The default 285-minute budget starts when the cell runs. Budget extra time for the end of the current update and export. The two generative training runs can use separate GPUs.
4. Save the output directories for resuming. The result ZIP contains tables, prediction rows, split information, loss logs and figures. It excludes weights, raw videos and feature tensors.

## Retrieval

The ranker was trained on 3,979 eligible questions from 80 episodes and evaluated on 1,113 questions from 20 other episodes. Questions with negative frame indices or empty goals were excluded. Values below average three seeds. Hit@1 measures whether the best frame matches any goal. Recall@8 uses all distinct relevant frames as the denominator. All goals@8 requires at least one matching frame for every goal, ignoring goal order.

| Method | Tokens per frame | Hit@1 | Recall@8 | All goals@8 |
|---|---:|---:|---:|---:|
| Full spatial grid | 64 | 37.14% | 21.61% | 65.11% |
| Mean pooling | 4 | 37.65% | 20.76% | 66.10% |
| Perceiver | 4 | 36.81% | 20.17% | 64.51% |
| Perceiver with a different video | 4 | 18.21% | 9.77% | 47.02% |
| Perceiver without the learned timestep | 4 | 37.05% | 20.62% | 66.13% |
| Question-conditioned Perceiver | 4 | 42.62% | 23.37% | 72.75% |

The last method needs the question before compression. Its 16-fold reduction refers to retained spatial tokens. It still needs the original features for each new question. The wrong-video test reuses the original Perceiver checkpoint.

[Round one summary](results/rank_summary.csv) · [Round two seeds](results/rank_seeds.csv) · [Paired episode bootstrap](results/rank_paired.csv)

## Generative pilot

Round two uses 1,024 training and 128 validation questions with one seed. The parser expands compact ranges to lists before scoring. Exact match was zero for all three final conditions. Relaxed scores were 14.09% with the correct video, 13.08% with a different video and 12.53% with the blind control. Both 95% paired intervals for the differences included zero. The generative pilot uses a question-independent compressor, separate from the question-conditioned retrieval result.

[Settings](results/settings.json) · [Final results](results/compact_summary.csv) · [Matched first 64](results/matched_first64.csv) · [Paired comparisons](results/compact_paired.csv)

The notebook adapts the MemTok implementation in this repository and the [FindingDory evaluation functions](https://github.com/findingdory-benchmark/findingdory-train/blob/main/findingdory/evaluate_llm_outputs.py). Dataset and benchmark by Yadav et al., [FindingDory](https://arxiv.org/abs/2506.15635).
