# GPT-2 Fine-Tuning for SST-2 Sentiment Classification

> A production-style **NLP** pipeline demonstrating **Transfer Learning**, **Transformer** fine-tuning, and reproducible **MLOps** practices on the GLUE benchmark.

---

## Executive Summary

This project delivers an **end-to-end sentiment classification system** built by fine-tuning **OpenAI GPT-2** (124M) on the **Stanford Sentiment Treebank-2 (SST-2)** dataset. It showcases the ability to design a **reproducible data pipeline**, implement **selective layer unfreezing**, run **hyperparameter grid search** with **early stopping**, and evaluate models using **train/validation/test** splits with a **generalization score**. The outcome is a deployable binary classifier (positive/negative) backed by a well-documented, modular codebase suitable for extension to other **NLU** tasks.

---

## Technical Excellence: Core Competencies

| Area | Competencies Demonstrated |
|------|----------------------------|
| **ML & NLP** | **Transfer Learning**, **Fine-Tuning**, **Transformer** (GPT-2), **Tokenization** (tiktoken), **Sequence Padding/Truncation**, **Last-Token Classification** |
| **Data & Pipelines** | **ETL**, **Stratified/Balanced Sampling**, **Train/Validation/Test Splits**, **Custom PyTorch Dataset**, **DataLoader** (batching, shuffle, drop_last) |
| **Training & Optimization** | **AdamW**, **Cross-Entropy Loss**, **Learning Rate Scheduling** (Warmup + Cosine Annealing), **Early Stopping**, **Checkpointing** (best model by validation loss) |
| **Experiment & Reproducibility** | **Grid Search** (layers unfrozen, LR, batch size, weight decay), **Random Seeds**, **Config-Driven Model** (vocab size, context length, dropout), **Metrics** (accuracy, loss, generalization score) |
| **Software & Tooling** | **PyTorch**, **Hugging Face Datasets**, **Pandas**, **Matplotlib** (training curves, label distribution), **Jupyter** (notebooks + report) |

---

## The "Why": Architectural Decisions

| Decision | Rationale |
|----------|-----------|
| **GPT-2 (124M) as backbone** | Strong **language modeling** prior; **context length** (1024) comfortably fits SST-2 sentence lengths (max ~62 tokens). Smaller variant keeps training feasible on single-GPU/Colab while remaining representative of **decoder-only** Transformers. |
| **SST-2 from Hugging Face** | Standard **GLUE** task with clear binary labels; **Hugging Face `datasets`** provides versioned, cached loading and easy conversion to **Pandas**/CSV for local pipelines. |
| **Balanced subsampling (20k/class)** | Original SST-2 train set is class-imbalanced; balanced subsets improve **convergence** and **metric** reliability without discarding all data. |
| **70/15/15 split** | Aligns with common **train/val/test** practice; validation used for **early stopping** and **model selection**, test held out for final **generalization** reporting. |
| **tiktoken + &lt;\|endoftext\|&gt; padding** | **GPT-2 tokenizer** compatibility; padding with token_id 50256 keeps **batch** processing consistent and avoids training on padding positions when using **last-token** logits. |
| **Custom `SentimentDataset`** | Encapsulates **encoding**, **max_length**, **padding**, and **truncation**; single source of truth for sequence length (62) across train/val/test and **reproducibility**. |
| **Selective unfreezing (last N layers + `final_norm` + `out_head`)** | Balances **parameter efficiency** and **adaptation**: only **classification head** and top transformer blocks are trained, reducing **overfitting** and **compute** while still adapting high-level features. |
| **AdamW + weight decay** | Standard choice for **Transformer** fine-tuning; **regularization** via weight decay helps **generalization** on limited supervised data. |
| **Early stopping (patience=3, min_delta)** | Stops when validation loss stops improving to avoid **overfitting** and saves **best checkpoint** by validation loss for final evaluation. |
| **Generalization score (test_acc − 0.5×train-test_gap)** | Single metric for **model selection** that rewards high test accuracy and penalizes **overfitting** (train–test gap). |

---

## Key Features & Implementation

| Feature | Technical Skill Used |
|---------|----------------------|
| Load SST-2 from Hugging Face | **Hugging Face Datasets API**, **GLUE** subset (`nyu-mll/glue`, `sst2`) |
| Balanced train/val subsets | **Stratified sampling**, **Pandas** `.sample()`, fixed **random_state** |
| Deterministic train/val/test split | **Reproducible splits** (70/15/15), **CSV export** for reuse |
| Fixed-length sequences for batching | **Tokenization** (tiktoken), **padding/truncation**, **max_length** alignment across splits |
| Custom dataset and loaders | **PyTorch `Dataset`**, **DataLoader** (batch_size, shuffle, drop_last) |
| GPT-2 backbone + classification head | **Transfer Learning**, **pretrained weights** (TensorFlow→PyTorch), **linear head** (768→2) |
| Last-token classification | **Causal LM** logits `[:, -1, :]` for **sequence-level** label |
| Training loop with validation | **Epoch** loop, **eval_freq** logging, **train/val** loss and accuracy |
| Early stopping and best checkpoint | **Validation-based stopping**, **state_dict** save/restore |
| Hyperparameter grid search | **N** (unfrozen layers), **lr**, **batch_size**, **weight_decay**; **generalization score** ranking |
| Training/accuracy curves | **Matplotlib** plots, **plots/** directory, dual x-axis (epochs / examples seen) |
| Label distribution and EDA | **Pandas** value_counts, **bar charts** (train/val label balance) |

---

## Performance & Scalability

- **Edge cases & robustness**
  - **Variable-length text**: All sequences padded/truncated to dataset **max_length** (62); **context_length** assertion ensures compatibility with GPT-2 (1024).
  - **Class imbalance**: Addressed via **balanced subsampling** and **stratified** validation (400/400); test split kept for unbiased **generalization** estimate.
  - **Empty/mini batches**: **drop_last=True** on train loader for stable **batch** gradients; **num_batches** caps in **calc_loss_loader** / **calc_accuracy_loader** for quick **eval** subsets.

- **Optimization**
  - **Selective unfreezing** reduces trainable parameters and **memory** footprint.
  - **Batch size** (e.g. 32) and **eval_freq**/subset **eval_iter** tuned to trade off **throughput** vs. **evaluation** cost.
  - **Best-model checkpointing** and **early stopping** avoid wasted compute and **overfitting**.

- **Reproducibility & safety**
  - **Random seeds** (`torch.manual_seed`, `random_state` in **Pandas**) for **deterministic** data splits and initialization.
  - **Config-driven** model (**BASE_CONFIG**, **model_configs**) and **CSV** artifacts support **reproducible** runs and **auditing**.

---

## Project Structure

```
├── 项目_主代码.ipynb     # Main pipeline: data → training → evaluation → grid search
├── 图表生成_代码.ipynb   # Visualization: label distribution, loss/accuracy curves
├── 项目报告书.pdf        # Project report (Chinese)
├── README.md             # This file
├── sst2_csv/             # Generated train/validation/test CSV (after running main notebook)
└── plots/                # Training curves and accuracy plots (after grid search)
```

---

## Quick Start

- **Environment**: **Python 3.x** with **PyTorch**, **tensorflow** (for GPT-2 weight loading), **tiktoken**, **datasets**, **pandas**, **matplotlib**, **numpy**. Optional: **CUDA** for GPU.
- **Run**: Execute `项目_主代码.ipynb` top to bottom (dataset download, preprocessing, training, grid search). Use `图表生成_代码.ipynb` for figures.
- **Outputs**: Trained model state, **CSV** splits in `sst2_csv/`, plots in `plots/`, and a **DataFrame** of grid-search results with **generalization score**.

---

## Summary for Recruiters

- **End-to-end ownership**: Data loading → **ETL** → **custom Dataset/DataLoader** → **Transformer** fine-tuning → **evaluation** → **hyperparameter search** → **visualization**.
- **Industry-relevant stack**: **PyTorch**, **Hugging Face**, **Transformers**, **reproducible** configs and **checkpointing**.
- **Rigor**: **Train/val/test** splits, **early stopping**, **generalization-oriented** model selection, and **documented** architectural choices.

