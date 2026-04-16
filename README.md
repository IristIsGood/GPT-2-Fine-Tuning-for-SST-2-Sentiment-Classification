# GPT-2 Fine-Tuning for SST-2 Sentiment Classification 🚀
> **Production-Grade NLP Pipeline**: An end-to-end demonstration of **Transfer Learning**, **Transformer Adaptation**, and **MLOps Excellence** using the GLUE Benchmark.

---

## 💎 Technical Excellence & Professional Rigor
This project moves beyond simple model training to demonstrate the skills required for an **NLP/AI Engineer** in a real-world setting.

| Strategic Capability | Professional Implementation |
| :--- | :--- |
| **Data Integrity (ETL)** | Implemented **stratified balanced sampling** (20,000 samples per class) to prevent majority-class bias and ensure robust convergence. |
| **Validation Rigor** | Applied a **70/15/15 split** strategy with deterministic random seeds to ensure experiment reproducibility across environments. |
| **Memory Optimization** | Engineered **Selective Layer Unfreezing**. By freezing the early Transformer blocks and training only the classification head and top $N$ layers, the pipeline achieves faster training with a significantly reduced memory footprint. |
| **Advanced Inference** | Implemented **Last-Token Classification**. Instead of global pooling, the model extracts the final hidden state `[:, -1, :]` to leverage the full contextual representation of the causal transformer. |

---

## 🛠️ The Engineer’s Stack
* **Backbone**: OpenAI GPT-2 (124M Parameters).
* **Benchmark**: Stanford Sentiment Treebank (SST-2) via GLUE.
* **Tokenizer**: `tiktoken` (GPT-2 Byte-Pair Encoding).
* **Deep Learning**: `PyTorch` with `AdamW` optimizer and `Cosine Annealing` LR scheduling.
* **Experiment Tracking**: Custom **Generalization Score** $(Test\_Acc - 0.5 \times |Train\_Acc - Test\_Acc|)$ used for model selection.

---

## 🧠 Architectural Insights & "The Why"
### 1. Handling Variable Length Sequences
Standard NLP tasks suffer from padding noise. This pipeline uses `<|endoftext|>` (Token ID: `50256`) to pad all sequences to a fixed length of **62 tokens** (the dataset maximum), ensuring efficient batching while maintaining full information integrity.

### 2. Selective Adaptation (Parameter Efficiency)
Instead of a full fine-tune, I implemented **Head + Last N-Layer unfreezing**. 
* **Rationale**: The base GPT-2 model already contains high-level syntactic knowledge. Fine-tuning only the later layers adapts the model to the sentiment task without "catastrophic forgetting" of the original language structure.

### 3. Production-Ready Evaluation
The project includes a comprehensive **Hyperparameter Grid Search**:
* **Variables**: Number of unfrozen layers ($N$), Learning Rate ($LR$), Batch Size, and Weight Decay.
* **Safety**: Integrated **Early Stopping** with a patience of 3 epochs to prevent overfitting and save the best checkpoint by validation loss.

---

## 📂 Project Framework
```text
├── 项目_主代码.ipynb       # Core Pipeline: ETL → Training → Grid Search
├── 图表生成_代码.ipynb     # Analytics: Loss curves, Accuracy plots, EDA
├── sst2_csv/               # Versioned Data Splits (Reproducibility)
└── plots/                  # Visual evidence of model convergence
```

---

## 📈 Performance Result
The final model is selected based on the **Generalization Score**, ensuring that the high accuracy observed in training translates to a robust performance in a production environment.

---

## 👤 Developer Profile
**Irist** (GitHub: `IristIsGood`)
* **Education**: Master’s Degree in Computer Engineering.
* **Specialization**: Java-based Software Engineering, Full-Stack Development, and AI Platform Architectures.
* **Focus**: Building scalable, data-driven systems with a focus on Stoic architectural principles and technical precision.
