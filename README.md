# DravidianCodeMix 2026: Multilingual and Code-Mixed Language Understanding

**Hierarchical Hate Speech Detection, Multi-Task Hope Speech Analysis, and Kannada Hate Speech Classification**

[![Competition](https://img.shields.io/badge/CodaBench-DravidianCodeMix%202026-blue)](https://www.codabench.org/competitions/15232/)
[![Research](https://img.shields.io/badge/Research-Multilingual%20NLP-purple)](https://www.codabench.org/competitions/15232/)
[![Languages](https://img.shields.io/badge/Languages-Tamil%20%7C%20Kannada%20%7C%20Code--Mixed-green)](https://www.codabench.org/competitions/15232/)
[![Models](https://img.shields.io/badge/Models-XLM--R%20%7C%20MuRIL%20%7C%20mBERT-orange)](https://huggingface.co/)

## 1. Research Overview

The growing presence of multilingual and code-mixed communication on digital platforms introduces significant challenges for automated natural language understanding. In multilingual communities, users frequently combine regional languages with English, employ non-standard transliteration, and express opinions through culturally dependent linguistic constructions.

These characteristics complicate conventional text classification, particularly in tasks involving hate speech, gender-related language, and expressions of hope.

This repository presents our experimental framework developed for the **DravidianCodeMix 2026 shared-task competition**, hosted on CodaBench.

The study investigates multilingual Transformer-based approaches for three complementary natural language processing problems:

1. Hierarchical gender-aware Tamil hate speech detection.
2. Multi-task hope speech detection.
3. Binary Kannada hate speech detection.

The experimental framework explores pretrained multilingual representations, task-specific classification heads, class-weighted optimization, validation-driven model selection, and ensemble learning.

The central objective is to investigate how multilingual contextual representations and task-specific learning strategies can support reliable classification in Dravidian-language and code-mixed social media text.

## 2. Shared Task Description

### Task 1: Hierarchical Gender-Aware Tamil Hate Speech Detection

This task addresses the identification of hate speech in Tamil text through a hierarchical multi-level classification framework.

Unlike conventional flat classification, the task requires predictions across five hierarchical label levels.

**Methodological approach:**
- Tamil text normalization and preprocessing.
- Multilingual Transformer-based contextual representations.
- Separate classification heads for hierarchical prediction levels.
- Hierarchical loss weighting.
- Label normalization and consistency-aware prediction.
- Comparison of individual models and ensemble strategies.

The hierarchical architecture enables the model to learn task-specific representations while maintaining separate prediction objectives for different levels of the label structure.

### Task 2: Multi-Task Hope Speech Detection

This task investigates hope speech classification through a shared-encoder multi-task learning framework.

Two related prediction targets are considered:

- `tone`
- `hope_type`

A shared multilingual Transformer encoder extracts contextual representations, which are subsequently processed by separate task-specific classification heads.

**Methodological approach:**
- Shared multilingual text representation.
- Task-specific classification layers.
- Configurable loss-weight combinations.
- Joint optimization of both prediction objectives.
- Independent evaluation of each target.
- Ensemble-based prediction analysis.

The multi-task architecture explores whether shared linguistic representations can support related classification objectives while preserving task-specific prediction capabilities.

### Task 3: Binary Kannada Hate Speech Detection

This task focuses on identifying hate speech in Kannada social media text through binary classification.

The prediction categories are:

- `Hate`
- `Not-hate`

**Methodological approach:**
- Kannada text normalization.
- Multilingual Transformer-based contextual encoding.
- Mean pooling for sentence-level representation.
- Binary classification head.
- Class-weighted loss optimization.
- Validation-based decision threshold optimization.
- Individual model and ensemble comparison.

The task investigates the effectiveness of multilingual pretrained representations for binary hate speech identification in a regional language setting.

## 3. Proposed Experimental Framework

The experimental framework follows a task-oriented architecture in which preprocessing, representation learning, optimization, and prediction are configured independently for each classification objective.

### 3.1 Text Preprocessing

The preprocessing pipeline addresses linguistic variability commonly observed in social media text.

The implemented operations include:

- Unicode normalization.
- URL removal.
- HTML tag cleaning.
- Mention and noise removal.
- Repeated-character normalization.
- Punctuation handling.
- Task-specific label normalization.

Preprocessing is designed to reduce irrelevant textual variation while retaining linguistic information necessary for classification.

### 3.2 Multilingual Transformer Representations

The experiments investigate pretrained Transformer architectures with multilingual and regional-language representation capabilities.

| Model | Model Identifier | Experimental Role |
|---|---|---|
| XLM-RoBERTa Base | `xlm-roberta-base` | Multilingual contextual encoding |
| MuRIL Base | `google/muril-base-cased` | Indian-language representation |
| Multilingual BERT | `bert-base-multilingual-cased` | Multilingual contextual encoding |
| Distil Multilingual BERT | `distilbert-base-multilingual-cased` | Lightweight contextual encoding |
| XLM-RoBERTa Large | `xlm-roberta-large` | Higher-capacity alternative |

The default training configuration primarily uses XLM-RoBERTa Base, MuRIL Base, and Multilingual BERT. Additional architectures are available in the model registry.

### 3.3 Task-Specific Classification Architectures

The framework adopts different classification architectures according to the prediction requirements.

| Task | Architecture | Prediction Structure |
|---|---|---|
| Task 1 | Transformer with hierarchical classification heads | Five hierarchical levels |
| Task 2 | Shared Transformer encoder with separate output heads | Tone and hope type |
| Task 3 | Transformer with mean pooling and classification head | Binary classification |

This task-specific design avoids imposing a single classification structure across problems with different output requirements.

### 3.4 Optimization and Training

The experiments use class-weighted cross-entropy to address potential class imbalance and improve learning across underrepresented categories.

The common training configuration is summarized below.

| Hyperparameter | Configuration |
|---|---:|
| Maximum sequence length | 192 |
| Training batch size | 8 |
| Evaluation batch size | 16 |
| Gradient accumulation | 4 |
| Maximum epochs | 5 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Dropout | 0.1 |
| Scheduler | Linear |
| Loss function | Weighted cross-entropy |
| Early stopping patience | 2 |
| Random seed | 42 |

Mixed-precision training is enabled when CUDA is available. Gradient checkpointing, gradient clipping, checkpoint management, and memory optimization are incorporated to support computationally efficient experimentation.

## 4. Ensemble Learning Strategies

In addition to individual Transformer models, the framework investigates ensemble-based classification to combine complementary prediction distributions.

The following strategies are implemented:

1. Hard voting.
2. Uniform soft voting.
3. Rank averaging.
4. Logit averaging.
5. Optimized weighted soft voting.
6. Individual model prediction.

The selection of ensemble configurations is performed using validation predictions.

For binary Kannada hate speech detection, the framework additionally incorporates validation-based decision threshold optimization.

The ensemble strategy is selected according to the task-specific validation performance rather than assuming that a single combination is optimal across all tasks.

## 5. Evaluation Framework

The experimental evaluation considers multiple classification metrics to examine overall performance and class-wise prediction behaviour.

| Metric | Purpose |
|---|---|
| Macro-F1 | Evaluate performance across classes |
| Accuracy | Measure overall classification correctness |
| Precision | Assess positive prediction reliability |
| Recall | Measure identification of relevant instances |
| Confusion Matrix | Examine class-wise prediction patterns |

Additional analysis includes:

- Per-class classification reports.
- Training and validation loss curves.
- Prediction confidence analysis.
- Misclassification analysis.
- Error-pattern investigation.

Macro-F1 is used for model comparison and validation-based model selection.

Final performance should be reported separately for each task using the official competition evaluation results.

## 6. Repository Structure

```text
DravidianCodeMix-2026/
│
├── DravidianCodeMix.ipynb
│
└── README.md
```

| File | Description |
|---|---|
| `DravidianCodeMix.ipynb` | Complete experimental notebook containing preprocessing, model configurations, training, validation, ensemble evaluation, and prediction generation |
| `README.md` | Research overview and project documentation |

## 7. Implementation and Reproducibility

The experimental implementation uses Python and the PyTorch and Hugging Face ecosystems.

### Environment Setup

Create a Python environment:

```bash
conda create -n dravidian_nlp python=3.10
conda activate dravidian_nlp
```

Install the principal dependencies:

```bash
pip install torch transformers numpy pandas scikit-learn matplotlib seaborn optuna
```

The PyTorch installation should be selected according to the available CUDA environment.

### Running the Experiments

Clone the repository:

```bash
git clone https://github.com/rachanabn20/DravidianCodeMix-2026.git
```

Navigate to the project directory:

```bash
cd DravidianCodeMix-2026
```

Launch the notebook:

```bash
jupyter notebook DravidianCodeMix.ipynb
```

Alternatively, the notebook can be executed using Google Colab.

Prepare the competition datasets according to the official task specifications, configure the relevant dataset paths, and execute the notebook cells sequentially.

The implementation generates task-specific predictions and supports the preparation of submission files for the respective classification tasks.

## 8. Research Contributions

The experimental study investigates several important aspects of multilingual and code-mixed text classification.

**Hierarchical Classification:** Investigation of multi-level prediction architectures for gender-aware Tamil hate speech detection.

**Multi-Task Learning:** Exploration of shared contextual representations for simultaneous hope speech tone and type prediction.

**Regional Language Understanding:** Application of multilingual Transformer architectures to Kannada hate speech identification.

**Class-Imbalance Handling:** Investigation of weighted loss optimization for classification tasks with potentially imbalanced label distributions.

**Ensemble Learning:** Comparative evaluation of voting, rank aggregation, logit averaging, and validation-optimized weighted combinations.

**Validation-Driven Model Selection:** Use of validation performance to select model configurations, ensemble strategies, and binary decision thresholds.

Together, these experiments provide a unified framework for investigating different classification paradigms across Dravidian-language social media text.

## 9. Limitations and Future Research Directions

Although multilingual pretrained models provide useful contextual representations, code-mixed language classification remains challenging due to:

- Non-standard transliteration and spelling variation.
- Intra-sentential language switching.
- Cultural and contextual ambiguity.
- Uneven representation of regional languages in pretrained corpora.
- Hierarchical label dependencies.
- Class imbalance and annotation subjectivity.

Future investigations may explore language-specific pretraining, cross-lingual transfer, hierarchical consistency constraints, calibration techniques, and more robust multilingual ensemble architectures.

## 10. Acknowledgements

We acknowledge the organizers of the DravidianCodeMix 2026 competition for providing the shared-task framework and evaluation platform.

We also acknowledge the developers and research communities behind XLM-RoBERTa, MuRIL, Multilingual BERT, PyTorch, and Hugging Face Transformers.

## 11. Official Resources

- **Competition:** https://www.codabench.org/competitions/15232/
- **GitHub Repository:** https://github.com/rachanabn20/DravidianCodeMix-2026

---

**Research Areas:** Dravidian NLP · Code-Mixed Language Processing · Hate Speech Detection · Hope Speech Detection · Hierarchical Classification · Multi-Task Learning · Multilingual Transformers · Ensemble Learning
