# Hugging Face and NLP Basics

Hands-on exploration of core NLP concepts using Hugging Face Transformers, Sentence Transformers, and scikit-learn — covering tokenization, semantic search, text classification, and multilingual embeddings.

---

## Concepts Covered

### Common NLP Tasks
- Text classification, Named Entity Recognition (NER), question answering, summarisation, and embeddings

### Tokenization
- Word-level vs subword tokenization (BPE, WordPiece, SentencePiece)
- Special tokens, attention masks, max length, and truncation behavior

### Transformer Architecture
- Self-attention mechanism
- Encoder vs Decoder vs Encoder-Decoder architectures
- Where BERT (encoder), GPT (decoder), and T5 (encoder-decoder) fit

### Embeddings
- What a vector represents in NLP
- Cosine similarity and normalisation
- Sentence-level embeddings using `sentence-transformers`

### Hugging Face Ecosystem
- Hugging Face Hub, `transformers`, `datasets`, `tokenizers` libraries
- Model cards and licences
- `pipeline()` vs `AutoTokenizer` + `AutoModel` usage
- CPU vs GPU inference, batching

### PyTorch Basics
- Tensors, `device` management, `torch.no_grad()`

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-score
- Classification reports and model comparison

---

## Tasks Performed

### Task 1 — Tokenizer Comparison
Compare how BERT, GPT-2, and T5 tokenizers handle the same input text differently.

- Load `bert-base-uncased` (WordPiece), `gpt2` (BPE), and `t5-small` (SentencePiece) tokenizers using `AutoTokenizer`
- Tokenize identical sentences and compare token outputs, token counts, and subword markers (`##`, `Ġ`, `▁`)
- Compare special tokens (`[CLS]`, `[SEP]`, `<|endoftext|>`, `</s>`)
- Analyze token IDs and truncation behavior across all three models

**Key Finding**: The same sentence produces different token counts and subword splits depending on the tokenizer — BERT lowercases everything, GPT-2 uses `Ġ` for whitespace, and T5 uses `▁` as a word-start marker.

### Task 2 — Semantic Search Engine
Build a cosine-similarity-based document retrieval system using sentence embeddings.

- Load the `all-MiniLM-L6-v2` sentence embedding model (384-dimensional vectors)
- Encode a document corpus and 20 user queries into dense embeddings
- Rank documents by cosine similarity for each query
- Demonstrate that semantic search finds relevant documents without exact keyword matching

**Key Finding**: The query "How can I build AI systems?" correctly matched "Artificial intelligence enables machines to perform intelligent tasks" (similarity: 0.51) over unrelated documents.

### Task 3 — SMS Spam Classification & Model Comparison
Train and benchmark three ML classifiers on the SMS Spam Collection dataset.

- Load the SMS Spam Collection dataset (5,572 messages: 4,825 ham / 747 spam)
- Convert text to numerical features using TF-IDF vectorization (5,000 features)
- Train Logistic Regression, Decision Tree, and Random Forest classifiers
- Evaluate and compare: accuracy, precision, recall, F1-score, training time, prediction speed, and model file size

**Results**:

| Model               | Accuracy | Training Time | Prediction Speed | Model Size |
|---------------------|----------|---------------|------------------|------------|
| Logistic Regression | 97.04%   | 0.03s         | 0.001 ms/SMS     | 40 KB      |
| Decision Tree       | 96.23%   | 0.33s         | 0.002 ms/SMS     | 86 KB      |
| Random Forest       | 97.67%   | 0.37s         | 0.067 ms/SMS     | 7,847 KB   |

**Key Finding**: Logistic Regression offers the best trade-off — near-top accuracy (97.04%) with the fastest training, fastest prediction, and smallest model size (40 KB).

### Task 4 — Multilingual Embeddings
Explore cross-language semantic similarity using a multilingual sentence transformer.

- Load `paraphrase-multilingual-MiniLM-L12-v2` model
- Encode sentences in English, Hindi (हिन्दी), and Marathi (मराठी)
- Compute pairwise cosine similarity across all language pairs
- Demonstrate that semantically similar sentences in different languages produce high similarity scores

**Key Finding**: "I am happy today." and "मैं आज खुश हूँ।" (Hindi translation) produce high cosine similarity, showing the model captures meaning across languages.

---

## Project Structure

```
├── Module 4/
│   ├── task1_tokenizer_comparison.ipynb    # BERT vs GPT-2 vs T5 tokenizer analysis
│   ├── task2_semantic_search.ipynb         # Semantic search with sentence embeddings
│   └── task3_model_comparison/
│       ├── model_comparison.ipynb          # Spam classifier training & evaluation
│       └── Data/
│           └── SMSSpamCollection           # SMS Spam Collection dataset
├── task4_multilingual_embeddings/
│   └── main.py                             # Multilingual embedding comparison
├── .gitignore
└── README.md
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.13 | Core language |
| Hugging Face Transformers | Tokenizer loading and comparison |
| Sentence Transformers | Sentence embedding generation |
| scikit-learn | TF-IDF, ML classifiers, cosine similarity, evaluation |
| pandas | Data manipulation and analysis |
| Jupyter Notebook | Interactive exploration |

## Dataset

**SMS Spam Collection** — A public dataset of 5,572 SMS messages labeled as `ham` (legitimate) or `spam`.

- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Split**: 80% training (4,457) / 20% testing (1,115)
- **Class distribution**: 4,825 ham / 747 spam

## Setup and Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/huggingface-nlp-basics.git
cd huggingface-nlp-basics

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS / Linux)
source .venv/bin/activate

# Install dependencies
pip install transformers sentence-transformers scikit-learn pandas jupyter
```

## How to Run

```bash
# Tasks 1–3 (Jupyter Notebooks)
jupyter notebook

# Task 4 (Python script)
python task4_multilingual_embeddings/main.py
```

> **Note**: First run downloads pretrained models from Hugging Face Hub. Internet connection required.

## License

This project is for educational purposes.
