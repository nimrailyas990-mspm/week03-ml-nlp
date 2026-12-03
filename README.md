# Week 03 — Machine Learning, NLP & LLM Foundations

**Agentic AI Systems Engineering (FA26)**

| # | Checklist section | Program |
|---|---|---|
| 1 | Machine learning — text classification | `src/text_classification.py` |
| 2 | NLP — text preprocessing | `src/text_preprocessing.py` |
| 3 | Tokenization | `src/tokenization.py` |
| 4 | Embeddings and semantic similarity | `src/embeddings_similarity.py` |
| 5 | Semantic search | `src/semantic_search.py` |

Dataset: `data/support_messages.csv` (16 student-support messages with labels `account`, `technical`, `finance`, `admission`).

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`sentence-transformers` installs PyTorch, so the install can take several minutes. The first run of the tokenization and embedding programs downloads the models from Hugging Face (`bert-base-uncased`, `gpt2`, `all-MiniLM-L6-v2`), so an internet connection is needed once.

## Run

Run each program from the project root:

```bash
python src/text_classification.py
python src/text_preprocessing.py
python src/tokenization.py
python src/embeddings_similarity.py
python src/semantic_search.py
```

## Explanations

### Training vs inference
**Training** is when the model learns patterns from labelled examples: `fit()` turns texts into features and adjusts the model so it maps those features to the right labels. **Inference** is when the trained model is used on new, unseen text with `predict()`; nothing is learned at that point, it only applies what it learned. We keep a separate test set so accuracy is measured on data the model did not see during training.

### Why text preprocessing is useful
Real text is messy: extra spaces, mixed case and punctuation make "HELP!!!" and "help" look like different words. Cleaning text gives a smaller, consistent vocabulary, so models see the same word the same way and need less data. Preprocessing must be applied the same way at training and inference time. Some modern models (like BERT) do their own normalisation, so heavy cleaning is not always needed.

### Special tokens and subword tokenization
Special tokens are extra tokens a model needs to understand the structure of the input. BERT adds `[CLS]` at the start (used for classification) and `[SEP]` at the end or between sentences; others include `[PAD]` and `[UNK]`. **Subword tokenization** splits rare or long words into known pieces (e.g. `playing` → `play`, `##ing`), so the vocabulary stays small but any word can still be represented. Different tokenizers (BERT vs GPT-2) split text differently, so the same sentence gives a different number of tokens. That matters because LLM limits and costs are counted in tokens.

### Word counts vs semantic embeddings
Word counts (CountVectorizer/TF-IDF) only measure **shared words**: "The exam schedule is published" and "When are the tests announced?" score close to 0 even though they mean nearly the same. **Embeddings** are dense vectors produced by a neural model that capture **meaning**, so sentences with similar meaning get high cosine similarity even with different words, and unrelated sentences score low.

### Interpreting similarity scores
Cosine similarity is between -1 and 1. Scores near 1 mean very similar meaning and scores near 0 mean unrelated. The password pair scores much higher than the password/weather pair. In semantic search, documents are ranked by this score and the highest ones are shown as the most relevant.
