# Recommendation System — Two-Tower Architecture

> **[🚀 Live Demo](#)** · Built by [Matheus Ambrozio](https://github.com/matheus-sinistra)

Fashion recommendation system using a Two-Tower neural architecture (YouTube/TikTok style) — built on the H&M dataset with 1.3M customers and 105K items.

---

## Problem

Recommendation at scale (millions of users, hundreds of thousands of items) requires a two-stage architecture: fast candidate retrieval + precise re-ranking. This project implements the retrieval stage using a Two-Tower model — the architecture used at YouTube, TikTok, Pinterest, and LinkedIn.

## Approach

Progressive complexity — each model improves on the last:

1. **Popularity Baseline** — recommend globally popular items  
2. **Collaborative Filtering** — matrix factorization via SVD  
3. **Content-Based** — TF-IDF on item descriptions  
4. **Two-Tower Neural Network** — separate user/item towers, trained with contrastive loss  

## Results

| Model | NDCG@12 | Training Time | Inference Time |
|---|---|---|---|
| Popularity Baseline | — | <1s | <1ms |
| Collaborative Filtering | — | — | — |
| Content-Based (TF-IDF) | — | — | — |
| Two-Tower (PyTorch) | — | — | — |

*Results populated after training run.*

## Tech Stack

- **Neural Network:** PyTorch (Two-Tower)
- **CF:** scikit-learn (TruncatedSVD)
- **Content-Based:** TF-IDF + cosine similarity
- **Item Embeddings:** sentence-transformers
- **API:** FastAPI
- **UI:** Streamlit

## How to Run

```bash
git clone https://github.com/matheus-sinistra/recsys-two-tower
cd recsys-two-tower
pip install -r requirements.txt

# Download data (requires Kaggle API key)
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -p data/raw/

# Train models
python src/train.py

# Run API
uvicorn api:app --reload

# Run UI
streamlit run app.py
```

## Project Structure

```
recsys-two-tower/
├── data/              # H&M dataset (not committed)
├── src/
│   ├── data_loader.py     # Data loading and splitting
│   ├── models.py          # All 4 model implementations
│   ├── train.py           # Training pipeline
│   ├── evaluation.py      # NDCG@K, Precision@K, Recall@K
│   └── inference.py       # Prediction serving
├── notebooks/
│   ├── 01_eda.ipynb       # Dataset analysis
│   └── 02_modeling.ipynb  # Model experiments
├── api.py             # FastAPI endpoint
├── app.py             # Streamlit demo
└── requirements.txt
```

## Why Two-Tower for Scale

- **Decoupled encoding:** item embeddings precomputed offline — O(1) inference per user
- **ANN retrieval:** dot product search via FAISS — sub-millisecond at 100M items
- **Serving cost:** same architecture used at YouTube (billions of users) and TikTok

## What I Would Do With More Time

- Add re-ranking stage with cross-attention
- Implement session-based recommendations (sequential model)
- Add A/B testing framework with simulated reward signal
- Serve item embeddings via FAISS for ANN retrieval at scale
- Add diversity/serendipity constraints to avoid filter bubbles
