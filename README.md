# Topic Modeling on 20 Newsgroups

Comparison of three topic-modeling approaches — LSA, PLSA (NMF with KL divergence), and LDA — on four categories of the 20 Newsgroups dataset:
- `rec.autos`
- `rec.motorcycles`
- `rec.sport.baseball`
- `rec.sport.hockey`

## Methods

- **LSA**: TF-IDF (L2-normalized, smoothed IDF) + TruncatedSVD (10 and 15 factors)
- **PLSA**: Raw term counts + NMF with Kullback-Leibler divergence and multiplicative updates
- **LDA**: Raw term counts + Latent Dirichlet Allocation (10 and 15 topics)

## Run

```bash
pip install -r requirements.txt
python topic_models.py

Dataset Note
Uses the 20 Newsgroups dataset (4 categories), fetched automatically via scikit-learn at runtime. No dataset files are stored in this repository.