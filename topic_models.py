"""Topic modeling on 4 categories of 20 Newsgroups: LSA, PLSA (NMF-KL), and LDA."""

import re

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import LatentDirichletAllocation, NMF, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

nltk.download("stopwords", quiet=True)

CATEGORIES = [
    "rec.autos",
    "rec.motorcycles",
    "rec.sport.baseball",
    "rec.sport.hockey",
]
STEMER = PorterStemmer()
STOP = set(stopwords.words("english"))


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = [t for t in text.split() if t not in STOP]
    tokens = [STEMER.stem(t) for t in tokens if len(t) >= 2]
    return " ".join(tokens)


def show_top_words(components, feature_names, n_words=10, title=""):
    print(f"\n{title}")
    print("=" * 60)
    for i, comp in enumerate(components):
        probs = np.abs(comp) / (np.abs(comp).sum() + 1e-12)
        top_idx = np.argsort(probs)[-n_words:][::-1]
        words = [(feature_names[idx], probs[idx]) for idx in top_idx]
        print(f"\nFactor/Topic {i + 1}:")
        print("  " + ", ".join(f"{w} ({p:.3f})" for w, p in words))


def show_top_documents(weights, docs, top_k=1, n_words=100):
    print(f"\nTop Document per Topic (first {n_words} words):")
    for i in range(weights.shape[1]):
        doc_idx = int(np.argmax(weights[:, i]))
        preview = " ".join(docs[doc_idx].split()[:n_words])
        print(f"\nTopic {i + 1} (doc {doc_idx}): {preview[:300]}...")


def run_lsa(tfidf_matrix, feature_names):
    print("\n" + "=" * 70)
    print("LSA (10 factors)")
    lsa10 = TruncatedSVD(n_components=10, random_state=42)
    lsa10.fit(tfidf_matrix)
    show_top_words(lsa10.components_, feature_names, 10, "LSA 10 Factors")

    print("\n" + "=" * 70)
    print("LSA (15 factors — new 5 factors)")
    lsa15 = TruncatedSVD(n_components=15, random_state=42)
    lsa15.fit(tfidf_matrix)
    show_top_words(lsa15.components_[10:], feature_names, 10, "LSA New Factors 11-15")


def run_plsa(tf_matrix, feature_names, processed_docs):
    print("\n" + "=" * 70)
    print("PLSA (NMF with KL divergence, 10 factors)")
    plsa = NMF(n_components=10, random_state=42, beta_loss="kullback-leibler", solver="mu")
    W = plsa.fit_transform(tf_matrix)
    H = plsa.components_
    show_top_words(H, feature_names, 10, "PLSA 10 Factors")
    show_top_documents(W, processed_docs, n_words=100)


def run_lda(tf_matrix, feature_names, processed_docs):
    print("\n" + "=" * 70)
    print("LDA (10 topics)")
    lda10 = LatentDirichletAllocation(n_components=10, random_state=42, max_iter=20)
    W10 = lda10.fit_transform(tf_matrix)
    show_top_words(lda10.components_, feature_names, 10, "LDA 10 Topics")
    show_top_documents(W10, processed_docs, n_words=100)

    print("\n" + "=" * 70)
    print("LDA (15 topics — comparison)")
    lda15 = LatentDirichletAllocation(n_components=15, random_state=42, max_iter=20)
    lda15.fit(tf_matrix)
    show_top_words(lda15.components_[10:], feature_names, 10, "LDA Extra Topics 11-15")


if __name__ == "__main__":
    print("Loading 20 Newsgroups (4 categories)...")
    news = fetch_20newsgroups(
        subset="all",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    print(f"Loaded {len(news.data)} documents")

    processed = [preprocess_text(doc) for doc in news.data]

    print("Building TF-IDF for LSA...")
    tfidf_vec = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.8, norm="l2")
    tfidf = tfidf_vec.fit_transform(processed)
    tfidf_names = tfidf_vec.get_feature_names_out()
    run_lsa(tfidf, tfidf_names)

    print("\nBuilding raw term-count matrix for PLSA & LDA...")
    count_vec = CountVectorizer(max_features=5000, min_df=5, max_df=0.8)
    counts = count_vec.fit_transform(processed)
    count_names = count_vec.get_feature_names_out()

    run_plsa(counts, count_names, processed)
    run_lda(counts, count_names, processed)