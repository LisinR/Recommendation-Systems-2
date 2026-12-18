from collections import Counter

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm


def encode_texts(texts, model_name):
    encoder = SentenceTransformer(model_name)
    encoder.max_seq_length = 128
    return encoder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)


def build_index(item_embeddings):
    faiss.omp_set_num_threads(4)
    index = faiss.IndexHNSWFlat(item_embeddings.shape[1], 24, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = 128
    index.add(item_embeddings)
    return index


def build_i2i_candidates(index, item_embeddings, candidate_count):
    candidate_scores, candidate_indices = index.search(item_embeddings, candidate_count + 1)
    pairs = pd.DataFrame({
        "anchor_index": np.repeat(np.arange(len(item_embeddings), dtype=np.int32), candidate_count + 1),
        "candidate_index": candidate_indices.ravel().astype(np.int32),
        "similarity": candidate_scores.ravel()
    })
    pairs = pairs[(pairs["candidate_index"] >= 0) & (pairs["candidate_index"] != pairs["anchor_index"])]
    pairs = pairs.groupby("anchor_index", sort=False).head(candidate_count).reset_index(drop=True)
    pairs["source_rank"] = (pairs.groupby("anchor_index", sort=False).cumcount() + 1).astype(np.int16)
    return pairs


def build_tfidf(texts):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=100000, dtype=np.float32)
    return vectorizer.fit_transform(texts)


def lexical_similarity(pairs, tfidf):
    scores = []
    for start in range(0, len(pairs), 4096):
        batch = pairs.iloc[start:start + 4096]
        anchors = batch["anchor_index"].to_numpy()
        candidates = batch["candidate_index"].to_numpy()
        lexical = tfidf[anchors].multiply(tfidf[candidates]).sum(axis=1)
        scores.append(np.asarray(lexical).ravel())
    return np.concatenate(scores)


def pair_features(pairs, item_embeddings, tfidf):
    anchors = pairs["anchor_index"].to_numpy()
    candidates = pairs["candidate_index"].to_numpy()
    semantic = (item_embeddings[anchors] * item_embeddings[candidates]).sum(axis=1)
    lexical = tfidf[anchors].multiply(tfidf[candidates]).sum(axis=1)
    return pd.DataFrame({"similarity": semantic, "tfidf_similarity": np.asarray(lexical).ravel()})


def collect_candidates(pair_table, known_history, seen, evaluated_users, item_index, item_ids, limit=100):
    lists = pair_table.groupby("anchor_index", sort=False)["candidate_index"].agg(list).to_dict()
    positive = known_history[known_history["rating"] == 1]
    anchors = positive.groupby("user_id")["item_id"].agg(list).to_dict()
    recommendations = {}

    for user in tqdm(evaluated_users):
        scores = Counter()
        for anchor in anchors.get(user, []):
            candidates = lists.get(item_index[anchor], [])
            for rank, candidate in enumerate(candidates, start=1):
                item = item_ids[candidate]
                if item not in seen[user]:
                    scores[item] += 1 / (60 + rank)
        recommendations[user] = sorted(scores, key=lambda item: (-scores[item], item))[:limit]

    return recommendations
