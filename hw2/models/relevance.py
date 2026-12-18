import numpy as np
from catboost import CatBoostClassifier
from tqdm.auto import tqdm

from .i2i import pair_features


def train_relevance_model(rel_train, rel_valid, rel_features):
    model = CatBoostClassifier(
        iterations=1200, depth=6, learning_rate=0.05,
        loss_function="Logloss", eval_metric="AUC", l2_leaf_reg=5,
        random_seed=42, thread_count=4, allow_writing_files=False
    )
    model.fit(
        rel_train[rel_features], rel_train["target"],
        eval_set=(rel_valid[rel_features], rel_valid["target"]),
        early_stopping_rounds=80, use_best_model=True, verbose=100
    )
    return model


def filter_candidates(i2i_candidates, relevance_model, item_embeddings, tfidf, rel_features, rel_threshold):
    all_rel_scores = np.empty(len(i2i_candidates), dtype=np.float32)
    all_lexical_scores = np.empty(len(i2i_candidates), dtype=np.float32)
    for start in tqdm(range(0, len(i2i_candidates), 4096)):
        end = min(start + 4096, len(i2i_candidates))
        features = pair_features(i2i_candidates.iloc[start:end], item_embeddings, tfidf)
        all_rel_scores[start:end] = relevance_model.predict_proba(features[rel_features])[:, 1]
        all_lexical_scores[start:end] = features["tfidf_similarity"].to_numpy()

    i2i_candidates["tfidf_similarity"] = all_lexical_scores
    i2i_candidates["relevance_score"] = all_rel_scores
    return i2i_candidates[i2i_candidates["relevance_score"] >= rel_threshold].copy()
