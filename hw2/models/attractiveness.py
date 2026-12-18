import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from tqdm.auto import tqdm

from .i2i import pair_features


def make_attractiveness_pairs(known_history, future, item_index, anchor_count=2):
    positive = known_history.loc[known_history["rating"] == 1, ["user_id", "item_id"]]
    anchors = positive.sample(frac=1, random_state=42).groupby("user_id", sort=False).head(anchor_count).copy()
    anchors["anchor_index"] = anchors["item_id"].map(item_index)
    anchors["group_id"] = np.arange(len(anchors))
    candidates = future[["user_id", "item_id", "rating"]].rename(columns={"rating": "target"})
    candidates["candidate_index"] = candidates["item_id"].map(item_index)
    return anchors[["user_id", "anchor_index", "group_id"]].merge(candidates[["user_id", "candidate_index", "target"]], on="user_id")


def item_statistics(history, item_ids):
    item_feedback = history.groupby("item_id")["rating"].agg(["sum", "count"])
    item_feedback = item_feedback.reindex(item_ids, fill_value=0)
    positive_prior = history["rating"].mean()
    log_positive = np.log1p(item_feedback["sum"].to_numpy()).astype(np.float32)
    positive_share = ((item_feedback["sum"] + 20 * positive_prior) / (item_feedback["count"] + 20)).to_numpy(dtype=np.float32)
    return log_positive, positive_share


def attractiveness_features(pairs, item_embeddings, tfidf, log_positive, positive_share):
    blocks = []
    for start in tqdm(range(0, len(pairs), 4096)):
        batch = pairs.iloc[start:start + 4096]
        anchors = batch["anchor_index"].to_numpy()
        candidates = batch["candidate_index"].to_numpy()
        features = pair_features(batch, item_embeddings, tfidf)
        features["anchor_log_positive"] = log_positive[anchors]
        features["candidate_log_positive"] = log_positive[candidates]
        features["candidate_positive_share"] = positive_share[candidates]
        blocks.append(features)
    return pd.concat(blocks, ignore_index=True)


def train_attractiveness_model(attr_train_pool, attr_valid_pool):
    model = CatBoostRanker(
        iterations=600, depth=6, learning_rate=0.05,
        loss_function="PairLogit", eval_metric="NDCG:top=10",
        l2_leaf_reg=5, random_seed=42, thread_count=4,
        allow_writing_files=False
    )
    model.fit(
        attr_train_pool, eval_set=attr_valid_pool,
        early_stopping_rounds=60, use_best_model=True, verbose=100
    )
    return model
