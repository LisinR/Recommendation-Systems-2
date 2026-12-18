import pandas as pd
from catboost import CatBoostRanker
from tqdm.auto import tqdm


PERSONAL_FEATURE_NAMES = [
    "rrf_score", "support_count", "max_relevance", "best_rank",
    "candidate_log_positive", "candidate_positive_share"
]


def pool_frame(recommendations):
    return pd.DataFrame([(user, item) for user, objects in recommendations.items() for item in objects], columns=["user_id", "item_id"])


def personal_features(pairs, known_history, item_index, attractiveness_lists, log_positive, positive_share):
    base = pairs[["user_id", "item_id"]].copy()
    base["candidate_index"] = base["item_id"].map(item_index)
    anchors = known_history.loc[known_history["rating"] == 1, ["user_id", "item_id"]].copy()
    anchors["anchor_index"] = anchors["item_id"].map(item_index)
    links = base.merge(anchors[["user_id", "anchor_index"]], on="user_id")
    links = links.merge(
        attractiveness_lists[["anchor_index", "candidate_index", "relevance_score", "attr_rank"]],
        on=["anchor_index", "candidate_index"]
    )
    links["rrf_score"] = 1 / (60 + links["attr_rank"])
    statistics = links.groupby(["user_id", "item_id"]).agg(
        rrf_score=("rrf_score", "sum"),
        support_count=("anchor_index", "nunique"),
        max_relevance=("relevance_score", "max"),
        best_rank=("attr_rank", "min")
    ).reset_index()
    features = base.merge(statistics, on=["user_id", "item_id"], how="left")
    candidates = features["candidate_index"].to_numpy()
    features["candidate_log_positive"] = log_positive[candidates]
    features["candidate_positive_share"] = positive_share[candidates]
    return features[PERSONAL_FEATURE_NAMES]


def train_personal_model(personal_train_pool, personal_valid_pool):
    model = CatBoostRanker(
        iterations=600, depth=6, learning_rate=0.05,
        loss_function="YetiRank", eval_metric="NDCG:top=10",
        l2_leaf_reg=5, random_seed=42, thread_count=4,
        allow_writing_files=False
    )
    model.fit(
        personal_train_pool, eval_set=personal_valid_pool,
        early_stopping_rounds=60, use_best_model=True, verbose=100
    )
    return model


def rerank_personally(candidate_pools, known_history, personal_model, item_index, attractiveness_lists, log_positive, positive_share, k=10):
    users_to_rank = list(candidate_pools)
    recommendations = {user: [] for user in users_to_rank}

    for start in tqdm(range(0, len(users_to_rank), 100)):
        batch_users = users_to_rank[start:start + 100]
        batch = pool_frame({user: candidate_pools[user] for user in batch_users})
        if batch.empty:
            continue
        features = personal_features(batch, known_history, item_index, attractiveness_lists, log_positive, positive_share)
        batch["score"] = personal_model.predict(features)
        batch = batch.sort_values(["user_id", "score", "item_id"], ascending=[True, False, True])
        top = batch.groupby("user_id", sort=False).head(k)
        recommendations.update(top.groupby("user_id")["item_id"].agg(list).to_dict())

    return recommendations
