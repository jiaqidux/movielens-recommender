import random
import numpy as np

random.seed(42)
np.random.seed(42)

from functools import partial
from main import precision_recall, recommend_for_user, recommend_for_user_svd
k = 10

# content-based (genre similarity), threshold rating=4 for liked
genre_recommender = partial(recommend_for_user, rating=4, db="train", top_n=k)
avg_precision_genre, avg_recall_genre = precision_recall(genre_recommender, k=k, rating=4)


# svd-based
svd_recommender = partial(recommend_for_user_svd, db="train", top_n=k)
avg_precision_svd, avg_recall_svd = precision_recall(svd_recommender, k=k, rating=4)

print(f"Genre-based  — Precision@{k}: {avg_precision_genre:.4f}, Recall@{k}: {avg_recall_genre:.4f}")
print(f"SVD-based    — Precision@{k}: {avg_precision_svd:.4f}, Recall@{k}: {avg_recall_svd:.4f}")

