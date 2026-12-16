from functools import cache
import math
import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3

# ratings data: tab-separated, no header row
ratings = pd.read_csv("ml-100k/u.data", sep="\t", names=["user_id", "movie_id", "ratings", "timestamp"])

# movie data: pipe-separated, no header row
genre_cols = ["unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
              "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
              "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
movie_cols = ["movie_id", "title", "release_date", "video_release_date", "imdb_url"] + genre_cols
movies = pd.read_csv("ml-100k/u.item", sep="|", names=movie_cols, encoding="latin-1")

conn = sqlite3.connect("movielens.db")

ratings.to_sql("ratings", conn, if_exists="replace", index=False)
movies.to_sql("movies", conn, if_exists="replace", index=False)


def train_test(ratings, test_frac=0.2):
    train_rows = []
    test_rows = []

    # we group the ratings df by user_id
    ratings = ratings.groupby("user_id")

    # we shuffle the ratings for each user
    for _, group in ratings:
        group = group.sample(frac=1)
        # we allocate (test_frac * 100)% of a user's ratings to a train_df, and the rest to a test_df
        n_test = math.floor(len(group) * test_frac)
        train_rows.append(group.iloc[n_test:])
        test_rows.append(group.iloc[:n_test])
        
    train = pd.concat(train_rows).reset_index(drop=True)
    test = pd.concat(test_rows).reset_index(drop=True) 

    return train, test


train, test = train_test(ratings)
train.to_sql("train", conn, if_exists="replace", index=False)
test.to_sql("test", conn, if_exists="replace", index=False)

genre_matrix = movies[genre_cols].values 
# each row represents a diff movie
# .values returns all rows except header row (genres)
# 0 if it's not that genre, 1 if it is

similarity = cosine_similarity(genre_matrix)
# cosine_simmilarity calculates the cosine of the angle between 2 normalized vectors
# similarity = genre_matrix * genre_matrix^t with genre_matrix normalized 


# svd matrix construction 

# sorted list of all unique user and movie ids from ratings
user_ids = sorted(ratings["user_id"].unique())
movie_ids = sorted(ratings["movie_id"].unique())

# we create look up dicts to map the user and movie ids to 
# the row and col indeces of the matrix 
user_dict = {user_id: idx for idx, user_id in enumerate(user_ids)}
movie_dict = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}

# we initialise the matrix with neutral rating placeholders (avg of ratings)
matrix = []
avg = train["ratings"].mean()
for _ in range(len(user_ids)):
    matrix.append([avg] * len(movie_ids)) 
matrix = np.array(matrix)

# we set the actual ratings of the users
for _, row in train.iterrows():
    matrix[user_dict[row["user_id"]]][movie_dict[row["movie_id"]]] = row["ratings"]


# we calculate the avg of each row of matrix, and substract it to the entire row
row_means = np.mean(matrix, axis=1).reshape(-1, 1)
demeaned_matrix = matrix - row_means

# we use singular value decomposition
u, s, vh = svds(demeaned_matrix, k=50)

# we reorder the singular values of s from greatest to smallest
u = u[:, ::-1]
s = s[::-1]
vh = vh[::-1, :]

# we transform s into a diag kxk matrix
s = np.diag(s)

# we reconstruct the matrix
svd_matrix = u @ s @ vh 

# we add the row of avg substracted before back to the matrix
svd_matrix = np.clip(svd_matrix + row_means, 1, 5)


ALLOWED_TABLES = {"ratings", "train", "test"}

def get_liked_movies(user_id, rating, db):
    if db not in ALLOWED_TABLES:
        raise ValueError(f"Invalid table name: {db}")
    query = f"""
    SELECT movies.title
    FROM movies
    JOIN {db} ON movies.movie_id = {db}.movie_id
    WHERE {db}.user_id = ? AND {db}.ratings >= ?
    """
    return pd.read_sql_query(query, conn, params=(user_id, rating))["title"].tolist()

# recommendation based on movie genres
@cache
def recommend_similar_movies(movie_title, top_n=5):
    # .index returns a pandas structure Index([i], dtype='int64') where i is the actual index of the row
    # we simply do .index[0] to get i 
    idx = movies[movies["title"] == movie_title].index[0] 

    # enumerate turns each element of the list similarity[idx] into a tuple 
    # to keep track of which movie the score belongs to 
    scores = list(enumerate(similarity[idx])) 

    # sort our scores row from highest to lowest 
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # we remove the movie that user introduced
    for score in scores:
        if score[0] == idx:
            scores.remove(score)
            break

    # we only need the first top n
    scores = scores[:top_n]

    # we get the idx we need
    recommended_indices = [score[0] for score in scores]

    return movies.iloc[recommended_indices]['title'].tolist()

# given an user's list of liked movies, recommend similar movies
def recommend_for_user(user_id, rating, db, top_n=5):
    liked_movies = get_liked_movies(user_id, rating, db)

    all_recs = []
    for movie in liked_movies:
        all_recs.extend(recommend_similar_movies(movie, top_n))
    
    # we eliminate the repeated movies
    unique_recs = []
    for movie in all_recs:
        if movie not in unique_recs and movie not in liked_movies:
            unique_recs.append(movie)
            
    return unique_recs[:top_n]

def recommend_for_user_svd(user_id, db, top_n=5):
    if user_id not in user_dict:
        return []

    # movies this user has already rated (any rating) -> exclude from recs
    rated_movies = get_liked_movies(user_id, 1, db)

    row = user_dict[user_id]
    predicted_ratings = svd_matrix[row]  # full predicted-rating row for this user

    # pair each movie_id with its predicted rating
    scored = []
    for movie_id in movie_ids:
        col = movie_dict[movie_id]
        scored.append((movie_id, predicted_ratings[col]))

    # sort by predicted rating, descending
    scored.sort(key=lambda x: x[1], reverse=True)

    # convert to titles, filtering out already-seen movies, until we have top_n
    recs = []
    for movie_id, _ in scored:
        movie = movies.loc[movies["movie_id"] == movie_id, "title"].iloc[0]
        if movie in rated_movies:
            continue
        recs.append(movie)
        if len(recs) == top_n:
            break

    return recs


# in order to see how accurate my recs are
def precision_recall(recommender, k=10, rating=4):
    precision = []
    recall = []
    for user_id, group in test.groupby("user_id"):
        relevant = get_liked_movies(user_id, rating, "test")
        if not relevant:
            continue
        hits = 0
        recs = recommender(user_id)
        for rec in recs:
            if rec in relevant:
                hits += 1
        precision.append(hits / k)
        recall.append(hits / len(relevant))

    if not precision:
        raise ValueError(
            f"No users had a relevant (rating >= {rating}) movie in the test set — "
            "check your rating threshold or your train/test split."
        )
    return sum(precision) / len(precision), sum(recall) / len(recall)



if __name__ == "__main__":
    # get valid user id
    while True:
        user_id = input("User ID: ")
        try:
            user_id = int(user_id)
            # check if the number is within the valid database range
            if 1 <= user_id <= 943:
                break
            else:
                print("User ID must be a number between 1 and 943. Try again.")
        except ValueError:
            print("Invalid input. User ID must be a number between 1 and 943. Try again.")

    # get valid rating
    while True:
        rating = input("Rating (1-5): ")
        try:
            rating = int(rating)
            if not (1 <= rating <= 5):
                print("Rating must be between 1 and 5. Try again.")
                continue
            liked_movies = get_liked_movies(user_id, rating, "ratings")
            if not liked_movies:
                print(f"\nUser {user_id} hasn't given a {rating}-star rating to any movies. Try a different rating")
            else:
                break
        except ValueError:
            print("Invalid input. Rating must be between 1 and 5. Try again")

    genre_recs = recommend_for_user(user_id, rating, "ratings")
    # svd_recs doesn't use rating, the model already learned this user's
    # preferences from their full rating history when svd_matrix was built
    svd_recs = recommend_for_user_svd(user_id, "ratings")

    print(f"\nRecommendations for user with ID {user_id}")
    print(f"Recs by genre (based on movies rated ≥{rating}):")
    for movie in genre_recs:
        print(f"  {movie}")

    print("\nRecs by SVD (based on rating history):")
    for movie in svd_recs:
        print(f"  {movie}")