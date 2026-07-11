# Movie Recommender for MovieLens Users

This project is a movie recommendation system built on the MovieLens 100k dataset. It generates recommendations for existing users in the dataset based on their rating history. Two different recommenders are implemented and compared:

- A genre-based recommender, which suggests movies similar in genre to the ones a user already liked.
- An SVD-based recommender, which uses matrix factorization on the full user-movie rating matrix to predict how a user would rate movies they haven't seen yet.

The data was explored and processed with pandas, and the code also queries a local SQLite database directly with SQL to look up ratings and movie info.


## How to download and run it locally

### 1. Clone the repository
 
```
git clone https://github.com/jiaqidux/movielens-recommender.git
cd movielens-recommender
```
 
### 2. Install the dependencies
 
The project needs Python 3. All required packages are listed in `requirements.txt`, so a single command installs everything.
 
```
pip install -r requirements.txt
```
 
Using a virtual environment is recommended but not required:
 
```
python -m venv venv
source venv/bin/activate    # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```
 
### 3. Download the dataset
 
The MovieLens 100k dataset isn't included in this repository, so you need to download it yourself.
 
1. Go to https://grouplens.org/datasets/movielens/100k/ and download the file `ml-100k.zip`
2. Unzip it.
3. Place the resulting `ml-100k` folder in the root of the project, next to `main.py`. The folder should contain files like `u.data` and `u.item` directly inside it.
Your project structure should look like this:
 
```
your-project/
  main.py
  evaluate.py
  ml-100k/
    u.data
    u.item
    ...
```
 
### 4. Run the project
 
Run the main script:
 
```
python main.py
```
 
The first time you run it, this will:
 
- Load the ratings and movies data from the `ml-100k` folder.
- Build a SQLite database called `movielens.db` in the project folder, with tables for ratings, movies, train, and test.
- Train the SVD model.
- Ask you to type in a user ID (between 1 and 943) and a rating (between 1 and 5), then print out recommendations for that user from both recommenders.
Note that `movielens.db` is generated automatically and does not need to be downloaded or created manually. It gets rebuilt every time `main.py` runs.
 
### 5. Run the evaluation
 
To see precision and recall scores for both recommenders, run:
 
```
python evaluate.py
```

## How the code works

### Genre-based recommender

This recommender looks at genre overlap between movies. Each movie is represented as a vector of its genres, and cosine similarity is used to measure how alike two movies are based on that vector. To recommend movies for a user, it takes the movies that user rated highly, finds similar movies for each one by genre, and returns the top matches. It has no sense of movie quality or what other users thought, only how closely genres match.

### SVD-based recommender

This recommender is collaborative filtering based, meaning it learns from the ratings of all users rather than from genre labels. It builds a full user-by-movie matrix of ratings and applies SVD, a matrix factorization technique, to uncover hidden patterns in how users rate movies. This lets it predict a rating for every movie a user hasn't seen yet. To recommend movies, it simply picks the movies with the highest predicted rating for that user. Because it learns from real rating behavior across users, it can capture preferences that genre alone can't, such as tone, style, or overall quality.

## Evaluating accuracy

To evaluate both recommenders, the ratings are split per user into a training set (80%) and a test set (20%). The recommenders are built using only the training data, while the test data is kept aside to check whether the recommended movies are ones the user actually liked. This simulates recommending movies the system hasn't seen the user rate before.

The project measures two standard recommendation metrics:

- **Precision@k**: out of the k movies we recommended, how many did the user actually like?
- **Recall@k**: out of all the movies the user actually liked in the test set, how many did we manage to recommend?  

The `precision_recall` function in `main.py` computes these metrics for every user in the test set and returns the average precision and recall across all users.

### Results

Running `evaluate.py` twice gave the following results:

**Run 1**

```text
Genre-based  — Precision@10: 0.0242, Recall@10: 0.0255
SVD-based    — Precision@10: 0.1440, Recall@10: 0.1325
```

**Run 2**

```text
Genre-based  — Precision@10: 0.0256, Recall@10: 0.0237
SVD-based    — Precision@10: 0.1451, Recall@10: 0.1320
```

The small differences between runs come from the train/test split being shuffled randomly each time `main.py` runs, but the overall pattern is consistent.

The SVD-based recommender clearly outperforms the genre-based one. It scores around 0.14–0.15 on Precision@10, while the genre-based recommender stays around 0.025. The same trend appears for Recall@10, showing that collaborative filtering is much better at identifying movies users are likely to enjoy than relying only on genre similarity.