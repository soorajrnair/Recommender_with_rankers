import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from time import time
import logging,os
from collections import defaultdict
import random,math

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ALSSVDRecommender:
    """Alternating Least Squares Recommender"""
    
    def __init__(self, R, n_factors=10, reg_all=0.02, iterations=15, verbose=True):
        self.R = R
        self.num_users, self.num_items = R.shape
        self.n_factors = n_factors
        self.reg_all = reg_all
        self.iterations = iterations
        self.verbose = verbose
        
        # Initialize embeddings
        self.U = np.random.rand(self.num_users, self.n_factors)
        self.V = np.random.rand(self.num_items, self.n_factors)

    def fit(self):
        """Train the model using Alternating Least Squares"""
        for itr in range(self.iterations):
            # Update user embeddings
            for u in range(self.num_users):
                rated_items = self.R[u, :] > 0 
                v_rated = self.V[rated_items]
                if len(v_rated) == 0:
                    continue
                A = v_rated.T @ v_rated + self.reg_all * np.eye(self.n_factors)
                b = v_rated.T @ self.R[u, rated_items]
                self.U[u] = np.linalg.solve(A, b)

            # Update item embeddings
            for i in range(self.num_items):
                rated_users = self.R[:, i] > 0 
                u_rated = self.U[rated_users]
                if len(u_rated) == 0:
                    continue
                A = u_rated.T @ u_rated + self.reg_all * np.eye(self.n_factors)
                b = u_rated.T @ self.R[rated_users, i]
                self.V[i] = np.linalg.solve(A, b)

            # Calculate loss on training data
            if self.verbose:
                pred = self.U @ self.V.T
                mask = self.R > 0
                mse = np.mean((self.R[mask] - pred[mask]) ** 2)
                rmse = np.sqrt(mse)
                logger.info(f"ALS Iteration {itr + 1}/{self.iterations}: RMSE = {rmse:.4f}")
        
        return self

    def predict(self, user, item):
        """Predict rating for a single user-item pair"""
        prediction=self.U[user] @ self.V[item]
        prediction = np.clip(prediction, 1, 5) 
        return prediction

    def full_prediction(self):
        """Get full rating matrix prediction"""
        predictions=self.U @ self.V.T
        predictions = np.clip(predictions, 1, 5) 
        return predictions


class SVDRecommender:
    """SVD-based Recommender using Stochastic Gradient Descent"""
    
    def __init__(self, R, n_factors=10, lr=0.005, reg=0.02, n_epochs=20, verbose=True):
        self.R = R
        self.num_users, self.num_items = R.shape
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.verbose = verbose
        
        # Initialize user and item embeddings + biases
        self.U = np.random.normal(0, 0.1, (self.num_users, self.n_factors))
        self.V = np.random.normal(0, 0.1, (self.num_items, self.n_factors))
        self.user_bias = np.zeros(self.num_users)
        self.item_bias = np.zeros(self.num_items)
        self.global_bias = np.mean(self.R[self.R > 0])
        
    def fit(self):
        """Train the model using Stochastic Gradient Descent"""
        # Get indices of all rated items
        user_indices, item_indices = np.where(self.R > 0)
        n_ratings = len(user_indices)
        
        for epoch in range(self.n_epochs):
            # Shuffle the training data
            shuffle_indices = np.random.permutation(n_ratings)
            epoch_loss = 0
            
            for idx in shuffle_indices:
                u = user_indices[idx]
                i = item_indices[idx]
                r_ui = self.R[u, i]
                
                # Compute prediction
                pred = self.global_bias + self.user_bias[u] + self.item_bias[i]
                pred += self.U[u] @ self.V[i]
                
                # Compute error
                error = r_ui - pred
                epoch_loss += error ** 2
                
                # Update biases
                self.user_bias[u] += self.lr * (error - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (error - self.reg * self.item_bias[i])
                
                # Update latent factors
                u_old = self.U[u].copy()
                self.U[u] += self.lr * (error * self.V[i] - self.reg * self.U[u])
                self.V[i] += self.lr * (error * u_old - self.reg * self.V[i])
            
            # Calculate RMSE
            rmse = np.sqrt(epoch_loss / n_ratings)
            
            if self.verbose:
                logger.info(f"SVD Epoch {epoch + 1}/{self.n_epochs}: RMSE = {rmse:.4f}")
        
        return self
    
    def predict(self, user, item):
        """Predict rating for a single user-item pair"""
        pred = self.global_bias + self.user_bias[user] + self.item_bias[item]
        pred += self.U[user] @ self.V[item]
        return pred
    
    def full_prediction(self):
        """Get full rating matrix prediction"""
        pred = self.global_bias + self.user_bias[:, np.newaxis] + self.item_bias
        pred += self.U @ self.V.T
        return pred


class NCFRecommender:
    """Neural Collaborative Filtering (NCF) using Keras"""
    
    def __init__(self, n_users, n_items, model_type="NeuMF", n_factors=8, 
                 layer_sizes=[16, 8, 4], n_epochs=5, batch_size=256, 
                 learning_rate=0.001, verbose=True, seed=42):
        # Set seeds
        tf.random.set_seed(seed)
        np.random.seed(seed)
        self.seed = seed

        self.n_users = n_users
        self.n_items = n_items
        self.model_type = model_type.lower()
        self.n_factors = n_factors
        self.layer_sizes = layer_sizes
        self.n_epochs = n_epochs
        self.verbose = verbose
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        # Validate model type
        model_options = ["gmf", "mlp", "neumf"]
        if self.model_type not in model_options:
            raise ValueError(f"Wrong model type, please select one of: {model_options}")

        # Create model
        self.model = self._create_model()
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['mae']
        )

    def _create_model(self):
        """Build the NCF model architecture"""
        
        # Input layers
        user_input = layers.Input(shape=(1,), name='user_input', dtype='int32')
        item_input = layers.Input(shape=(1,), name='item_input', dtype='int32')

        # GMF part
        gmf_user_embedding = layers.Embedding(
            input_dim=self.n_users,
            output_dim=self.n_factors,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0, stddev=0.01, seed=self.seed
            ),
            name='gmf_user_embedding'
        )(user_input)
        
        gmf_item_embedding = layers.Embedding(
            input_dim=self.n_items,
            output_dim=self.n_factors,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0, stddev=0.01, seed=self.seed
            ),
            name='gmf_item_embedding'
        )(item_input)

        gmf_user_latent = layers.Flatten()(gmf_user_embedding)
        gmf_item_latent = layers.Flatten()(gmf_item_embedding)
        gmf_vector = layers.Multiply()([gmf_user_latent, gmf_item_latent])

        # MLP part
        mlp_user_embedding = layers.Embedding(
            input_dim=self.n_users,
            output_dim=int(self.layer_sizes[0] / 2),
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0, stddev=0.01, seed=self.seed
            ),
            name='mlp_user_embedding'
        )(user_input)
        
        mlp_item_embedding = layers.Embedding(
            input_dim=self.n_items,
            output_dim=int(self.layer_sizes[0] / 2),
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0, stddev=0.01, seed=self.seed
            ),
            name='mlp_item_embedding'
        )(item_input)

        mlp_user_latent = layers.Flatten()(mlp_user_embedding)
        mlp_item_latent = layers.Flatten()(mlp_item_embedding)
        mlp_vector = layers.Concatenate()([mlp_user_latent, mlp_item_latent])

        # MLP layers
        for layer_size in self.layer_sizes[1:]:
            mlp_vector = layers.Dense(
                layer_size,
                activation='relu',
                kernel_initializer=keras.initializers.VarianceScaling(
                    scale=1.0, mode='fan_avg', distribution='uniform', seed=self.seed
                )
            )(mlp_vector)

        # Output based on model type
        if self.model_type == 'gmf':
            output = layers.Dense(
                1,
                activation='sigmoid',
                use_bias=False,
                kernel_initializer=keras.initializers.VarianceScaling(
                    scale=1.0, mode='fan_avg', distribution='uniform', seed=self.seed
                ),
                name='output'
            )(gmf_vector)
            
        elif self.model_type == 'mlp':
            output = layers.Dense(
                1,
                activation='sigmoid',
                use_bias=False,
                kernel_initializer=keras.initializers.VarianceScaling(
                    scale=1.0, mode='fan_avg', distribution='uniform', seed=self.seed
                ),
                name='output'
            )(mlp_vector)
            
        elif self.model_type == 'neumf':
            ncf_vector = layers.Concatenate()([gmf_vector, mlp_vector])
            output = layers.Dense(
                1,
                activation='sigmoid',
                use_bias=False,
                kernel_initializer=keras.initializers.VarianceScaling(
                    scale=1.0, mode='fan_avg', distribution='uniform', seed=self.seed
                ),
                name='output'
            )(ncf_vector)

        model = models.Model(inputs=[user_input, item_input], outputs=output)
        return model

    def fit(self, train_data, user2id, item2id):
        """Fit model with training data
        
        Args:
            train_data: DataFrame with columns ['user_id', 'item_id', 'rating']
            user2id: Dictionary mapping user_id to index
            item2id: Dictionary mapping item_id to index
        """
        self.user2id = user2id
        self.item2id = item2id
        self.id2user = {v: k for k, v in user2id.items()}
        self.id2item = {v: k for k, v in item2id.items()}
        
        # Prepare training data
        users = np.array([user2id[uid] for uid in train_data['user_id']])
        items = np.array([item2id[iid] for iid in train_data['item_id']])
        
        # Normalize ratings to [0, 1] for binary crossentropy
        ratings = train_data['rating'].values
        min_rating = ratings.min()
        max_rating = ratings.max()
        labels = (ratings - min_rating) / (max_rating - min_rating)
        
        self.min_rating = min_rating
        self.max_rating = max_rating
        
        # Train model
        history = self.model.fit(
            [users, items],
            labels,
            batch_size=self.batch_size,
            epochs=self.n_epochs,
            verbose=1 if self.verbose else 0,
            validation_split=0.1
        )
        
        return self

    def predict(self, user_id, item_id):
        """Predict rating for a single user-item pair"""
        user_idx = np.array([self.user2id[user_id]])
        item_idx = np.array([self.item2id[item_id]])
        
        pred = self.model.predict([user_idx, item_idx], verbose=0)[0][0]
        # Denormalize
        pred = pred * (self.max_rating - self.min_rating) + self.min_rating
        return pred

    def predict_batch(self, users, items):
        """Predict ratings for multiple user-item pairs"""
        user_indices = np.array([self.user2id[u] for u in users])
        item_indices = np.array([self.item2id[i] for i in items])
        
        predictions = self.model.predict([user_indices, item_indices], verbose=0).flatten()
        # Denormalize
        predictions = predictions * (self.max_rating - self.min_rating) + self.min_rating
        return predictions


def load_movielens_100k(data_path='./ml-100k/u.data', genres_col='genre',
    header=["userID", "itemID", "rating"]):
    """Load MovieLens 100K dataset
    
    Args:
        data_path: Path to u.data file
        
    Returns:
        DataFrame with columns ['user_id', 'item_id', 'rating', 'timestamp']
    """
    column_names = ['user_id', 'item_id', 'rating', 'timestamp']
    df = pd.read_csv(data_path, sep='\t', names=column_names)

    item_file = os.path.join('./ml-100k/u.item')
    
    # Genre columns in u.item
    genre_columns = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
    ]
    
    item_columns = ['itemID', 'movie_title', 'release_date', 'video_release_date', 'IMDb_URL'] + genre_columns
    
    item_features_df = pd.read_csv(
        item_file,
        sep='|',
        names=item_columns,
        encoding='latin-1',
        engine='python'
    )
    
    # Create a genre string column (comma-separated list of genres)
    def get_genres(row):
        genres = [genre for genre in genre_columns if row[genre] == 1]
        return '|'.join(genres) if genres else 'unknown'
    
    item_features_df[genres_col] = item_features_df.apply(get_genres, axis=1)
    
    # Load user features (u.user)
    user_file = os.path.join('./ml-100k/u.user')
    
    user_features_df = pd.read_csv(
        user_file,
        sep='|',
        names=['userID', 'age', 'gender', 'occupation', 'zip_code'],
        engine='python'
    )

    
    logger.info(f"\n{'='*60}")
    logger.info("Dataset Statistics")
    logger.info(f"{'='*60}")
    logger.info(f"Total ratings: {len(df):,}")
    logger.info(f"Number of users: {df['user_id'].nunique():,}")
    logger.info(f"Number of items: {df['item_id'].nunique():,}")
    logger.info(f"Rating range: {df['rating'].min()} - {df['rating'].max()}")
    logger.info(f"Average rating: {df['rating'].mean():.2f}")
    sparsity = (1 - len(df) / (df['user_id'].nunique() * df['item_id'].nunique())) * 100
    logger.info(f"Sparsity: {sparsity:.2f}%")
    logger.info(f"{'='*60}\n")
    
    return df, item_features_df, user_features_df


def create_rating_matrix(df, train_df, test_df):
    """Create user-item rating matrices for train and test sets"""
    n_users = df['user_id'].max()
    n_items = df['item_id'].max()
    
    # Create train matrix
    train_matrix = np.zeros((n_users, n_items))
    for row in train_df.itertuples():
        train_matrix[row.user_id - 1, row.item_id - 1] = row.rating
    
    # Create test matrix (only for evaluation)
    test_matrix = np.zeros((n_users, n_items))
    for row in test_df.itertuples():
        test_matrix[row.user_id - 1, row.item_id - 1] = row.rating
    
    return train_matrix, test_matrix


def evaluate_matrix_model(model, test_matrix):
    """Evaluate ALS/SVD model on test set"""
    predictions = model.full_prediction()
    
    # Get test indices (non-zero entries in test matrix)
    test_users, test_items = np.where(test_matrix > 0)
    
    true_ratings = []
    pred_ratings = []
    
    for u, i in zip(test_users, test_items):
        true_ratings.append(test_matrix[u, i])
        pred_ratings.append(predictions[u, i])
    
    true_ratings = np.array(true_ratings)
    pred_ratings = np.array(pred_ratings)
    
    # Clip predictions to valid range [1, 5]
    pred_ratings = np.clip(pred_ratings, 1, 5)
    
    rmse = np.sqrt(mean_squared_error(true_ratings, pred_ratings))
    mae = mean_absolute_error(true_ratings, pred_ratings)
    
    return rmse, mae


def evaluate_ncf_model(model, test_df):
    """Evaluate NCF model on test set"""
    users = test_df['user_id'].values
    items = test_df['item_id'].values
    true_ratings = test_df['rating'].values
    
    pred_ratings = model.predict_batch(users, items)
    pred_ratings = np.clip(pred_ratings, 1, 5)
    
    rmse = np.sqrt(mean_squared_error(true_ratings, pred_ratings))
    mae = mean_absolute_error(true_ratings, pred_ratings)
    
    return rmse, mae

def leave_one_out_split(df):

    df = df.sort_values(["user_id"])

    train_list = []
    test_list = []

    for user, group in df.groupby("user_id"):
        
        # last interaction → test
        test_item = group.iloc[-1]
        test_list.append(test_item)

        # rest → train
        train_list.append(group.iloc[:-1])

    train_df = pd.concat(train_list)
    test_df = pd.DataFrame(test_list)

    return train_df, test_df

def build_user_item_set(train_df):

    user_interactions = defaultdict(set)

    for _, row in train_df.iterrows():
        user_interactions[row["user_id"]].add(row["item_id"])

    return user_interactions

def generate_test_data(train_df, test_df, n_items, num_negatives=99):

    user_interactions = build_user_item_set(train_df)

    test_data = []

    all_items = set(range(1, n_items + 1))

    for _, row in test_df.iterrows():

        user = row["user_id"]
        pos_item = row["item_id"]

        negatives = []

        while len(negatives) < num_negatives:

            neg_item = random.randint(1, n_items)

            if (
                neg_item not in user_interactions[user]
                and neg_item != pos_item
            ):
                negatives.append(neg_item)

        test_data.append((user, pos_item, negatives))

    return test_data

def evaluate_model(model, test_data, K=10):

        hits = []
        ndcgs = []

        for user, true_item, negative_items in test_data:

            if true_item not in model.item2id:
                continue

            items = [i for i in negative_items if i in model.item2id]
            items.append(true_item)

            scores = [model.predict(user, item) for item in items]
            # rank items
            ranked_items = [x for _, x in sorted(zip(scores, items), reverse=True)]

            # top K
            topK = ranked_items[:K]

            # Hit Ratio
            if true_item in topK:
                hits.append(1)
                rank = topK.index(true_item) + 1
                ndcgs.append(math.log(2) / math.log(rank + 1))
            else:
                hits.append(0)
                ndcgs.append(0)

        return np.mean(hits), np.mean(ndcgs)


def main(data_path='./ml-100k/u.data'):
    """Main function to run the complete pipeline"""
    logger.info(f"\n{'='*60}")
    logger.info("MovieLens 100K Recommender System Comparison")
    logger.info(f"{'='*60}\n")
    
    # Load data
    df = load_movielens_100k(data_path)
    
    # Split into train and test (80-20 split)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    logger.info(f"Train set size: {len(train_df):,}")
    logger.info(f"Test set size: {len(test_df):,}\n")
    
    # Create rating matrices for ALS and SVD
    train_matrix, test_matrix = create_rating_matrix(df, train_df, test_df)
    
    # Hyperparameters
    n_factors = 20
    reg = 0.05
    iterations = 15
    
    # ========== Train ALS ==========
    logger.info(f"\n{'='*60}")
    logger.info("Training ALS Model")
    logger.info(f"{'='*60}\n")
    
    als_model = ALSSVDRecommender(
        train_matrix, 
        n_factors=n_factors, 
        reg_all=reg, 
        iterations=10,
        verbose=True
    )
    als_model.fit()
    
    logger.info(f"\n{'='*60}")
    logger.info("Evaluating ALS Model on Test Set")
    logger.info(f"{'='*60}")
    als_rmse, als_mae = evaluate_matrix_model(als_model, test_matrix)
    logger.info(f"ALS Test RMSE: {als_rmse:.4f}")
    logger.info(f"ALS Test MAE: {als_mae:.4f}\n")
    
    # ========== Train SVD ==========
    logger.info(f"\n{'='*60}")
    logger.info("Training SVD Model")
    logger.info(f"{'='*60}\n")
    
    svd_model = SVDRecommender(
        train_matrix,
        n_factors=n_factors,
        lr=0.005,
        reg=reg,
        n_epochs=iterations,
        verbose=True
    )
    svd_model.fit()
    
    logger.info(f"\n{'='*60}")
    logger.info("Evaluating SVD Model on Test Set")
    logger.info(f"{'='*60}")
    svd_rmse, svd_mae = evaluate_matrix_model(svd_model, test_matrix)
    logger.info(f"SVD Test RMSE: {svd_rmse:.4f}")
    logger.info(f"SVD Test MAE: {svd_mae:.4f}\n")
    
    # ========== Train NCF ==========
    logger.info(f"\n{'='*60}")
    logger.info("Training NCF Model (NeuMF)")
    logger.info(f"{'='*60}\n")
    
    # Create user and item mappings
    unique_users = sorted(df['user_id'].unique())
    unique_items = sorted(df['item_id'].unique())
    
    user2id = {uid: idx for idx, uid in enumerate(unique_users)}
    item2id = {iid: idx for idx, iid in enumerate(unique_items)}
    
    ncf_model = NCFRecommender(
        n_users=len(unique_users),
        n_items=len(unique_items),
        model_type="NeuMF",
        n_factors=8,
        layer_sizes=[16, 8, 4],
        n_epochs=5,
        batch_size=256,
        learning_rate=0.001,
        verbose=True
    )
    ncf_model.fit(train_df, user2id, item2id)
    
    logger.info(f"\n{'='*60}")
    logger.info("Evaluating NCF Model on Test Set")
    logger.info(f"{'='*60}")
    ncf_rmse, ncf_mae = evaluate_ncf_model(ncf_model, test_df)
    logger.info(f"NCF Test RMSE: {ncf_rmse:.4f}")
    logger.info(f"NCF Test MAE: {ncf_mae:.4f}\n")
    
    # ========== Final Comparison ==========
    logger.info(f"\n{'='*60}")
    logger.info("Final Model Comparison")
    logger.info(f"{'='*60}")
    logger.info(f"{'Model':<15} {'RMSE':<12} {'MAE':<12}")
    logger.info("-" * 40)
    logger.info(f"{'ALS':<15} {als_rmse:<12.4f} {als_mae:<12.4f}")
    logger.info(f"{'SVD':<15} {svd_rmse:<12.4f} {svd_mae:<12.4f}")
    logger.info(f"{'NCF (NeuMF)':<15} {ncf_rmse:<12.4f} {ncf_mae:<12.4f}")
    logger.info(f"{'='*60}\n")
    
    # Determine best model
    results = {
        'ALS': als_rmse,
        'SVD': svd_rmse,
        'NCF': ncf_rmse
    }
    best_model = min(results, key=results.get)
    logger.info(f"✓ Best Model: {best_model} (RMSE: {results[best_model]:.4f})")
    logger.info(f"{'='*60}\n")
    
    return als_model, svd_model, ncf_model, results


if __name__ == "__main__":
    # Update this path to where your u.data file is located
    DATA_PATH = './ml-100k/u.data'
    
    als, svd, ncf, results = main(DATA_PATH)