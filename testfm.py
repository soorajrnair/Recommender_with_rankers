"""
Surprise Library Recommender - Stable alternative to LightFM
Works perfectly on Windows without compilation issues
"""

from surprise import SVD, NMF, KNNBasic, BaselineOnly
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split, cross_validate
from surprise import accuracy
import pandas as pd
import numpy as np
from collections import defaultdict


def load_movielens_for_surprise(data_path='./ml-100k'):
    """
    Load MovieLens 100K for Surprise library
    
    Returns:
        data: Surprise Dataset object
        df: Original DataFrame
        item_features_df: Movie information
    """
    # Load using pandas
    ratings_file = f'{data_path}/u.data'
    df = pd.read_csv(
        ratings_file,
        sep='\t',
        names=['userID', 'itemID', 'rating', 'timestamp']
    )
    
    # Load movie info
    item_file = f'{data_path}/u.item'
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
        encoding='latin-1'
    )
    
    # Create genre string
    def get_genres(row):
        genres = [genre for genre in genre_columns if row[genre] == 1]
        return '|'.join(genres) if genres else 'unknown'
    
    item_features_df['genre'] = item_features_df.apply(get_genres, axis=1)
    
    # Create Surprise dataset
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[['userID', 'itemID', 'rating']], reader)
    
    print(f"\n{'='*60}")
    print("MovieLens 100K Loaded for Surprise")
    print(f"{'='*60}")
    print(f"Total ratings: {len(df):,}")
    print(f"Users: {df['userID'].nunique()}")
    print(f"Items: {df['itemID'].nunique()}")
    print(f"Rating range: {df['rating'].min()}-{df['rating'].max()}")
    print(f"{'='*60}\n")
    
    return data, df, item_features_df


def train_multiple_models(trainset, testset, verbose=True):
    """
    Train multiple collaborative filtering models
    
    Args:
        trainset: Surprise training set
        testset: Surprise test set
        verbose: Print progress
        
    Returns:
        Dictionary of trained models with evaluation metrics
    """
    
    models = {
        'SVD': SVD(n_factors=30, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42),
        'SVD++': SVD(n_factors=50, n_epochs=20, lr_all=0.007, reg_all=0.02, random_state=42),
        'NMF': NMF(n_factors=30, n_epochs=50, random_state=42),
        'KNN_Basic': KNNBasic(k=40, sim_options={'name': 'cosine', 'user_based': True}),
        'Baseline': BaselineOnly()
    }
    
    results = {}
    
    print(f"{'='*60}")
    print("Training Models")
    print(f"{'='*60}\n")
    
    for name, model in models.items():
        if verbose:
            print(f"Training {name}...")
        
        # Train
        model.fit(trainset)
        
        # Test
        predictions = model.test(testset)
        
        # Evaluate
        rmse = accuracy.rmse(predictions, verbose=False)
        mae = accuracy.mae(predictions, verbose=False)
        
        results[name] = {
            'model': model,
            'rmse': rmse,
            'mae': mae,
            'predictions': predictions
        }
        
        if verbose:
            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}\n")
    
    return results


def get_top_n_recommendations(predictions, n=10):
    """
    Get top-N recommendations for each user from predictions
    
    Args:
        predictions: List of Surprise predictions
        n: Number of recommendations per user
        
    Returns:
        Dictionary of {userID: [(itemID, rating), ...]}
    """
    
    # Group predictions by user
    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, est))
    
    # Sort and get top N for each user
    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_n[uid] = user_ratings[:n]
    
    return top_n


def recommend_for_user(model, user_id, df, item_features_df, n=10):
    """
    Get recommendations for a specific user
    
    Args:
        model: Trained Surprise model
        user_id: User ID to get recommendations for
        df: Original ratings DataFrame
        item_features_df: Movie information DataFrame
        n: Number of recommendations
        
    Returns:
        DataFrame with recommendations
    """
    
    # Get all items
    all_items = item_features_df['itemID'].unique()
    
    # Get items user has already rated
    rated_items = df[df['userID'] == user_id]['itemID'].values
    
    # Get items user hasn't rated
    unrated_items = [item for item in all_items if item not in rated_items]
    
    # Predict ratings for unrated items
    predictions = []
    for item_id in unrated_items:
        pred = model.predict(user_id, item_id)
        predictions.append((item_id, pred.est))
    
    # Sort by predicted rating
    predictions.sort(key=lambda x: x[1], reverse=True)
    
    # Get top N
    top_n = predictions[:n]
    
    # Create DataFrame with movie info
    recommendations = []
    for item_id, pred_rating in top_n:
        movie_info = item_features_df[item_features_df['itemID'] == item_id]
        if not movie_info.empty:
            recommendations.append({
                'itemID': item_id,
                'movie_title': movie_info['movie_title'].values[0],
                'genre': movie_info['genre'].values[0],
                'predicted_rating': pred_rating
            })
    
    return pd.DataFrame(recommendations)


def main():
    """Main function"""
    
    print("\n" + "="*60)
    print("Surprise Recommender System - MovieLens 100K")
    print("="*60)
    
    # Load data
    data, df, item_features_df = load_movielens_for_surprise('./ml-100k')
    
    # Train/test split
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    
    print(f"Train set: {trainset.n_ratings:,} ratings")
    print(f"Test set: {len(testset):,} ratings\n")
    
    # Train models
    results = train_multiple_models(trainset, testset, verbose=True)
    
    # Compare models
    print(f"{'='*60}")
    print("Model Comparison")
    print(f"{'='*60}\n")
    print(f"{'Model':<15} {'RMSE':<10} {'MAE':<10}")
    print("-" * 40)
    for name, result in results.items():
        print(f"{name:<15} {result['rmse']:<10.4f} {result['mae']:<10.4f}")
    
    # Best model
    best_model_name = min(results.keys(), key=lambda x: results[x]['rmse'])
    best_model = results[best_model_name]['model']
    
    print(f"\n✓ Best model: {best_model_name} (RMSE: {results[best_model_name]['rmse']:.4f})")
    
    # Example recommendations
    print(f"\n{'='*60}")
    print("Example: Recommendations for User 1")
    print(f"{'='*60}\n")
    
    user_id = 1
    recommendations = recommend_for_user(best_model, user_id, df, item_features_df, n=10)
    
    print(recommendations.to_string(index=False))
    
    # Show what user already rated
    print(f"\n{'='*60}")
    print(f"User {user_id}'s Top Rated Movies")
    print(f"{'='*60}\n")
    
    user_ratings = df[df['userID'] == user_id].merge(
        item_features_df[['itemID', 'movie_title', 'genre']],
        on='itemID'
    ).sort_values('rating', ascending=False).head(10)
    
    print(user_ratings[['movie_title', 'genre', 'rating']].to_string(index=False))
    
    print(f"\n{'='*60}")
    print("✓ Complete!")
    print(f"{'='*60}\n")
    
    return results, item_features_df


if __name__ == "__main__":
    results, item_features_df = main()