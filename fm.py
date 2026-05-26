"""
Complete LightFM Factorization Machine example with MovieLens 100K
Including genre-based item features and user demographic features
"""

import numpy as np
import pandas as pd
from datasets.movielens_loader import load_pandas_df, prepare_lightfm_data, get_genre_statistics
from sklearn.model_selection import train_test_split
from scipy.sparse import coo_matrix
import warnings
warnings.filterwarnings('ignore')

# Try importing LightFM
try:
    from lightfm import LightFM
    from lightfm.evaluation import precision_at_k, auc_score, recall_at_k
    from lightfm.data import Dataset
    LIGHTFM_AVAILABLE = True
except ImportError:
    print("LightFM not installed. Install with: pip install lightfm")
    LIGHTFM_AVAILABLE = False


def create_lightfm_dataset(df, item_features_df, user_features_df):
    """
    Create LightFM Dataset object with user and item features
    
    Args:
        df: Ratings DataFrame
        item_features_df: Item features DataFrame with genres
        user_features_df: User demographics DataFrame
        
    Returns:
        dataset: LightFM Dataset object
        interactions: Interaction matrix
        item_features: Item feature matrix
        user_features: User feature matrix
    """
    
    # Initialize Dataset
    dataset = Dataset()
    
    # Fit users and items
    dataset.fit(
        users=df['userID'].unique(),
        items=df['itemID'].unique()
    )
    
    # Prepare item features (genres)
    genre_columns = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
    ]
    
    # Create item features as tuples (itemID, [genre1, genre2, ...])
    item_features_list = []
    for _, row in item_features_df.iterrows():
        item_id = row['itemID']
        genres = [genre for genre in genre_columns if row[genre] == 1]
        if genres:
            item_features_list.append((item_id, genres))
    
    # Fit item features
    all_item_features = set()
    for _, features in item_features_list:
        all_item_features.update(features)
    
    dataset.fit_partial(items=None, item_features=list(all_item_features))
    
    # Prepare user features (demographics)
    user_features_list = []
    for _, row in user_features_df.iterrows():
        user_id = row['userID']
        features = [
            f"gender:{row['gender']}",
            f"occupation:{row['occupation']}",
            f"age_group:{row['age'] // 10 * 10}"  # Age buckets: 20s, 30s, etc.
        ]
        user_features_list.append((user_id, features))
    
    # Fit user features
    all_user_features = set()
    for _, features in user_features_list:
        all_user_features.update(features)
    
    dataset.fit_partial(users=None, user_features=list(all_user_features))
    
    # Build interaction matrix
    interactions, _ = dataset.build_interactions(
        ((row['userID'], row['itemID'], row['rating']) for _, row in df.iterrows())
    )
    
    # Build feature matrices
    item_features = dataset.build_item_features(item_features_list)
    user_features = dataset.build_user_features(user_features_list)
    
    print(f"\n{'='*60}")
    print("LightFM Dataset Created")
    print(f"{'='*60}")
    print(f"Interactions shape: {interactions.shape}")
    print(f"Number of ratings: {interactions.nnz:,}")
    print(f"Item features shape: {item_features.shape}")
    print(f"User features shape: {user_features.shape}")
    print(f"Number of item features: {len(all_item_features)}")
    print(f"Number of user features: {len(all_user_features)}")
    print(f"{'='*60}\n")
    
    return dataset, interactions, item_features, user_features


def train_lightfm_models(train_interactions, test_interactions, 
                         item_features=None, user_features=None):
    """
    Train multiple LightFM models with different loss functions
    
    Args:
        train_interactions: Training interaction matrix
        test_interactions: Test interaction matrix
        item_features: Item feature matrix (optional)
        user_features: User feature matrix (optional)
        
    Returns:
        Dictionary of trained models
    """
    
    models = {}
    
    # Model configurations
    configs = {
        'WARP': {
            'loss': 'warp',
            'no_components': 30,
            'learning_rate': 0.05,
            'epochs': 20
        },
        'BPR': {
            'loss': 'bpr',
            'no_components': 30,
            'learning_rate': 0.05,
            'epochs': 20
        },
        'Logistic': {
            'loss': 'logistic',
            'no_components': 30,
            'learning_rate': 0.05,
            'epochs': 20
        },
        'WARP_with_features': {
            'loss': 'warp',
            'no_components': 50,
            'learning_rate': 0.05,
            'epochs': 30,
            'use_features': True
        }
    }
    
    for model_name, config in configs.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name} Model")
        print(f"{'='*60}")
        
        use_features = config.pop('use_features', False)
        epochs = config.pop('epochs')
        
        model = LightFM(**config)
        
        # Train with or without features
        if use_features and item_features is not None and user_features is not None:
            print(f"Training with item and user features...")
            for epoch in range(epochs):
                model.fit_partial(
                    train_interactions,
                    item_features=item_features,
                    user_features=user_features,
                    epochs=1
                )
                
                if (epoch + 1) % 5 == 0:
                    train_auc = auc_score(
                        model, train_interactions,
                        item_features=item_features,
                        user_features=user_features
                    ).mean()
                    test_auc = auc_score(
                        model, test_interactions,
                        train_interactions=train_interactions,
                        item_features=item_features,
                        user_features=user_features
                    ).mean()
                    print(f"Epoch {epoch+1}: Train AUC = {train_auc:.4f}, Test AUC = {test_auc:.4f}")
        else:
            print(f"Training without features...")
            for epoch in range(epochs):
                model.fit_partial(train_interactions, epochs=1)
                
                if (epoch + 1) % 5 == 0:
                    train_auc = auc_score(model, train_interactions).mean()
                    test_auc = auc_score(
                        model, test_interactions,
                        train_interactions=train_interactions
                    ).mean()
                    print(f"Epoch {epoch+1}: Train AUC = {train_auc:.4f}, Test AUC = {test_auc:.4f}")
        
        models[model_name] = {
            'model': model,
            'use_features': use_features
        }
    
    return models


def evaluate_models(models, train_interactions, test_interactions,
                    item_features=None, user_features=None, k=10):
    """
    Evaluate all models on multiple metrics
    
    Args:
        models: Dictionary of trained models
        train_interactions: Training interaction matrix
        test_interactions: Test interaction matrix
        item_features: Item feature matrix
        user_features: User feature matrix
        k: Top-K for precision/recall
        
    Returns:
        DataFrame with evaluation results
    """
    
    results = []
    
    print(f"\n{'='*60}")
    print(f"Evaluating Models (Top-{k})")
    print(f"{'='*60}\n")
    
    for model_name, model_info in models.items():
        model = model_info['model']
        use_features = model_info['use_features']
        
        if use_features and item_features is not None and user_features is not None:
            train_precision = precision_at_k(
                model, train_interactions, k=k,
                item_features=item_features,
                user_features=user_features
            ).mean()
            
            test_precision = precision_at_k(
                model, test_interactions, k=k,
                train_interactions=train_interactions,
                item_features=item_features,
                user_features=user_features
            ).mean()
            
            train_recall = recall_at_k(
                model, train_interactions, k=k,
                item_features=item_features,
                user_features=user_features
            ).mean()
            
            test_recall = recall_at_k(
                model, test_interactions, k=k,
                train_interactions=train_interactions,
                item_features=item_features,
                user_features=user_features
            ).mean()
            
            train_auc = auc_score(
                model, train_interactions,
                item_features=item_features,
                user_features=user_features
            ).mean()
            
            test_auc = auc_score(
                model, test_interactions,
                train_interactions=train_interactions,
                item_features=item_features,
                user_features=user_features
            ).mean()
        else:
            train_precision = precision_at_k(model, train_interactions, k=k).mean()
            test_precision = precision_at_k(
                model, test_interactions, k=k,
                train_interactions=train_interactions
            ).mean()
            
            train_recall = recall_at_k(model, train_interactions, k=k).mean()
            test_recall = recall_at_k(
                model, test_interactions, k=k,
                train_interactions=train_interactions
            ).mean()
            
            train_auc = auc_score(model, train_interactions).mean()
            test_auc = auc_score(
                model, test_interactions,
                train_interactions=train_interactions
            ).mean()
        
        results.append({
            'Model': model_name,
            'Train Precision@K': train_precision,
            'Test Precision@K': test_precision,
            'Train Recall@K': train_recall,
            'Test Recall@K': test_recall,
            'Train AUC': train_auc,
            'Test AUC': test_auc
        })
        
        print(f"{model_name}:")
        print(f"  Test Precision@{k}: {test_precision:.4f}")
        print(f"  Test Recall@{k}: {test_recall:.4f}")
        print(f"  Test AUC: {test_auc:.4f}\n")
    
    results_df = pd.DataFrame(results)
    
    print(f"{'='*60}")
    print("Summary Table")
    print(f"{'='*60}\n")
    print(results_df.to_string(index=False))
    print(f"\n{'='*60}\n")
    
    return results_df


def get_recommendations(model, user_id, item_features_df, 
                       item_features=None, user_features=None, 
                       n_recommendations=10):
    """
    Get top-N recommendations for a user
    
    Args:
        model: Trained LightFM model
        user_id: User ID to get recommendations for
        item_features_df: DataFrame with item information
        item_features: Item feature matrix
        user_features: User feature matrix
        n_recommendations: Number of recommendations
        
    Returns:
        DataFrame with recommendations
    """
    
    n_items = item_features_df['itemID'].max()
    
    # Get predictions for all items
    if item_features is not None and user_features is not None:
        scores = model.predict(
            user_id - 1,  # 0-indexed
            np.arange(n_items),
            item_features=item_features,
            user_features=user_features
        )
    else:
        scores = model.predict(
            user_id - 1,
            np.arange(n_items)
        )
    
    # Get top N items
    top_items = np.argsort(-scores)[:n_recommendations] + 1  # Back to 1-indexed
    
    # Get movie information
    recommendations = item_features_df[
        item_features_df['itemID'].isin(top_items)
    ][['itemID', 'movie_title', 'genre']].copy()
    
    # Add scores
    score_dict = {item_id: scores[item_id - 1] for item_id in top_items}
    recommendations['score'] = recommendations['itemID'].map(score_dict)
    recommendations = recommendations.sort_values('score', ascending=False)
    
    return recommendations


def main():
    """Main function to run complete LightFM pipeline"""
    
    if not LIGHTFM_AVAILABLE:
        print("Please install LightFM: pip install lightfm")
        return
    
    print("\n" + "="*60)
    print("LightFM Factorization Machine - MovieLens 100K")
    print("="*60)
    
    # Load data
    df, item_features_df, user_features_df = load_pandas_df(
        data_path='./ml-100k',
        size='100k',
        genres_col='genre',
        header=["userID", "itemID", "rating"]
    )
    
    # Get genre statistics
    get_genre_statistics(item_features_df)
    
    # Create LightFM dataset
    dataset, interactions, item_features, user_features = create_lightfm_dataset(
        df, item_features_df, user_features_df
    )
    
    # Split into train/test (80/20)
    # For LightFM, we need to create separate interaction matrices
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print(f"Train set: {len(train_df):,} ratings")
    print(f"Test set: {len(test_df):,} ratings\n")
    
    # Build train and test interaction matrices
    train_interactions, _ = dataset.build_interactions(
        ((row['userID'], row['itemID'], row['rating']) for _, row in train_df.iterrows())
    )
    
    test_interactions, _ = dataset.build_interactions(
        ((row['userID'], row['itemID'], row['rating']) for _, row in test_df.iterrows())
    )
    
    # Train models
    models = train_lightfm_models(
        train_interactions, 
        test_interactions,
        item_features=item_features,
        user_features=user_features
    )
    
    # Evaluate models
    results_df = evaluate_models(
        models,
        train_interactions,
        test_interactions,
        item_features=item_features,
        user_features=user_features,
        k=10
    )
    
    # Example recommendations
    print("\n" + "="*60)
    print("Example: Get Recommendations for User 1")
    print("="*60)
    
    # Use best model (WARP with features)
    best_model = models['WARP_with_features']['model']
    
    recommendations = get_recommendations(
        best_model,
        user_id=1,
        item_features_df=item_features_df,
        item_features=item_features,
        user_features=user_features,
        n_recommendations=10
    )
    
    print(f"\nTop 10 recommendations for User 1:")
    print(recommendations.to_string(index=False))
    
    # Show what user 1 has already rated
    user_1_ratings = df[df['userID'] == 1].merge(
        item_features_df[['itemID', 'movie_title', 'genre']],
        on='itemID'
    ).sort_values('rating', ascending=False)
    
    print(f"\n{'='*60}")
    print("User 1's Top Rated Movies:")
    print(f"{'='*60}\n")
    print(user_1_ratings[['movie_title', 'genre', 'rating']].head(10).to_string(index=False))
    
    print(f"\n{'='*60}")
    print("✓ LightFM Pipeline Complete!")
    print(f"{'='*60}\n")
    
    return models, results_df


if __name__ == "__main__":
    models, results = main()