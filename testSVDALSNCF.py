"""
Example usage of the trained recommender models
"""

import numpy as np
import pandas as pd
from models.recommenders import (
    load_movielens_100k,
    ALSSVDRecommender,
    SVDRecommender,
    NCFRecommender,
    create_rating_matrix
)
from sklearn.model_selection import train_test_split


def example_predictions():
    """Show example predictions for all three models"""
    
    # Load data
    df = load_movielens_100k('./ml-100k/u.data')
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    train_matrix, test_matrix = create_rating_matrix(df, train_df, test_df)
    
    # Train ALS (quick training)
    print("\n" + "="*60)
    print("Training ALS Model (Quick)")
    print("="*60)
    als = ALSSVDRecommender(train_matrix, n_factors=10, reg_all=0.1, iterations=10, verbose=False)
    als.fit()
    
    # Train SVD (quick training)
    print("\nTraining SVD Model (Quick)")
    print("="*60)
    svd = SVDRecommender(train_matrix, n_factors=10, lr=0.005, reg=0.05, n_epochs=10, verbose=False)
    svd.fit()
    
    # Example 1: Single prediction
    print("\n" + "="*60)
    print("Example 1: Single Prediction")
    print("="*60)
    
    user_idx = 0  # First user (user_id = 1 in original data)
    item_idx = 0  # First item (item_id = 1 in original data)
    
    als_pred = als.predict(user_idx, item_idx)
    svd_pred = svd.predict(user_idx, item_idx)
    true_rating = train_matrix[user_idx, item_idx] if train_matrix[user_idx, item_idx] > 0 else "N/A"
    
    print(f"User: {user_idx + 1}, Item: {item_idx + 1}")
    print(f"True Rating: {true_rating}")
    print(f"ALS Prediction: {als_pred:.2f}")
    print(f"SVD Prediction: {svd_pred:.2f}")
    
    # Example 2: Get top N recommendations for a user
    print("\n" + "="*60)
    print("Example 2: Top 5 Recommendations for User 1")
    print("="*60)
    
    user_idx = 0
    predictions = als.full_prediction()[user_idx]
    
    # Mask already rated items
    rated_items = train_matrix[user_idx] > 0
    predictions_copy = predictions.copy()
    predictions_copy[rated_items] = -np.inf
    
    # Get top 5
    top_5_items = np.argsort(predictions_copy)[::-1][:5]
    
    print("\nALS Top 5 Recommendations:")
    for rank, item_idx in enumerate(top_5_items, 1):
        print(f"{rank}. Item {item_idx + 1}: Predicted Rating = {predictions[item_idx]:.2f}")
    
    # Example 3: Compare predictions on test set
    print("\n" + "="*60)
    print("Example 3: Compare Predictions on Test Items")
    print("="*60)
    
    test_user_idx = 10
    test_items = np.where(test_matrix[test_user_idx] > 0)[0][:5]
    
    if len(test_items) > 0:
        print(f"\nUser {test_user_idx + 1} - Test Set Predictions:")
        print(f"{'Item':<10} {'True':<10} {'ALS':<10} {'SVD':<10}")
        print("-" * 40)
        
        for item_idx in test_items:
            true = test_matrix[test_user_idx, item_idx]
            als_p = np.clip(als.predict(test_user_idx, item_idx), 1, 5)
            svd_p = np.clip(svd.predict(test_user_idx, item_idx), 1, 5)
            print(f"{item_idx + 1:<10} {true:<10.1f} {als_p:<10.2f} {svd_p:<10.2f}")
    
    # Example 4: Full prediction matrix (just a sample)
    print("\n" + "="*60)
    print("Example 4: Full Prediction Matrix (Sample 5x5)")
    print("="*60)
    
    full_pred = als.full_prediction()[:5, :5]
    print("\nALS Predictions (first 5 users x first 5 items):")
    print(np.round(full_pred, 2))
    
    print("\n" + "="*60)


def ncf_example():
    """Example usage of NCF model"""
    
    print("\n" + "="*60)
    print("NCF Model Example")
    print("="*60 + "\n")
    
    # Load data
    df = load_movielens_100k('./ml-100k/u.data')
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Create mappings
    unique_users = sorted(df['user_id'].unique())
    unique_items = sorted(df['item_id'].unique())
    
    user2id = {uid: idx for idx, uid in enumerate(unique_users)}
    item2id = {iid: idx for idx, iid in enumerate(unique_items)}
    
    # Train NCF
    print("Training NCF Model (Quick)...")
    ncf = NCFRecommender(
        n_users=len(unique_users),
        n_items=len(unique_items),
        model_type="NeuMF",
        n_factors=10,
        layer_sizes=[16, 8, 4,2],
        n_epochs=15,
        batch_size=256,
        learning_rate=0.001,
        verbose=False
    )
    ncf.fit(train_df, user2id, item2id)
    
    # Make predictions
    print("\n" + "="*60)
    print("NCF Single Predictions")
    print("="*60)
    
    sample_test = test_df.head(5)
    print(f"{'User':<10} {'Item':<10} {'True':<10} {'Predicted':<10}")
    print("-" * 40)
    
    for _, row in sample_test.iterrows():
        pred = ncf.predict(row['user_id'], row['item_id'])
        print(f"{row['user_id']:<10} {row['item_id']:<10} {row['rating']:<10.1f} {pred:<10.2f}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    # Run examples
    example_predictions()
    ncf_example()