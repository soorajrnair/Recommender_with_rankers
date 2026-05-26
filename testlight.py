"""
LightGBM Ranking System from Scratch
Complete implementation with LambdaRank for Learning-to-Rank
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score
from collections import defaultdict
import random


class LightGBMRankingSystem:
    """
    Complete LightGBM LambdaRank implementation for recommendation
    """
    
    def __init__(self, objective='lambdarank', metric='ndcg', 
                 learning_rate=0.1, num_leaves=31, n_estimators=100):
        """
        Args:
            objective: 'lambdarank', 'rank_xendcg', or 'pairwise'
            metric: 'ndcg', 'map', or 'auc'
            learning_rate: Learning rate
            num_leaves: Max number of leaves in tree
            n_estimators: Number of boosting rounds
        """
        self.objective = objective
        self.metric = metric
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.n_estimators = n_estimators
        self.model = None
        self.feature_names = None
        
    def prepare_training_data(self, interactions_df, negative_ratio=4):
        """
        Prepare training data for ranking
        
        For each user:
        - Positive items (interacted)
        - Negative items (not interacted, sampled)
        
        Args:
            interactions_df: DataFrame with ['user_id', 'item_id', 'rating']
            negative_ratio: Number of negative samples per positive
            
        Returns:
            X: Features
            y: Labels (relevance scores)
            groups: Number of items per user (query)
        """
        print("\n" + "="*60)
        print("Preparing Training Data for LightGBM Ranking")
        print("="*60)
        
        # Build user-item interaction map
        user_items = defaultdict(set)
        for _, row in interactions_df.iterrows():
            user_items[row['user_id']].add(row['item_id'])
        
        # Get all items
        all_items = set(interactions_df['item_id'].unique())
        
        # Compute item statistics
        item_stats = self._compute_item_features(interactions_df)
        user_stats = self._compute_user_features(interactions_df)
        
        # Prepare training samples
        features_list = []
        labels_list = []
        groups_list = []
        
        for user_id, pos_items in user_items.items():
            user_features = user_stats[user_stats['user_id'] == user_id]
            
            if user_features.empty:
                continue
            
            user_feature_dict = user_features.iloc[0].to_dict()
            
            # Positive samples
            pos_samples = []
            for item_id in pos_items:
                features = self._extract_features(
                    user_id, item_id, 
                    user_feature_dict, item_stats
                )
                pos_samples.append((features, 1))  # Label = 1 (relevant)
            
            # Negative samples
            neg_items = list(all_items - pos_items)
            n_neg = min(len(pos_items) * negative_ratio, len(neg_items))
            neg_items_sample = random.sample(neg_items, n_neg)
            
            neg_samples = []
            for item_id in neg_items_sample:
                features = self._extract_features(
                    user_id, item_id,
                    user_feature_dict, item_stats
                )
                neg_samples.append((features, 0))  # Label = 0 (not relevant)
            
            # Combine positive and negative
            all_samples = pos_samples + neg_samples
            
            # Add to lists
            for features, label in all_samples:
                features_list.append(features)
                labels_list.append(label)
            
            # Group size (number of items for this user)
            groups_list.append(len(all_samples))
        
        # Convert to arrays
        X = pd.DataFrame(features_list)
        y = np.array(labels_list)
        groups = np.array(groups_list)
        
        self.feature_names = X.columns.tolist()
        
        print(f"\n✓ Training data prepared:")
        print(f"  Total samples: {len(X):,}")
        print(f"  Positive: {y.sum():,}")
        print(f"  Negative: {(y == 0).sum():,}")
        print(f"  Features: {len(self.feature_names)}")
        print(f"  Query groups: {len(groups)}")
        print(f"  Avg items per user: {groups.mean():.1f}")
        
        return X, y, groups
    
    def _compute_item_features(self, df):
        """Compute item-level statistics"""
        item_stats = df.groupby('item_id').agg({
            'rating': ['count', 'mean', 'std'],
            'user_id': 'nunique'
        }).reset_index()
        
        item_stats.columns = ['item_id', 'item_count', 'item_avg_rating', 
                             'item_std_rating', 'item_num_users']
        
        item_stats['item_std_rating'] = item_stats['item_std_rating'].fillna(0)
        
        return item_stats
    
    def _compute_user_features(self, df):
        """Compute user-level statistics"""
        user_stats = df.groupby('user_id').agg({
            'rating': ['count', 'mean', 'std'],
            'item_id': 'nunique'
        }).reset_index()
        
        user_stats.columns = ['user_id', 'user_count', 'user_avg_rating',
                             'user_std_rating', 'user_num_items']
        
        user_stats['user_std_rating'] = user_stats['user_std_rating'].fillna(0)
        
        return user_stats
    
    def _extract_features(self, user_id, item_id, user_features, item_stats):
        """Extract features for a user-item pair"""
        features = {}
        
        # User features
        features['user_activity'] = user_features.get('user_count', 0)
        features['user_avg_rating'] = user_features.get('user_avg_rating', 3.0)
        features['user_std_rating'] = user_features.get('user_std_rating', 0)
        
        # Item features
        item_info = item_stats[item_stats['item_id'] == item_id]
        if not item_info.empty:
            features['item_popularity'] = item_info['item_count'].values[0]
            features['item_avg_rating'] = item_info['item_avg_rating'].values[0]
            features['item_std_rating'] = item_info['item_std_rating'].values[0]
            features['item_num_users'] = item_info['item_num_users'].values[0]
        else:
            features['item_popularity'] = 0
            features['item_avg_rating'] = 3.0
            features['item_std_rating'] = 0
            features['item_num_users'] = 0
        
        # Interaction features
        features['user_item_match'] = (
            features['user_avg_rating'] * features['item_avg_rating']
        )
        
        return features
    
    def fit(self, X, y, groups, eval_set=None):
        """
        Train LightGBM ranking model
        
        Args:
            X: Feature matrix
            y: Labels (relevance scores)
            groups: Query group sizes
            eval_set: Optional (X_val, y_val, groups_val) for validation
        """
        print("\n" + "="*60)
        print("Training LightGBM Ranker")
        print("="*60)
        
        # Create dataset
        train_data = lgb.Dataset(
            X, 
            label=y,
            group=groups,
            feature_name=self.feature_names
        )
        
        # Validation set
        valid_sets = [train_data]
        valid_names = ['train']
        
        if eval_set is not None:
            X_val, y_val, groups_val = eval_set
            val_data = lgb.Dataset(
                X_val,
                label=y_val,
                group=groups_val,
                reference=train_data
            )
            valid_sets.append(val_data)
            valid_names.append('valid')
        
        # Parameters
        params = {
            'objective': self.objective,
            'metric': self.metric,
            'learning_rate': self.learning_rate,
            'num_leaves': self.num_leaves,
            'verbose': -1,
            'seed': 42
        }
        
        print(f"\nParameters:")
        for k, v in params.items():
            print(f"  {k}: {v}")
        
        # Train
        print(f"\nTraining for {self.n_estimators} rounds...")
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=[
                lgb.log_evaluation(period=10),
                lgb.early_stopping(stopping_rounds=20, verbose=False)
            ]
        )
        
        print("\n✓ Training complete!")
        
        # Feature importance
        self._print_feature_importance()
        
        return self
    
    def _print_feature_importance(self):
        """Print top feature importances"""
        if self.model is None:
            return
        
        importance = self.model.feature_importance(importance_type='gain')
        feature_imp = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("\n" + "="*60)
        print("Top 10 Feature Importances")
        print("="*60)
        print(feature_imp.head(10).to_string(index=False))
    
    def predict(self, X):
        """
        Predict ranking scores
        
        Args:
            X: Feature matrix
            
        Returns:
            Ranking scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        return self.model.predict(X)
    
    def rank_items(self, user_id, candidate_items, item_stats, user_stats):
        """
        Rank candidate items for a user
        
        Args:
            user_id: User ID
            candidate_items: List of item IDs to rank
            item_stats: Item statistics DataFrame
            user_stats: User statistics DataFrame
            
        Returns:
            List of (item_id, score) sorted by score
        """
        # Get user features
        user_info = user_stats[user_stats['user_id'] == user_id]
        
        if user_info.empty:
            # Cold start user
            user_feature_dict = {
                'user_count': 0,
                'user_avg_rating': 3.0,
                'user_std_rating': 0
            }
        else:
            user_feature_dict = user_info.iloc[0].to_dict()
        
        # Extract features for all candidates
        features_list = []
        for item_id in candidate_items:
            features = self._extract_features(
                user_id, item_id,
                user_feature_dict, item_stats
            )
            features_list.append(features)
        
        X = pd.DataFrame(features_list)
        
        # Predict scores
        scores = self.predict(X)
        
        # Sort by score
        item_scores = list(zip(candidate_items, scores))
        item_scores.sort(key=lambda x: x[1], reverse=True)
        
        return item_scores
    
    def save_model(self, filepath):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save!")
        
        self.model.save_model(filepath)
        print(f"\n✓ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model from file"""
        self.model = lgb.Booster(model_file=filepath)
        print(f"\n✓ Model loaded from {filepath}")


def evaluate_ranking(model, X_test, y_test, groups_test, k=10):
    """
    Evaluate ranking model
    
    Args:
        model: Trained LightGBM ranker
        X_test: Test features
        y_test: Test labels
        groups_test: Test query groups
        k: Cutoff for NDCG@k
        
    Returns:
        Dictionary with metrics
    """
    print("\n" + "="*60)
    print(f"Evaluating Ranking Model (NDCG@{k})")
    print("="*60)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Compute NDCG per query
    ndcg_scores = []
    start_idx = 0
    
    for group_size in groups_test:
        end_idx = start_idx + group_size
        
        y_true_group = y_test[start_idx:end_idx]
        y_pred_group = y_pred[start_idx:end_idx]
        
        # NDCG requires at least 2 items
        if len(y_true_group) >= 2:
            # Reshape for ndcg_score
            ndcg = ndcg_score(
                [y_true_group], 
                [y_pred_group],
                k=k
            )
            ndcg_scores.append(ndcg)
        
        start_idx = end_idx
    
    avg_ndcg = np.mean(ndcg_scores)
    
    print(f"\nNDCG@{k}: {avg_ndcg:.4f}")
    print(f"Queries evaluated: {len(ndcg_scores)}")
    
    return {'ndcg@k': avg_ndcg, 'num_queries': len(ndcg_scores)}


# ============================================
# COMPLETE EXAMPLE
# ============================================

def main():
    """Complete example of LightGBM ranking system"""
    
    from models.recommenders import load_movielens_100k
    
    print("\n" + "="*60)
    print("LightGBM Ranking System - Complete Pipeline")
    print("="*60)
    
    # 1. Load data
    print("\n1. Loading data...")
    df = load_movielens_100k('./ml-100k/u.data')
    
    df, item_features_df, user_features_df = load_movielens_100k('./ml-100k/u.data')
# Now df is a DataFrame ✅

    df_implicit = df[df['rating'] >= 4].copy()  # ✅ Works!
    df_implicit['rating'] = 1
    
    print(f"   Positive interactions: {len(df_implicit):,}")
    
    # 2. Train/test split
    train_df, test_df = train_test_split(
        df_implicit, 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"   Train: {len(train_df):,}")
    print(f"   Test: {len(test_df):,}")
    
    # 3. Initialize ranker
    print("\n2. Initializing LightGBM Ranker...")
    ranker = LightGBMRankingSystem(
        objective='lambdarank',  # or 'rank_xendcg'
        metric='ndcg',
        learning_rate=0.1,
        num_leaves=31,
        n_estimators=100
    )
    
    # 4. Prepare training data
    print("\n3. Preparing training data...")
    X_train, y_train, groups_train = ranker.prepare_training_data(
        train_df, 
        negative_ratio=4
    )
    
    # 5. Prepare test data
    print("\n4. Preparing test data...")
    X_test, y_test, groups_test = ranker.prepare_training_data(
        test_df,
        negative_ratio=4
    )
    
    # 6. Train model
    print("\n5. Training model...")
    ranker.fit(
        X_train, y_train, groups_train,
        eval_set=(X_test, y_test, groups_test)
    )
    
    # 7. Evaluate
    print("\n6. Evaluating...")
    metrics = evaluate_ranking(
        ranker, 
        X_test, y_test, groups_test,
        k=10
    )
    
    # 8. Example: Rank items for a user
    print("\n" + "="*60)
    print("7. Example: Ranking Items for User 1")
    print("="*60)
    
    user_id = 1
    
    # Get user's seen items
    seen_items = set(train_df[train_df['user_id'] == user_id]['item_id'])
    
    # Get candidate items (unseen)
    all_items = set(df_implicit['item_id'].unique())
    candidate_items = list(all_items - seen_items)[:100]  # Top 100 candidates
    
    # Compute statistics
    item_stats = ranker._compute_item_features(train_df)
    user_stats = ranker._compute_user_features(train_df)
    
    # Rank items
    ranked_items = ranker.rank_items(
        user_id, 
        candidate_items,
        item_stats,
        user_stats
    )
    
    print(f"\nTop 10 ranked items for User {user_id}:")
    print(f"{'Rank':<6} {'Item ID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (item_id, score) in enumerate(ranked_items[:10], 1):
        print(f"{rank:<6} {item_id:<10} {score:<10.4f}")
    
    # 9. Save model
    print("\n8. Saving model...")
    ranker.save_model('./lightgbm_ranker.txt')
    
    print("\n" + "="*60)
    print("✓ Complete!")
    print("="*60)
    
    return ranker, metrics


if __name__ == "__main__":
    ranker, metrics = main()