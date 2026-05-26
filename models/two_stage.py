"""
Two-Stage Recommender System:
1. NCF: Generate top-100 candidate items
2. Ranking Model: Re-rank to get final top-10

User → NCF → Top 100 → Feature Extraction → Ranking Model → Top 10
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb


class NCFCandidateGenerator:
    """
    Wrapper around NCF model for candidate generation
    """
    
    def __init__(self, ncf_model, train_df, item_features_df=None):
        """
        Args:
            ncf_model: Trained NCF model
            train_df: Training DataFrame (to exclude already-seen items)
            item_features_df: Optional DataFrame with item features
        """
        self.ncf_model = ncf_model
        self.train_df = train_df
        self.item_features_df = item_features_df
        
        # Build user interaction history
        self.user_history = {}
        for user_id in train_df['user_id'].unique():
            user_items = set(train_df[train_df['user_id'] == user_id]['item_id'])
            self.user_history[user_id] = user_items
        
        # Get all unique items
        self.all_items = sorted(train_df['item_id'].unique())
        
    def get_top_n_candidates(self, user_id, n=100, exclude_seen=True):
        """
        Get top-N candidate items for a user using NCF
        
        Args:
            user_id: User ID
            n: Number of candidates to return
            exclude_seen: Whether to exclude items user has already seen
            
        Returns:
            List of (item_id, ncf_score) tuples
        """
        # Get items to score
        if exclude_seen and user_id in self.user_history:
            candidate_items = [i for i in self.all_items 
                             if i not in self.user_history[user_id]]
        else:
            candidate_items = self.all_items
        
        # Check if user exists in model
        if user_id not in self.ncf_model.user2id:
            # Return random items for cold-start users
            random_items = np.random.choice(candidate_items, 
                                           min(n, len(candidate_items)), 
                                           replace=False)
            return [(item, 0.0) for item in random_items]
        
        # Get NCF scores for all candidate items
        scores = []
        for item_id in candidate_items:
            if item_id in self.ncf_model.item2id:
                score = self.ncf_model.predict(user_id, item_id)
                scores.append((item_id, score))
        
        # Sort by score and return top-N
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:n]


class FeatureExtractor:
    """
    Extract features for ranking model
    """
    
    def __init__(self, train_df, item_features_df=None, user_features_df=None):
        """
        Args:
            train_df: Training DataFrame
            item_features_df: DataFrame with item features (genres, etc.)
            user_features_df: DataFrame with user features (demographics, etc.)
        """
        self.train_df = train_df
        self.item_features_df = item_features_df
        self.user_features_df = user_features_df
        
        # Compute item statistics
        self.item_stats = self._compute_item_stats()
        
        # Compute user statistics
        self.user_stats = self._compute_user_stats()
        
    def _compute_item_stats(self):
        """Compute item popularity and rating statistics"""
        item_stats = self.train_df.groupby('item_id').agg({
            'rating': ['count', 'mean', 'std'],
            'user_id': 'nunique'
        }).reset_index()
        
        item_stats.columns = ['item_id', 'num_ratings', 'avg_rating', 
                             'std_rating', 'num_users']
        
        # Fill NaN std with 0
        item_stats['std_rating'] = item_stats['std_rating'].fillna(0)
        
        return item_stats
    
    def _compute_user_stats(self):
        """Compute user activity statistics"""
        user_stats = self.train_df.groupby('user_id').agg({
            'rating': ['count', 'mean', 'std'],
            'item_id': 'nunique'
        }).reset_index()
        
        user_stats.columns = ['user_id', 'num_ratings', 'avg_rating', 
                             'std_rating', 'num_items']
        
        user_stats['std_rating'] = user_stats['std_rating'].fillna(0)
        
        return user_stats
    
    def extract_features(self, user_id, item_id, ncf_score):
        """
        Extract features for a user-item pair
        
        Args:
            user_id: User ID
            item_id: Item ID
            ncf_score: Score from NCF model
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        # 1. NCF score (most important!)
        features['ncf_score'] = ncf_score
        
        # 2. Item features
        item_info = self.item_stats[self.item_stats['item_id'] == item_id]
        if not item_info.empty:
            features['item_popularity'] = item_info['num_ratings'].values[0]
            features['item_avg_rating'] = item_info['avg_rating'].values[0]
            features['item_std_rating'] = item_info['std_rating'].values[0]
            features['item_num_users'] = item_info['num_users'].values[0]
        else:
            features['item_popularity'] = 0
            features['item_avg_rating'] = 3.0
            features['item_std_rating'] = 0
            features['item_num_users'] = 0
        
        # 3. User features
        user_info = self.user_stats[self.user_stats['user_id'] == user_id]
        if not user_info.empty:
            features['user_activity'] = user_info['num_ratings'].values[0]
            features['user_avg_rating'] = user_info['avg_rating'].values[0]
            features['user_std_rating'] = user_info['std_rating'].values[0]
        else:
            features['user_activity'] = 0
            features['user_avg_rating'] = 3.0
            features['user_std_rating'] = 0
        
        # 4. Item genre features (if available)
        if self.item_features_df is not None:
            item_row = self.item_features_df[self.item_features_df['itemID'] == item_id]
            if not item_row.empty:
                # Add genre one-hot encoding
                genre_cols = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy',
                             'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 
                             'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 
                             'Thriller', 'War', 'Western']
                
                for genre in genre_cols:
                    if genre in item_row.columns:
                        features[f'genre_{genre}'] = item_row[genre].values[0]
        
        # 5. User demographics (if available)
        if self.user_features_df is not None:
            user_row = self.user_features_df[self.user_features_df['userID'] == user_id]
            if not user_row.empty:
                if 'age' in user_row.columns:
                    features['user_age'] = user_row['age'].values[0]
                if 'gender' in user_row.columns:
                    features['user_gender'] = 1 if user_row['gender'].values[0] == 'M' else 0
        
        return features
    
    def extract_batch_features(self, user_item_pairs):
        """
        Extract features for multiple user-item pairs
        
        Args:
            user_item_pairs: List of (user_id, item_id, ncf_score) tuples
            
        Returns:
            DataFrame with features
        """
        features_list = []
        
        for user_id, item_id, ncf_score in user_item_pairs:
            features = self.extract_features(user_id, item_id, ncf_score)
            features['user_id'] = user_id
            features['item_id'] = item_id
            features_list.append(features)
        
        return pd.DataFrame(features_list)


class RankingModel:
    """
    Ranking model to re-rank top-100 candidates
    """
    
    def __init__(self, model_type='xgboost'):
        """
        Args:
            model_type: 'xgboost', 'lightgbm', 'rf', 'gbm', or 'lr'
        """
        self.model_type = model_type
        self.model = None
        self.feature_columns = None
        
    def _init_model(self):
        """Initialize the ranking model"""
        if self.model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
        elif self.model_type == 'lightgbm':
            self.model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
        elif self.model_type == 'rf':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        elif self.model_type == 'gbm':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
        elif self.model_type == 'lr':
            self.model = LogisticRegression(random_state=42, max_iter=1000)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, X_train, y_train):
        """
        Train the ranking model
        
        Args:
            X_train: Feature DataFrame
            y_train: Labels (1 for positive, 0 for negative)
        """
        self._init_model()
        
        # Store feature columns
        self.feature_columns = [col for col in X_train.columns 
                               if col not in ['user_id', 'item_id']]
        
        print(f"\n{'='*60}")
        print(f"Training Ranking Model ({self.model_type})")
        print(f"{'='*60}")
        print(f"Features: {len(self.feature_columns)}")
        print(f"Training samples: {len(X_train):,}")
        print(f"Positive samples: {y_train.sum():,}")
        print(f"Negative samples: {(y_train == 0).sum():,}\n")
        
        # Train
        self.model.fit(X_train[self.feature_columns], y_train)
        
        print(f"✓ Ranking model trained!\n")
        
        # Feature importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            feature_imp = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print("Top 10 Most Important Features:")
            print(feature_imp.head(10).to_string(index=False))
            print()
        
        return self
    
    def predict_proba(self, X):
        """
        Predict probability of positive interaction
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of probabilities
        """
        return self.model.predict_proba(X[self.feature_columns])[:, 1]
    
    def predict(self, X):
        """
        Predict binary labels
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of predictions
        """
        return self.model.predict(X[self.feature_columns])


class TwoStageRecommender:
    """
    Complete two-stage recommender system
    """
    
    def __init__(self, ncf_model, ranking_model, feature_extractor, 
                 candidate_generator):
        """
        Args:
            ncf_model: Trained NCF model
            ranking_model: Trained ranking model
            feature_extractor: FeatureExtractor instance
            candidate_generator: NCFCandidateGenerator instance
        """
        self.ncf_model = ncf_model
        self.ranking_model = ranking_model
        self.feature_extractor = feature_extractor
        self.candidate_generator = candidate_generator
    
    def recommend(self, user_id, n_candidates=100, top_k=10):
        """
        Get top-K recommendations for a user
        
        Args:
            user_id: User ID
            n_candidates: Number of candidates from NCF (default 100)
            top_k: Final number of recommendations (default 10)
            
        Returns:
            DataFrame with top-K recommendations
        """
        # Stage 1: Get top-N candidates from NCF
        candidates = self.candidate_generator.get_top_n_candidates(
            user_id, 
            n=n_candidates
        )
        
        if not candidates:
            return pd.DataFrame(columns=['item_id', 'ncf_score', 'ranking_score', 'final_rank'])
        
        # Stage 2: Extract features for ranking
        user_item_pairs = [(user_id, item_id, ncf_score) 
                          for item_id, ncf_score in candidates]
        
        features_df = self.feature_extractor.extract_batch_features(user_item_pairs)
        
        # Stage 3: Re-rank with ranking model
        ranking_scores = self.ranking_model.predict_proba(features_df)
        
        # Combine results
        results = pd.DataFrame({
            'item_id': features_df['item_id'],
            'ncf_score': [score for _, score in candidates],
            'ranking_score': ranking_scores
        })
        
        # Sort by ranking score and get top-K
        results = results.sort_values('ranking_score', ascending=False).head(top_k)
        results['final_rank'] = range(1, len(results) + 1)
        
        return results.reset_index(drop=True)


def prepare_ranking_training_data(ncf_model, train_df, test_df, 
                                  feature_extractor, n_candidates=100):
    """
    Prepare training data for ranking model
    
    For each user in test set:
    - Get top-100 from NCF
    - Label them as positive (if in test) or negative
    - Extract features
    
    Args:
        ncf_model: Trained NCF model
        train_df: Training DataFrame
        test_df: Test DataFrame
        feature_extractor: FeatureExtractor instance
        n_candidates: Number of candidates from NCF
        
    Returns:
        X_train: Feature DataFrame
        y_train: Labels
    """
    candidate_gen = NCFCandidateGenerator(ncf_model, train_df)
    
    all_features = []
    all_labels = []
    
    print(f"\n{'='*60}")
    print("Preparing Ranking Model Training Data")
    print(f"{'='*60}\n")
    
    # Get test interactions
    test_interactions = set(zip(test_df['user_id'], test_df['item_id']))
    
    users_processed = 0
    for user_id in test_df['user_id'].unique():
        # Get top-N candidates from NCF
        candidates = candidate_gen.get_top_n_candidates(user_id, n=n_candidates)
        
        # Extract features and labels
        for item_id, ncf_score in candidates:
            features = feature_extractor.extract_features(user_id, item_id, ncf_score)
            features['user_id'] = user_id
            features['item_id'] = item_id
            
            # Label: 1 if in test set, 0 otherwise
            label = 1 if (user_id, item_id) in test_interactions else 0
            
            all_features.append(features)
            all_labels.append(label)
        
        users_processed += 1
        if users_processed % 100 == 0:
            print(f"  Processed {users_processed}/{len(test_df['user_id'].unique())} users...")
    
    X_train = pd.DataFrame(all_features)
    y_train = np.array(all_labels)
    
    print(f"\n✓ Data prepared:")
    print(f"  Total samples: {len(X_train):,}")
    print(f"  Positive: {y_train.sum():,}")
    print(f"  Negative: {(y_train == 0).sum():,}")
    print(f"  Features: {len([c for c in X_train.columns if c not in ['user_id', 'item_id']])}\n")
    
    return X_train, y_train


# Example usage
if __name__ == "__main__":
    print("two")