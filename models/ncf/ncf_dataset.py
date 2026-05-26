"""
NCFDataset class compatible with your NCF keras implementation
Handles data loading and negative sampling
"""

import numpy as np
import pandas as pd
import random
from collections import defaultdict

class MovieLensDataset:
    def __init__(self, ratings_df, user2id, item2id, user_features_dict, item_features_dict):
        self.ratings_df = ratings_df
        self.user2id = user2id
        self.item2id = item2id
        self.user_features_dict = user_features_dict
        self.item_features_dict = item_features_dict

    def train_loader(self, batch_size=64):
        user_list = self.ratings_df['user_id'].values
        item_list = self.ratings_df['item_id'].values
        labels = self.ratings_df['rating'].values.astype(np.float32) / 5.0  # normalize to 0-1

        n = len(user_list)
        for i in range(0, n, batch_size):
            yield user_list[i:i+batch_size], item_list[i:i+batch_size], labels[i:i+batch_size]
class NCFDataset:
    """
    Dataset class for NCF that provides train_loader() method
    Compatible with your NCF.fit(data) signature
    """
    
    def __init__(self, train_df, n_negative_samples=4, implicit_threshold=None):
        """
        Args:
            train_df: Training DataFrame with columns ['user_id', 'item_id', 'rating']
            n_negative_samples: Number of negative samples per positive interaction
            implicit_threshold: If set, convert ratings to implicit (e.g., 4 means rating >= 4 → 1, else 0)
        """
        self.train_df = train_df.copy()
        self.n_negative_samples = n_negative_samples
        
        # Convert to implicit if threshold provided
        # if implicit_threshold is not None:
        #     self.train_df['rating'] = (self.train_df['rating'] >= implicit_threshold).astype(int)
        #     # Keep only positive interactions
        #     self.train_df = self.train_df[self.train_df['rating'] == 1]
        # No threshold, keep all ratings
        self.train_df['rating'] = self.train_df['rating'].astype(float)
        
        # Get unique users and items
        all_users = sorted(train_df['user_id'].unique())
        all_items = sorted(train_df['item_id'].unique())
        
        # Create mappings (0-indexed for embeddings)
        self.user2id = {u: idx for idx, u in enumerate(all_users)}
        self.item2id = {i: idx for idx, i in enumerate(all_items)}
        self.id2user = {idx: u for u, idx in self.user2id.items()}
        self.id2item = {idx: i for i, idx in self.item2id.items()}
        
        self.n_users = len(all_users)
        self.n_items = len(all_items)
        
        # Store all items for negative sampling
        self.all_items = all_items
        
        # Create set of user-item interactions for fast lookup
        self.user_item_set = set(zip(train_df['user_id'], train_df['item_id']))
        
        # Create dict of items per user for negative sampling
        self.user_interactions = defaultdict(set)
        for _, row in train_df.iterrows():
            self.user_interactions[row['user_id']].add(row['item_id'])
        
        print(f"\n{'='*60}")
        print("NCF Dataset Initialized")
        print(f"{'='*60}")
        print(f"Users: {self.n_users}")
        print(f"Items: {self.n_items}")
        print(f"Positive interactions: {len(train_df):,}")
        print(f"Negative samples per positive: {n_negative_samples}")
        print(f"Total training samples: {len(train_df) * (1 + n_negative_samples):,}")
        print(f"{'='*60}\n")
    
    def generate_negative_sample(self, user_id):
        """
        Generate one negative sample for a user
        
        Args:
            user_id: User ID (original, not index)
            
        Returns:
            item_id: Negative item ID (item user hasn't interacted with)
        """
        interacted_items = self.user_interactions[user_id]
        
        while True:
            item = random.choice(self.all_items)
            if item not in interacted_items:
                return item
            
    def train_loader(self, batch_size=256):
        training_samples = list(self.train_df[['user_id', 'item_id', 'rating']].itertuples(index=False, name=None))
        random.shuffle(training_samples)

        for i in range(0, len(training_samples), batch_size):
            batch = training_samples[i:i + batch_size]

            user_input = np.array([u for u, i, r in batch])
            item_input = np.array([i for u, i, r in batch])
            ratings = np.array([r for u, i, r in batch], dtype=np.float32)

            yield user_input, item_input, ratings
    def train_loader_implicit(self, batch_size=256):
        """
        Generate training batches with negative sampling
        
        THIS RETURNS ORIGINAL USER/ITEM IDs (not indices)
        Your NCF.fit() will map them to indices
        
        Yields:
            user_input: Array of original user IDs
            item_input: Array of original item IDs  
            labels: Array of labels (1 for positive, 0 for negative)
        """
        # Create all training samples (positive + negative)
        training_samples = []
        
        for _, row in self.train_df.iterrows():
            user_id = row['user_id']
            item_id = row['item_id']
            
            # Positive sample
            training_samples.append((user_id, item_id, 1))
            
            # Negative samples
            for _ in range(self.n_negative_samples):
                neg_item = self.generate_negative_sample(user_id)
                training_samples.append((user_id, neg_item, 0))
        
        # Shuffle
        random.shuffle(training_samples)
        
        # Yield batches
        for i in range(0, len(training_samples), batch_size):
            batch = training_samples[i:i + batch_size]
            
            user_input = np.array([u for u, _, _ in batch])
            item_input = np.array([i for _, i, _ in batch])
            labels = np.array([l for _, _, l in batch], dtype=np.float32)
            
            yield user_input, item_input, labels


# Example usage with your NCF class
if __name__ == "__main__":
    import logging
    from models.ncf.ncf_keras import NCF
    from models.recommenders import load_movielens_100k
    from sklearn.model_selection import train_test_split
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Load data
    df = load_movielens_100k('./ml-100k/u.data')
    
    # Convert to implicit feedback (optional)
    # Keep only high ratings (4 and 5)
    df_implicit = df[df['rating'] >= 4].copy()
    df_implicit['rating'] = 1  # Binary: interacted or not
    
    print(f"Original ratings: {len(df):,}")
    print(f"High ratings (>= 4): {len(df_implicit):,}")
    
    # Train/test split
    train_df, test_df = train_test_split(df_implicit, test_size=0.2, random_state=42)
    
    print(f"\nTrain: {len(train_df):,}")
    print(f"Test: {len(test_df):,}")
    
    # Create NCF dataset
    ncf_data = NCFDataset(
        train_df,
        n_negative_samples=4,  # 4 negative per positive
        implicit_threshold=None  # Already converted to implicit
    )
    
    # Initialize NCF model
    model = NCF(
        n_users=ncf_data.n_users,
        n_items=ncf_data.n_items,
        model_type="NeuMF",
        n_factors=8,
        layer_sizes=[16, 8, 4],
        n_epochs=5,
        batch_size=256,
        learning_rate=0.001,
        verbose=1
    )
    
    # Train model
    print("\n" + "="*60)
    print("Training NCF Model")
    print("="*60 + "\n")
    
    model.fit(ncf_data)
    
    print("\n✓ Training complete!")
    
    # Make a prediction
    user_id = train_df.iloc[0]['user_id']
    item_id = train_df.iloc[0]['item_id']
    
    prediction = model.predict(user_id, item_id)
    print(f"\nExample prediction:")
    print(f"  User: {user_id}, Item: {item_id}")
    print(f"  Predicted score: {prediction:.4f}")