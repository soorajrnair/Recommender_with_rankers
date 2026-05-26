import numpy as np 
import pandas as pd 
import lightgbm as lgb
from collections import defaultdict 
import random ,os
from sklearn.preprocessing import StandardScaler

class RankingSystem:
    def __init__(self, obj="lambdarank", n_leaves=31,
                  n_estimators=100, learning_rate=0.1, metric ='ndcg',item_metadata_df= None,user_metadata_df = None ):
        self.model=None
        self.obj = obj
        self.n_leaves = n_leaves
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.metric = metric
        self.item_metadata_df = item_metadata_df  # Setting attribute
        self.user_metadata_df = user_metadata_df
        self.feature_names = []

    def compute_item_features(
            self,df, item_metadata_df = None 
    ):
        item_stats = df.groupby('item_id').agg({
            'rating' : ['count', 'mean', 'std'],
            'user_id' : 'nunique'
        }).reset_index()

        item_stats.columns = ['item_id','item_count', 'item_mean', 'item_std','item_users_num']

        item_stats['item_std'] = item_stats['item_std'].fillna(0)

        if item_metadata_df is not None:
            item_stats= item_stats.merge(
                item_metadata_df,
                left_on ='item_id',
                right_on = 'item_id',
                how ='left'
            )
        return item_stats
    
    def compute_user_features(
            self,df, user_metadata_df = None,
    ):
        user_stats = df.groupby('user_id').agg({
            'rating' : ['count', 'mean', 'std'],
            'item_id' : 'nunique'
        }).reset_index()

        user_stats.columns = ['user_id','user_count','user_mean', 'user_std', 'user_items_num']

        user_stats['user_std'] = user_stats['user_std'].fillna(0)

        if user_metadata_df is not None:
            user_stats= user_stats.merge(
                user_metadata_df,
                left_on ='user_id',
                right_on = 'user_id',
                how ='left'
            )
                                    
        return user_stats
    
    def get_user_top_genres(self, user_id, pos_item, item_metadata_df, top_k=5):
        genres = None
        genre_rank = defaultdict(int)
        for item_id in pos_item:
            row = item_metadata_df[item_metadata_df['item_id'] == item_id ]
            if row.empty:
                continue
            genres = str(row['genre'].values[0])
            genre_list = genres.split('|')

            for g in genre_list:
                genre_rank[g] +=1

        top_genre = sorted(genre_rank.items(), key = lambda x:x[1],reverse=True)[:top_k]

        return [g for g,_ in top_genre]

    def extract_features(self, user_id, item_id, user_feature_dict, item_stats, user_top_genres ,genre_boost=3, metadata=False):
        features = {}
        
       
        features['user_activity'] = user_feature_dict.get('user_count', 0)
        features['user_avg_rating'] = user_feature_dict.get('user_mean', 3.0)
        features['user_std_rating'] = user_feature_dict.get('user_std', 0)
        if metadata:
            gender = user_feature_dict.get('gender', 'M')
            features['user_gender'] = 1 if gender == 'M' else 0  

            occupation = user_feature_dict.get('occupation', 'other') 
            occupations = ["administrator", "artist", "doctor", "educator", "engineer",
                        "entertainment", "executive", "healthcare", "homemaker", "lawyer",
                        "librarian", "marketing", "none", "other", "programmer", "retired",
                        "salesman", "scientist", "student", "technician", "writer"]
            
            for occ in occupations:
                features[occ] = 1 if occ == occupation else 0

            zipcode = str(user_feature_dict.get('zip_code', '00000')) 
            features['zip_area'] = int(zipcode[0]) if zipcode and zipcode[0].isdigit() else 0

            features['user_age'] = user_feature_dict.get('age', 30) 

        # Item features
        item_info = item_stats[item_stats['item_id'] == item_id]
        
        if not item_info.empty:
            #features['item_popularity'] = item_info['item_count'].values[0]
            features['item_avg_rating'] = item_info['item_mean'].values[0]
            features['item_std_rating'] = item_info['item_std'].values[0]
            features['item_users_num'] = item_info['item_users_num'].values[0]
            
            if metadata:
                release_date = item_info['release_date'].values[0]  
                try:
                    year = pd.to_datetime(release_date, errors='coerce').year
                    features['release_year'] = year if pd.notna(year) else 1990
                    features['item_age'] = 2026 - features['release_year']
                except:
                    features['release_year'] = 1990
                    features['item_age'] = 36

                genres = ["unknown", "Action", "Adventure", "Animation",
                        "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
                        "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
                        "Thriller", "War", "Western"]
                
                for genre in genres:
                    if genre in item_info.columns:  
                        features[genre] = genre_boost* int(item_info[genre].values[0]) if genre in user_top_genres else int(item_info[genre].values[0])
                    else:
                        features[genre] = 0
        
        else:
           
            #features['item_popularity'] = 0
            features['item_avg_rating'] = 3.0
            features['item_std_rating'] = 0
            features['item_users_num'] = 0
            
            if metadata:
                features['release_year'] = 1990
                features['item_age'] = 36
                
                genres = ["unknown", "Action", "Adventure", "Animation",
                        "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
                        "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
                        "Thriller", "War", "Western"]
                
                for genre in genres:
                    features[genre] = 0

        features['user_item_match'] = features['item_avg_rating'] * features['user_avg_rating']

        return features
    
    def prepare_data (self, interactions_df, negative_ratio:int=4):

        user_item = defaultdict(set)

        for _,row in interactions_df.iterrows():
            user_item[row['user_id']].add(row['item_id'])

        all_items=set(interactions_df['item_id'].unique())

        item_stats = self.compute_item_features(interactions_df, self.item_metadata_df)
        user_stats = self.compute_user_features(interactions_df,  self.user_metadata_df)

        
        features_list = []
        labels_list = []
        groups_list = []

        for user_id, pos_items in user_item.items():
            user_features = user_stats[user_stats['user_id'] == user_id]

            if user_features.empty:
                continue 
            user_top_genres = self.get_user_top_genres(user_id,pos_items,self.item_metadata_df)
            user_feature_dict = user_features.iloc[0].to_dict()
            pos_samples = []

            for item_id in pos_items:
                item_features = self.extract_features(user_id,item_id,user_feature_dict,item_stats,
                                                      user_top_genres,3,metadata=True)
                pos_samples.append((item_features,1))
                
            neg_samples= []
            neg_items = set(all_items - pos_items)
            n_neg = min(len(pos_items)*negative_ratio , len(neg_items))
            neg_items_sample = random.sample(list(neg_items), n_neg)

            for item_id in neg_items_sample:
                item_features = self.extract_features(user_id,item_id,user_feature_dict,item_stats,
                                                      user_top_genres, metadata=True)
                neg_samples.append((item_features,0))

            all_samples = pos_samples + neg_samples

            for feature, label in all_samples :
                features_list.append(feature)
                labels_list.append(label)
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
    
    def _print_feature_importance(self):
        if self.model is None :
            return
        feature_importance = self.model.feature_importance(importance_type='gain')
        feature_imp = pd.DataFrame({
            'feature' :  self.feature_names,
            'importance' : feature_importance
        }).sort_values('importance', ascending=False)
        print("\n" + "="*60)
        print("Top 10 Feature Importances")
        print("="*60)
        print(feature_imp.head(10).to_string(index=False))
    
    def fit(self, X, y, groups, eval_set = None):
        print("//"*30)
        print("LIGHT_GBM")
        print("//"*30)

        train_data = lgb.Dataset(
            data = X,
            label = y,
            group = groups,
            feature_name = self.feature_names,

        )

        valid_sets = [train_data]
        valid_name = ['train']

        if  eval_set is not  None:
            X_val, y_val, group_val = eval_set
            val_data = lgb.Dataset(X_val, y_val, group = group_val, reference = train_data )

            valid_sets.append(val_data)
            valid_name.append('valid')

        params = {
            'objective'     : self.obj,
            'metric'        : self.metric,
            'n_leaves'      : self.n_leaves,
            'learning_rate' : self.learning_rate,
            'verbose'       :-1,
            'seed'          :42
        }


        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_name,
            callbacks=[
                lgb.log_evaluation(period = 10),
                lgb.early_stopping(stopping_rounds=20, verbose=False)
            ]
        )
        self._print_feature_importance()

        return self
    
    def predict_(self,X):

        return self.model.predict(X)
    
    def rank_item(self, user_id, candidate_items,user_stats, item_stats):
        user_info = user_stats[user_stats['user_id'] == user_id]

        if user_info.empty:
            user_feat_dict = {
                'user_count' : 0,
                'user_avg_rating' : 3.0,
                'user_std_rating' : 0
            }

        else:
            user_feat_dict = user_info.iloc[0].to_dict()
        
        features_list = []
        for item_id in candidate_items:
            user_top_genres = self.get_user_top_genres(user_id,candidate_items,self.item_metadata_df)
            features = self.extract_features(user_id,item_id,user_feat_dict,item_stats,user_top_genres,metadata=True)
            features_list.append(features)

        X = pd.DataFrame(features_list)[self.feature_names]

        scores = self.predict_(X)

        item_scores = list (zip(candidate_items,scores))
        item_scores.sort(key =lambda x: x[1], reverse= True)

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

from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score


def evaluate_model(model, X_test, y_test, group_test, k=10):
    y_pred = model.predict(X_test)

    ndcg_scores = []
    start_idx = 0

    for group_size in group_test:
        end_idx = start_idx + group_size

        y_true_group = y_test[start_idx:end_idx]
        y_pred_group = y_pred[start_idx:end_idx]

        ndcg = ndcg_score(
            [y_true_group],[y_pred_group],k=10
        )
        ndcg_scores.append(ndcg)
        start_idx = end_idx

    avg_ndcg =np.mean(ndcg_scores)
    return {'ndcg@k': avg_ndcg, 'num_queries': len(ndcg_scores)}

def load_data(data_path =r'ml-100k\u.data', genres_col ='genre'):
    columns =['user_id', 'item_id', 'rating','timestamp']
    df = pd.read_csv(data_path, sep='\t', names=columns)

    item_file=os.path.join(r'ml-100k\u.item')
    genre_col =["unknown" , "Action" , "Adventure" , "Animation" ,
              "Children" , "Comedy" , "Crime" , "Documentary" , "Drama" , "Fantasy" ,
              "Film-Noir" , "Horror" , "Musical" , "Mystery" , "Romance" ,"Sci-Fi",
              "Thriller" , "War" , "Western"]

    item_col =["item_id" , "movie_title" , "release_date" , "video_release_date" ,
              "IMDb_URL"] + genre_col
    
    item_feat_df = pd.read_csv(item_file, sep='|',names=item_col, encoding='latin_1', engine='python')

    def get_genres(row):
        genres = [genre for genre in genre_col if row[genre] ==1]
        return '|'.join(genres) if genres else 'unknown'
    
    item_feat_df[genres_col] = item_feat_df.apply(get_genres,axis=1)

    user_file = os.path.join(r'ml-100k\u.user')
    user_col = ['user_id', 'age', 'gender', 'occupation', 'zip_code']

    user_feat_df = pd.read_csv(user_file,sep='|', names=user_col)
    return df, item_feat_df, user_feat_df


def get_recommendations(ranker, user_id, train_df, item_metadata_df, 
                       user_metadata_df, top_k=10):
    """
    Get top-K recommendations for a user
    
    Args:
        ranker: Trained RankingSystem
        user_id: User ID
        train_df: Training data (to exclude seen items)
        item_metadata_df: Item metadata
        user_metadata_df: User metadata
        top_k: Number of recommendations
    
    Returns:
        DataFrame with top-K recommendations
    """
    # Get user's seen items
    seen_items = set(train_df[train_df['user_id'] == user_id]['item_id'])
    
    # Get all items
    all_items = set(item_metadata_df['item_id'].unique())
    
    # Candidate items (unseen)
    candidate_items = list(all_items - seen_items)
    
    # Compute statistics
    item_stats = ranker.compute_item_features(train_df, item_metadata_df)
    user_stats = ranker.compute_user_features(train_df, user_metadata_df)
    
    # Get user features
    user_info = user_stats[user_stats['user_id'] == user_id]
    
    if user_info.empty:
        print(f"Warning: User {user_id} not found in training data")
        return pd.DataFrame()
    
    user_feature_dict = user_info.iloc[0].to_dict()
    
    # Extract features for all candidates
    features_list = []
    valid_items = []
    
    for item_id in candidate_items:

        user_top_genres = ranker.get_user_top_genres(user_id,seen_items,ranker.item_metadata_df)
        features = ranker.extract_features(
            user_id, item_id, 
            user_feature_dict, item_stats,user_top_genres,
            metadata=True  # Use metadata features
        )
        features_list.append(features)
        valid_items.append(item_id)
    
    # Predict scores
    X = pd.DataFrame(features_list)[ranker.feature_names]
    scores = ranker.model.predict(X)
    
    # Combine and sort
    results = pd.DataFrame({
        'item_id': valid_items,
        'score': scores
    })
    
    results = results.sort_values('score', ascending=False).head(top_k)
    
    # Add movie details
    results = results.merge(
        item_metadata_df[['item_id', 'movie_title', 'release_date'] + 
                        ["Action", "Comedy", "Drama", "Thriller", "Romance"]],
        on='item_id',
        how='left'
    )
    
    results['rank'] = range(1, len(results) + 1)
    
    return results
 
 
def main():
    """
    Complete pipeline for LightGBM ranking system
    """
    print("\n" + "="*70)
    print(" "*20 + "LightGBM Ranking System")
    print("="*70)
    
    # ========================================
    # 1. LOAD DATA
    # ========================================
    ratings_df, item_metadata_df, user_metadata_df = load_data()
    
    # Convert to implicit feedback (optional)
    print("\n" + "="*60)
    print("Converting to Implicit Feedback")
    print("="*60)
    
    ratings_implicit = ratings_df[ratings_df['rating'] >= 4].copy()
    ratings_implicit['rating'] = 1  # Binary: 1 = positive interaction
    
    print(f"\n✓ Implicit conversion:")
    print(f"  Original ratings: {len(ratings_df):,}")
    print(f"  High ratings (≥4): {len(ratings_implicit):,}")
    print(f"  Conversion rate: {len(ratings_implicit)/len(ratings_df)*100:.1f}%")
    
    # ========================================
    # 2. TRAIN/TEST SPLIT
    # ========================================
    print("\n" + "="*60)
    print("Splitting Data")
    print("="*60)
    
    train_df, test_df = train_test_split(
        ratings_implicit,
        test_size=0.2,
        random_state=42
    )
    
    print(f"\n✓ Data split:")
    print(f"  Train: {len(train_df):,} ({len(train_df)/len(ratings_implicit)*100:.1f}%)")
    print(f"  Test:  {len(test_df):,} ({len(test_df)/len(ratings_implicit)*100:.1f}%)")
    
    # ========================================
    # 3. INITIALIZE RANKING SYSTEM
    # ========================================
    print("\n" + "="*60)
    print("Initializing Ranking System")
    print("="*60)
    
    ranker = RankingSystem(
        obj='lambdarank',
        n_leaves=63,
        n_estimators=200,
        learning_rate=0.05,
        metric='ndcg',item_metadata_df=item_metadata_df,user_metadata_df=user_metadata_df
    )
    
    print("\n✓ Ranker initialized:")
    print(f"  Objective: {ranker.obj}")
    print(f"  Metric: {ranker.metric}")
    print(f"  Learning rate: {ranker.learning_rate}")
    print(f"  Num leaves: {ranker.n_leaves}")
    print(f"  Num estimators: {ranker.n_estimators}")
    
    # ========================================
    # 4. PREPARE TRAINING DATA
    # ========================================
    print("\n" + "="*60)
    print("Preparing Training Data")
    print("="*60)

    X_train, y_train, groups_train = ranker.prepare_data(train_df, negative_ratio=4)

    
    print(f"\n✓ Training data ready")
    
    # ========================================
    # 5. PREPARE TEST DATA
    # ========================================
    print("\n" + "="*60)
    print("Preparing Test Data")
    print("="*60)
    
    X_test, y_test, groups_test = ranker.prepare_data(
        test_df,
        negative_ratio=4
    )
    
    print(f"\n✓ Test data ready")
    
    # ========================================
    # 6. TRAIN MODEL
    # ========================================
    print("\n" + "="*60)
    print("Training Model")
    print("="*60)

    ranker.fit(
        X_train, y_train, groups_train,
        eval_set=(X_test, y_test, groups_test)
    )
    
    print("\n✓ Training complete!")
        # After prepare_data
    print("\nFeature variance check:")
    print(X_train[['user_age', 'Sci-Fi', 'Comedy', 'Drama']].describe())

    # Check if genre features vary
    genre_features = [col for col in X_train.columns if col in ['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Thriller']]
    print("\nGenre feature variance:")
    print(X_train[genre_features].var())
    # ========================================
    # 7. EVALUATE
    # ========================================
    metrics = evaluate_model(
        ranker.model,
        X_test, y_test, groups_test,
        k=10
    )
    
    # ========================================
    # 8. GET RECOMMENDATIONS
    # ========================================
    print("\n" + "="*60)
    print("Example Recommendations")
    print("="*60)
    
    # Example for user 1
    user_id = 1
    
    print(f"\nGenerating recommendations for User {user_id}...")
    
    recommendations = get_recommendations(
        ranker, user_id, train_df,
        item_metadata_df, user_metadata_df,
        top_k=10
    )
    
    print(f"\n{'Rank':<6} {'Movie Title':<45} {'Score':<10} {'Genres'}")
    print("-" * 90)
    
    for _, row in recommendations.iterrows():
        genres = []
        if row.get('Action', 0) == 1: genres.append('Action')
        if row.get('Comedy', 0) == 1: genres.append('Comedy')
        if row.get('Drama', 0) == 1: genres.append('Drama')
        if row.get('Thriller', 0) == 1: genres.append('Thriller')
        if row.get('Romance', 0) == 1: genres.append('Romance')
        
        genre_str = ', '.join(genres[:3]) if genres else 'Other'
        
        print(f"{row['rank']:<6} {row['movie_title'][:44]:<45} "
              f"{row['score']:<10.4f} {genre_str}")
    
    # ========================================
    # 9. SHOW USER HISTORY
    # ========================================
    print("\n" + "="*60)
    print(f"User {user_id}'s Watch History (Training Set)")
    print("="*60)
    
    user_history = train_df[train_df['user_id'] == user_id].merge(
        item_metadata_df[['item_id', 'movie_title']],
        on='item_id',
        how='left'
    )
    
    print(f"\nMovies watched: {len(user_history)}")
    for i, (_, row) in enumerate(user_history.head(10).iterrows(), 1):
        print(f"  {i}. {row['movie_title']}")
    
    if len(user_history) > 10:
        print(f"  ... and {len(user_history) - 10} more")
    
    # ========================================
    # 10. SAVE MODEL
    # ========================================
    print("\n" + "="*60)
    print("Saving Model")
    print("="*60)
    
    # ranker.model.save_model('./lightgbm_ranker.txt')
    # print("\n✓ Model saved to ./lightgbm_ranker.txt")
    
    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "="*70)
    print(" "*25 + "SUMMARY")
    print("="*70)
    
    print(f"\nDataset:")
    print(f"  Total interactions: {len(ratings_implicit):,}")
    print(f"  Train: {len(train_df):,}")
    print(f"  Test: {len(test_df):,}")
    
    print(f"\nModel Performance:")
    print(f"  NDCG@10: {metrics['ndcg@k']:.4f}")
    
    print(f"\nFeatures Used:")
    print(f"  Total features: {len(ranker.feature_names)}")
    print(f"  Statistical: ~7")
    print(f"  User demographics: ~23")
    print(f"  Item metadata (genres): ~19")
    
    print("\n" + "="*70)
    print(" "*20 + "✓ Pipeline Complete!")
    print("="*70 + "\n")
    
    return ranker, metrics, recommendations
 
 
if __name__ == "__main__":
    ranker, metrics, recommendations = main()
 