# import numpy as np 
# import pandas as pd 
# import lightgbm as lgb
# from sklearn.metrics import ndcg_score
# import random, os 
# from collections import defaultdict

# def load_data(data_path = r'ml-100k\u.data', genre_col = 'genre'):
#     columns = ['user_id', 'item_id', 'rating', 'timestamp']
#     df = pd.read_csv(data_path, sep = '\t',names = columns)

#     item_path = os.path.join(r'ml-100k\u.item')
#     genres = ["unknown" , "Action" , "Adventure" , "Animation" ,
#               "Children" , "Comedy" , "Crime" , "Documentary" , "Drama" , "Fantasy" ,
#               "Film-Noir" , "Horror" , "Musical" , "Mystery" , "Romance" , "Sci-Fi" ,
#               "Thriller" , "War" , "Western"]
    
#     item_col = ["movie_id" , "movie_title" , "release_date" , "video_release_date" ,
#               "IMDb_URL"] + genres
#     item_df = pd.read_csv(item_path, sep = '|', names=item_col, engine='python', encoding='latin-1')
    
#     def get_genre(row):
#         genres_list = [genre for genre in genres if row[genre] ==1]
#         return '|'.join(genres_list) if genres_list else 'unknown'
#     item_df[genre_col] = item_df.apply(get_genre, axis=1)

#     user_path = os.path.join(r'ml-100k\u.user')
#     user_col = ["user_id" , "age" , "gender" , "occupation" , "zip_code"]

#     user_df = pd.read_csv(user_path, sep='|', names=user_col)

#     return df, item_df, user_df


# class LightGBMRanker:
#     def __init__(self, objective= 'lambdarank', metric = 'ndcg', 
#                 n_leaves = 63, n_estimators = 200, learning_rate = 0.05,
#                 item_metadata_df = None, user_metadata_df = None):
#         self.objective        = objective
#         self.metric           = metric
#         self.n_leaves         = n_leaves
#         self.n_estimators     = n_estimators
#         self.learning_rate    = learning_rate
#         self.item_metadata_df = item_metadata_df
#         self.user_metadata_df = user_metadata_df
#         self.model            = None

#     def compute_item_stats(self, df, item_metadata_df):
#         item_stats = df.group_by('item_id').agg({
#             'rating': ['count', 'mean', 'std'],
#             'user_id': 'nunique'
#         }).reset_index()

#         item_stats.columns = ['item_count', 'item_mean', 'item_std', 'item_users_num']
#         item_stats['item_std'] = item_stats['item_std'].fillna(0)

#         if item_metadata_df:
#             item_stats = item_stats.merge(
#                 item_metadata_df,
#                 left_on = 'item_id',
#                 right_on = 'item_id',
#                 how = 'left'
#             )
#         return item_stats
    
#     def compute_user_stats(self, df, user_metadata_df):
#         user_stats = df.geoup_by('user_id').agg({
#             'rating'    : ['count', 'mean', 'std'],
#             'item_id'   : 'nunique'
#         }).reset_index()

#         user_stats.columns = ['user_count', 'user_mean', 'user_std', 'user_items_num']
#         user_stats['user_stats'] = user_stats['user_stats'].fillna(0)

#         if user_metadata_df:
#             user_stats = user_stats.merge(
#                 user_metadata_df,
#                 left_on = 'user_id',
#                 right_on = 'user_id',
#                 how = 'left'
#             )
#         return user_stats
    
#     def get_top_genres(self, user_id, pos_items, item_stats, top_k):
#         genre_list = []
#         genre_score = defaultdict(int)
#         for item_id in pos_items:
#             item_info = item_stats[item_stats['item_id'] == item_id]
#             genres = str(item_info['genre'].values[0])
#             genre_list = genres.split('|')
#             for  g in genre_list:
#                 genre_score[g] += 1

#         top_genre = sorted(genre_score.items(), key= lambda x :x[1], reverse=True)[:top_k]
#         return [g for g,_ in top_genre]

#     def extract_features(self, user_id, item_id, user_feat_dict, 
#                          item_stats, user_top_genres, genre_boost=3, metadata= True):
#         features = {}
#         features['user_activity'] = user_feat_dict.get('user_count', 0)
#         features['user_mean_rating'] = user_feat_dict.get('user_mean', 3.0)
#         features['user_std_rating'] = user_feat_dict.get('user_std', 0)

#         if metadata:
#             features['user_age'] = user_feat_dict.get('user_age', 30)

#             gender = user_feat_dict.get('gender', 'M')
#             features['user_gender'] = 1 if gender=='M' else 0

#             occupations = ["administrator", "artist", "doctor", "educator", "engineer",
#                         "entertainment", "executive", "healthcare", "homemaker", "lawyer",
#                         "librarian", "marketing", "none", "other", "programmer", "retired",
#                         "salesman", "scientist", "student", "technician", "writer"]
#             occupation = user_feat_dict.get('occupation', 'other')
#             for occ in occupations:
#                 features[occ] = 1 if occ==occupations else 0

#             zip =str(user_feat_dict.get('zipcode', '0000'))
#             features['user_area'] = int(zip[0]) if zip else 0 


#         item_info =  item_stats[item_stats['item_id'] == item_id]

#         features['item_popularity']     = item_info['item_count'].values[0]
#         features['item_mean_rating']    = item_info['item_mean'].values[0]
#         features['item_std_rating']     = item_info['item_std'].values[0]

#         if metadata:
#             genres = ["unknown", "Action", "Adventure", "Animation",
#                     "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
#                     "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
#                     "Thriller", "War", "Western"]
#             for genre in genres:
#                 features[genre] = genre_boost * int(item_info[genre].values[0]) if genre in user_top_genres else int(item_info[genre].values[0])

#             release_date = item_info['release_date'].values[0]
#             try:
#                 year = pd.to_datetime(release_date, errors='coerce').year
#                 features['release_year'] = year if pd.notna(year) else 2000
#                 features['film_recency'] = year - 2026
#             except:
#                 features['release_year'] = 2000
#                 features['film_recency'] = 26

#         features['user_item_match'] = features['user_activity'] * features['item_mean_rating']
#         return features
    
#     def prepare_data(self, interactions_df: pd.DataFrame, negative_ratio : int = 4):
#         user_items = defaultdict(set)

#         for idx, row in interactions_df.iterrows():
#             user_items[row['user_id']].add(row['item_id'])

#         user_stats = self.compute_user_stats(interactions_df, self.user_metadata_df)
#         item_stats = self.compute_item_stats(interactions_df, self.item_metadata_df)
#         all_items = set(interactions_df['item_id'].unique())
#         features_list = []
#         labels_list = []
#         groups_list = []

#         for user_id, pos_items in user_items:
#             user_info = user_stats[user_stats['user_id'] == user_id]
#             user_feat_dict = user_info.values[0].to_dict()
#             user_top_genres = self.get_top_genres(user_id, pos_items, item_stats, 5)
#             pos_samples = []
#             for item_id in pos_items:
                
#                 item_feat = self.extract_features(user_id,item_id,user_feat_dict,
#                                                   item_stats,user_top_genres,metadata=True)
#                 pos_samples.append((item_feat,1))

#             neg_items_samples = all_items - pos_items
#             n_neg = min(len(pos_items) * negative_ratio, neg_items_samples)
#             neg_items=random.sample(list(neg_items_samples), n_neg)
#             neg_samples = []
#             for item_id in neg_items:
#                 item_feat=self.extract_features(user_id,item_id, user_feat_dict,item_stats,
#                                                 user_top_genres,3,True)
#                 neg_samples.append((item_feat,0))

#             all_samples = pos_samples + neg_samples
#             for feature, label in all_samples:
#                 features_list.append(feature)
#                 labels_list.append(label)
#                 groups_list.append(len(all_samples))
#         X = pd.DataFrame(features_list)
#         y = np.array(labels_list)
#         groups = np.array(groups_list)

#         self.feature_names = X.columns.to_list()

#         return X, y, groups

#     def _print_feature_importance(self):
#         if self.model is None:
#             return
#         importance = self.model.feature_importance(importance_type='gain')
#         feat_impotance = pd.DataFrame({
#             'features'  : self.feature_names,
#             'importance': importance
#         }).sort_values(by='importance',ascending=False)
#         print("\n" + "="*60)
#         print("Top 10 Feature Importances")
#         print("="*60)
#         print(feat_impotance.head(10).to_string(index=False))

#     def fit(self,X, y, groups, eval_set = None):
#         train_data = lgb.Dataset(
#             X,
#             y,
#             group=groups,
#             feature_name=self.feature_names
#         )

#         valid_sets = [train_data]
#         valid_name = ['train']

#         if eval_set:
#             X_val, y_val, group_val = eval_set
#             val_data = lgb.Dataset(X_val,y_val, group=group_val, reference=train_data)
#             valid_sets.append(val_data)
#             valid_name.append('valid')
#         params = {
#             'objective' : self.objective,
#             'n_leaves' : self.n_leaves,
#             'learning_rate' : self.learning_rate,
#             'metric' : self.metric,
#             'verbose' : -1,
#             'seed': 42
#                             }
        
#         self.model = lgb.train(params,train_set=train_data, num_boost_round=self.n_estimators,
#                                valid_sets=valid_sets,valid_names=valid_name,
#                                callbacks=[
#                                    lgb.log_evaluation(period=10),
#                                    lgb.early_stopping(stopping_rounds=20, verbose=True)
#                                ]
#                                )
#         self._print_feature_importance()
#         return self
    
#     def predict(self,X):
#         if self.model is not None:
#             return self.model.predict(X)
#         else:
#             return
#     def rank_items(self, user_id, canidate_items, user_stats, item_stats):
#         user_info = user_stats[user_stats['user_id'] == user_id]
#         user_feat_dict = user_info.values[0].to_dict()
#         features_list = []
#         top_genre = self.get_top_genres(user_id, canidate_items, item_stats, 5)
#         for item_id in canidate_items:
#             features = self.extract_features(user_id, item_id, user_feat_dict,
#                                               item_stats, top_genre, metadata=True )
#             features_list.append(features_list)
#         X = pd.DataFrame(features_list)[self.feature_names]
#         score = self.predict(X)
#         item_score = list(zip(canidate_items,score))
#         item_score.sort(key = lambda x : x[1], reverse=True)

#         return item_score
#     def save_model(self, filepath):
#         if self.model is None:
#             raise ValueError("No model to save!")
        
#         self.model.save_model(filepath)
#         print(f"\n✓ Model saved to {filepath}")

#     def load_model(self, filepath):

#         self.model = lgb.Booster(model_file=filepath)

# def get_recommendation(ranker: LightGBMRanker, user_id, train_df, item_metadata_df, 
#                        user_metadata_df, top_k = 10):
#     seen_items = set(train_df[train_df['user_id'] == user_id]['item_id'])
#     all_items  = set(item_metadata_df['item_id'].unique())

#     candidate_items = set(all_items - seen_items)

#     user_stats=ranker.compute_user_stats(train_df, user_metadata_df)
#     item_stats = ranker.compute_item_stats(train_df,item_metadata_df)

#     user_info = user_stats[user_stats['user_id'] == user_id]
#     if user_info.empty:
#         print(f"Warning: User {user_id} not found in training data")
#         return pd.DataFrame()
#     user_feat_dict = user_info.iloc[0].to_dict()
#     feature_list = []
#     candidate_list = []
#     top_genre = ranker.get_top_genres(user_id, seen_items, item_stats, 5)
#     for item_id in candidate_items:
#         features = ranker.extract_features(user_id, item_id, user_feat_dict,
#                                            item_stats, top_genre, 3, True)
#         feature_list.append(features)
#         candidate_list.append(item_id)
#     X = pd.DataFrame(feature_list)[ranker.feature_names]
#     scores = ranker.model.predict(X)

#     result = pd.DataFrame({
#         'item_id' : candidate_list,
#         'score' : scores
#     }).sort_values(by='score', ascending=False)

#     result_top_k = result.head(top_k)

#     result_top_k = result_top_k.merge(
#         item_metadata_df[['item_id', 'movie_title', 'release_date'] + ["Action", "Comedy", "Drama", "Thriller", "Romance"]],
#         on = 'item_id',
#         how = 'left'
#     )

#     result_top_k['rank'] = range(1, len(result_top_k)+1)
    
#     return result_top_k
import numpy as np   
import pandas as pd 
import lightgbm as lgb 
import random , os 
from sklearn.metrics import ndcg_score
from collections import defaultdict
def load_data(data_path= r'ml-100k\u.data', genre_col = 'genre'):
    cols= ['user_id', 'item_id', 'rating', 'timestamp']#!!!!!!
    df = pd.read_csv(data_path, sep = '\t' , names =cols) 

    item_path = os.path.join(r'ml-100k\u.item')

    genres = ["unknown" , "Action" , "Adventure" , "Animation" ,
              "Children" , "Comedy" , "Crime" , "Documentary" , "Drama" , "Fantasy" ,
              "Film-Noir" , "Horror" , "Musical" , "Mystery" , "Romance" , "Sci-Fi" ,
              "Thriller" , "War" , "Western" ]
    item_cols = ["item_id" , "movie_title" , "release_date" , "video_release_date" ,
              "IMDb_URL"] + genres #!!!!!!
    
    item_metadata_df = pd.read_csv(item_path, sep = '|', names = item_cols, 
                                   encoding='latin_1', engine='python')
    def get_genres(row):
        genre_list = [genre for genre in genres if row[genre] == 1]
        return '|'.join(genre_list) if genre_list else 'unknown'
    item_metadata_df[genre_col] = item_metadata_df.apply(get_genres, axis = 1)

    user_file = os.path.join(r'ml-100k\u.user')
    user_col = ["user_id" , "age" , "gender" , "occupation" , "zip_code"]

    user_metadata_df = pd.read_csv(user_file, sep = "|", names=user_col)

    return df, user_metadata_df, item_metadata_df

class Lightranker:
    def __init__(self, item_metadata_df: pd.DataFrame, user_metadata_df:pd.DataFrame,
                 objective = 'lambdarank', metric = 'ndcg', n_leaves = 63,
                 n_estimators=  200, learning_rate = 0.01, ):
        self.model                  = None 
        self.item_metadata_df       = item_metadata_df
        self.user_metadata_df       = user_metadata_df
        self.objective              = objective
        self.metric                 = metric
        self.n_leaves               = n_leaves
        self.n_estimators           = n_estimators
        self.learning_rate          = learning_rate
        self.feature_name           = []

    def compute_user_stats(self, df, user_metadata_df):

        user_stats = df.groupby('user_id').agg({
            'rating' : ['count', 'mean', 'std'],
            'item_id' : 'nunique'
        }).reset_index()

        user_stats.columns = ['user_id', 'user_count', 'user_mean', 'user_std', 'user_num_items']

        user_stats['user_std'] = user_stats['user_std'].fillna(0)

        if user_metadata_df is not None: 
            user_stats = user_stats.merge(
                user_metadata_df,
                left_on = 'user_id',
                right_on = 'user_id',
                how = 'left'
            )

        return user_stats
    
    def compute_item_stats(self, df, item_metadata_df):
        item_stats  = df.groupby('item_id').agg({
            'rating' : ['count', 'mean', 'std'],
            'user_id' : 'nunique'
        }).reset_index()
        item_stats.columns = ['item_id', 'item_count', 'item_mean', 'item_std', 'item_num_users']

        item_stats['item_std'] = item_stats['item_std'].fillna(0)

        if item_metadata_df is not None :
            item_stats = item_stats.merge(item_metadata_df,
                                          left_on = 'item_id',
                                          right_on = 'item_id',
                                          how = 'left')
        return item_stats
    
    def get_top_genres(self, user_id, pos_items, item_stats, top_k = 5):
        genre_score = defaultdict(int)
        for item_id in pos_items:
            item_info = item_stats[item_stats['item_id'] == item_id]
            genre_str = str(item_info['genre'].values[0])
            genre_list = genre_str.split('|')
            for g in genre_list:
                genre_score[g] +=1

        genre_score =  sorted(genre_score.items() , key= lambda x : x[1], reverse=True)[:top_k]
        return [g for g,_ in genre_score if genre_score]
    
    def extract_features(self, user_id, item_id, user_feat_dict:dict, item_stats, 
                         top_genre, boost: int = 3, metadata: bool= True):
        features= {}
        features['user_activity'] = user_feat_dict.get('user_count', 0)
        features['user_mean_rating'] = user_feat_dict.get('user_mean', 3.0)
        features['user_std_rating'] = user_feat_dict.get('user_std', 0)

        item_info = item_stats[item_stats['item_id'] == item_id]
        if item_info.empty:
            features['item_popularity'] = 0
            features['item_mean_rating'] = 3.0
            features['item_std_rating'] = 0
        else:
            features['item_popularity'] = item_info['item_count'].values[0]
            features['item_mean_rating'] = item_info['item_mean'].values[0]
            features['item_std_rating'] = item_info['item_std'].values[0]

        
        if item_info.empty:
            features['item_popularity'] = 0
            features['item_mean_rating'] = 3.0
            features['item_std_rating'] = 0

        if metadata:
            #user-metadats
            features['user_age'] = user_feat_dict.get('user_age', 30)
            gender = user_feat_dict.get('user_gender', 'M')
            features['user_gender'] = 1 if gender=='M' else 0

            occupations = ["administrator",
                            "artist",
                            "doctor",
                            "educator",
                            "engineer",
                            "entertainment",
                            "executive",
                            "healthcare",
                            "homemaker",
                            "lawyer",
                            "librarian",
                            "marketing",
                            "none",
                            "other",
                            "programmer",
                            "retired",
                            "salesman",
                            "scientist",
                            "student",
                            "technician",
                            "writer"
                            ]
            occ = user_feat_dict.get('occupation', 'other')
            for occupation in occupations:
                features[occupation] = 1 if occupation ==occ else 0

            zipcode = str(user_feat_dict.get('zip_code', '0000'))
            features['zip_area'] = int(zipcode[0]) if zipcode[0].isdigit() else 0

            #item_metadata
            genres = ["unknown" , "Action" , "Adventure" , "Animation" ,
              "Children" , "Comedy" , "Crime" , "Documentary" , "Drama" , "Fantasy" ,
              "Film-Noir" , "Horror" , "Musical" , "Mystery" , "Romance" , "Sci-Fi" ,
              "Thriller" , "War" , "Western" ]
            
            for genre in genres:
                features[genre] = boost * int(item_info[genre].values[0]) if genre in top_genre else int(item_info[genre].values[0])

            release_year = pd.to_datetime(item_info['release_date'].values[0], errors='coerce').year
            try:
                features['release_year'] = release_year if pd.notna(release_year) else 2000
                features['item_recency'] = 2026 - features['release_year']
            except : 
                features['release_year'] = 2000
                features['item_recency'] = 2026 - 2000

            features['user_item_match'] = int(features['user_mean_rating'] * features['item_mean_rating'])

        return features
    
    def prepare_data(self, interactions_df:pd.DataFrame, negative_ratio = 5):
        user_items = defaultdict(set)
        for idx, row in interactions_df.iterrows():
            user_items[row['user_id']].add(row['item_id'])

        all_items = set(interactions_df['item_id'].unique())

        user_stats = self.compute_user_stats(interactions_df, self.user_metadata_df)
        item_stats = self.compute_item_stats(interactions_df, self.item_metadata_df)
        features_list = []
        labels_list = []
        groups_list = []
        for user_id, pos_items in user_items.items():#!!!!!!
            user_info =user_stats[user_stats['user_id'] == user_id]
            user_feat_dict = user_info.iloc[0].to_dict()
            user_top_genres = self.get_top_genres(user_id, pos_items, item_stats)
            pos_samples = []
            for item_id in pos_items:
                features = self.extract_features(user_id, item_id,user_feat_dict,
                                                 item_stats, user_top_genres, metadata=True)
                pos_samples.append((features,1))

            neg_items_samples = set(all_items - pos_items)
            n_neg = min(negative_ratio * len(pos_items), len(neg_items_samples))
            neg_items = random.sample(list(neg_items_samples), n_neg)#!!!!!!
            neg_samples = []
            for item_id in neg_items:
                features = self.extract_features(user_id, item_id,user_feat_dict,
                                                 item_stats, user_top_genres, metadata=True)
                neg_samples.append((features,0))


            all_samples = pos_samples + neg_samples
            for feature, label in all_samples:
                features_list.append(feature)
                labels_list.append(label)
            groups_list.append(len(all_samples)) #!!!!!!
        
        X = pd.DataFrame(features_list)
        y = np.array(labels_list)
        groups = np.array(groups_list)

        self.feature_name = X.columns.tolist()

        return X,y,groups
    
    def print_feature_importance(self):
        if self.model is None:
            return
        importance = self.model.feature_importance(importance_type='gain')
        feature_imp = pd.DataFrame({
            'features' : self.feature_name,
            'score' : importance
        }).sort_values(by = 'score', ascending=False)

        print(feature_imp.head(10).to_string(index=False))


    def fit(self, X, y, groups, eval_set = None):
        train_data = lgb.Dataset(
            X,y, group = groups, feature_name = self.feature_name
        )
        valid_set = [train_data]
        valid_name = ['train']

        if eval_set is not None:
            X_test, y_test, group_test = eval_set
            valid_data = lgb.Dataset(X_test, y_test, group=groups, reference=train_data)
            valid_set.append(valid_data)#!!!!!!
            valid_name.append('valid')#!!!!!!
        
        params = {
            'objective' : self.objective,
            'metric' : self.metric,
            'n_leaves' : self.n_leaves,
            'learning_rate' : self.learning_rate,
            'verbose' : -1,
            'seed' : 42
        }

        self.model = lgb.train(
            params, 
            train_data,
            self.n_estimators,
            valid_set,
            valid_name,
            callbacks=[
                lgb.log_evaluation(period=10),
                lgb.early_stopping(stopping_rounds=20, verbose=False)
            ]
        )

        self.print_feature_importance()#!!!!!!
        return self

    def save_model(self, path):
        if self.model is None:
            return
        self.model.save_model(path)

    def load_model(self,path):
        self.model = lgb.Booster(model_file = path)
        
    def predict(self, X):
        if self.model is None:
            return
        return self.model.predict(X)
    
def get_recommendation(ranker:Lightranker, user_id, train_df, 
                       item_metadata_df, user_metadata_df, top_k):
    seen_items = set(train_df[train_df['user_id'] == user_id]['item_id'])

    all_items = set(train_df['item_id'].unique())
    unseen_items = set(all_items - seen_items)

    item_stats = ranker.compute_item_stats(train_df, item_metadata_df)
    user_stats = ranker.compute_user_stats(train_df, user_metadata_df)

    user_info = user_stats[user_stats['user_id'] == user_id]
    user_feat_dict = user_info.iloc[0].to_dict()
    top_user_genre = ranker.get_top_genres(user_id, seen_items, item_stats)

    features_list = []
    item_list = []
    for item_id in unseen_items:
        features  = ranker.extract_features(user_id, item_id, user_feat_dict, item_stats,
                                           top_user_genre, 3, True)
        features_list.append(features)
        item_list.append(item_id)

    X = pd.DataFrame(features_list)[ranker.feature_name]
    scores = ranker.predict(X)

    results = pd.DataFrame({
        'item_id' : item_list,
        'score' : scores

    }).sort_values(by = 'score', ascending=False).head(top_k)

    

        
