import random , os 
from collections import defaultdict
import pandas as pd 
import numpy as np 
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score
 

class HotelRanker:
    def __init__(self, objective = 'lambdarank', metric = 'ndcg', n_leaves = 63, n_estimators = 200,
                 learning_rate = 0.01):
        self.model = None
        self.objective = objective
        self.metric = metric
        self.n_leaves = n_leaves
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.feature_names = []
        self.scaler        = StandardScaler()
    def extract_feature(self, row:pd.Series):
        feature = {}
        # user_related_features
        feature['user_num_visits'] = row.get('user_num_visits')
        feature['user_num_adults'] = row.get('num_adults')
        feature['user_num_childrens'] = row.get('num_childrens')
        feature['user_country'] = row.get('user_country_freq')
        feature['user_region'] = row.get('user_region_freq')
        feature['user_city'] = row.get('user_city_freq')
        #feature['user_id'] = row.get('user_id_freq')
        feature['user_device'] = row.get('device_enc')

        # In extract_feature
        feature['price_vs_avg'] = row.get('price_vs_avg', 1.0)
        feature['quality_score'] = row.get('user_rating', 0) * row.get('hotel_stars', 0)

        
        #item_related_features 
        feature['prop_country'] = row.get('prop_country_freq')
        feature['prop_continent'] = row.get('prop_continent_enc')
        feature['room_capacity'] = row.get('room_capacity_freq')
        feature['prop_market_id'] = row.get('prop_market_id_freq')
        feature['hotel_id'] = row.get('hotel_id_freq')
        feature['num_room'] = row.get('num_room')
        feature['local_discount_price'] = row.get('prop_price_with_discount_local')
        feature['usd_discount_price'] = row.get('prop_price_with_discount_usd')
        feature['hotel_stars'] = row.get('hotel_stars')
        feature['avg_hotel_rating'] = row.get('user_rating')
        feature['review_count'] = row.get('review_count')
        feature['branded'] = row.get('branded')
        feature['hostel'] = row.get('hostel')

        #non user_item_features 
        feature['duration_days'] = row.get('duration_days')
        feature['advance_days'] = row.get('advance_days')
        feature['dotd'] = row.get('dotd')
        feature['prop_ad'] = row.get('prop_ad')


        label = row.get('prop_booking_bool')
        return feature , label

    def create_features(self, df: pd.DataFrame, freq_cols, enc_cols, num_cols, bool_col):
        df = df.copy()
        cols = df.columns.to_list()
        
        #replace all the Nan , which avoids the hard errors 
        for col in cols:
            popoular_item = df[col].mode()[0]
            df[col] = df[col].fillna(popoular_item)

        #fix the dirty data isuues with booking bool and ci and co 
        if df['prop_booking_bool'].nunique() !=2:
            df['prop_booking_bool'] = df['prop_booking_bool'].astype(str).str.strip().astype(float).astype(int)
        
        for col in freq_cols:
            freq = df[col].value_counts().to_dict()
            df[col + '_freq'] = df[col].map(freq)
            
        le = LabelEncoder()
        for col in enc_cols:
            df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        # In create_features
        avg_price = df.groupby('srch_id')['prop_price_with_discount_usd'].transform('mean')
        df['price_vs_avg'] = df['prop_price_with_discount_usd'] / (avg_price + 1e-9)
        


        return df

    def prep_data(self,df : pd.DataFrame):
        
        freq_cols = ['user_country', 'user_region','user_city','prop_market_id', 'currency','prop_country',
                 'room_capacity', 'hotel_id', 'user_id']
    
        enc_cols = ['device','prop_continent']

        num_cols  = ['user_num_visits', 'num_adults', 'num_childrens', 'num_room', 'check-in',
    'check_out', 'duration_days', 'advance_days', 'prop_price_with_discount_local',
    'prop_price_with_discount_usd', 'hotel_stars','user_rating', 'review_count']
        
        bool_col = ['dotd', 'prop_ad','branded', 'hostel']

        feature_list = []
        labels_list = []
        group_list = []
        df = self.create_features(df, freq_cols, enc_cols, num_cols, bool_col)
        for srch_id, group in df.groupby('srch_id'):
            for idx, row in group.iterrows():
                feature, label = self.extract_feature(row)
                feature_list.append(feature)
                labels_list.append(label)
            group_list.append(len(group))

       
        
        X=pd.DataFrame(feature_list)
        self.feature_names = X.columns.to_list()
        y=np.array(labels_list)
        group = np.array(group_list)
        return df, X, y, group
    
    def _print_feature_importance(self):
        if self.model is None:
            return
        importance = pd.DataFrame({
            'feature'   : self.feature_names,
            'importance': self.model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
 
        print("\n" + "=" * 60)
        print("Top 10 Feature Importances")
        print("=" * 60)
        print(importance.head(10).to_string(index=False))
 
    # --------------------------------------------------------------------------
    # Fit
    # --------------------------------------------------------------------------
 
    def fit(self, X, y, groups, eval_set=None):
        print("\n" + "//" * 30)
        print("LIGHTGBM TRAINING")
        print("//" * 30)
 
        X = X.copy()
        X[['usd_discount_price']] = self.scaler.fit_transform(X[['usd_discount_price']])
 
        train_data = lgb.Dataset(
            data=X,
            label=y,
            group=groups,
            feature_name=self.feature_names
        )
 
        valid_sets  = [train_data]
        valid_names = ['train']
 
        if eval_set is not None:
            X_val, y_val, group_val = eval_set
            X_val = X_val.copy()
            X_val[['usd_discount_price']] = self.scaler.transform(X_val[['usd_discount_price']])
            val_data = lgb.Dataset(X_val, y_val, group=group_val, reference=train_data)
            valid_sets.append(val_data)
            valid_names.append('valid')
 
        params = {
            'objective'    : self.objective,
            'metric'       : self.metric,
            'num_leaves'   : self.n_leaves,
            'learning_rate': self.learning_rate,
            'verbose'      : -1,
            'seed'         : 42
        }
 
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=[
                lgb.log_evaluation(period=10),
                lgb.early_stopping(stopping_rounds=50, verbose=False)
            ]
        )
 
        self._print_feature_importance()
        return self
 
    # --------------------------------------------------------------------------
    # Predict & Rank
    # --------------------------------------------------------------------------
 
    def predict_(self, X):
        if self.model is None:
            return 
        return self.model.predict(X)
 
    def rank_hotels(self, srch_id, candidate_df):
        """
        Given a dataframe of hotel candidates for a search,
        rank them by predicted booking probability.
        """
        feature_list = []
        for _, row in candidate_df.iterrows():
            feature, _ = self.extract_feature(row)
            feature_list.append(feature)
 
        X = pd.DataFrame(feature_list)[self.feature_names]
        X = X.copy()
        X[['usd_discount_price']] = self.scaler.transform(X[['usd_discount_price']])
        scores = self.predict_(X)
 
        candidate_df = candidate_df.copy()
        candidate_df['score'] = scores
        return candidate_df.sort_values('score', ascending=False)
 
    # --------------------------------------------------------------------------
    # Save / Load
    # --------------------------------------------------------------------------
 
    def save_model(self, filepath):
        if self.model is None:
            raise ValueError("No model to save!")
        self.model.save_model(filepath)
        print(f"\n✓ Model saved to {filepath}")
 
    def load_model(self, filepath):
        self.model = lgb.Booster(model_file=filepath)
        print(f"\n✓ Model loaded from {filepath}")
 
 
# ==============================================================================
# Evaluation — Accuracy@4 (same as Booking.com metric)
# ==============================================================================
 
def evaluate_model(model, X_test, y_test, groups_test, scaler, k=4):
    X_test = X_test.copy()
    X_test[['usd_discount_price']] = scaler.transform(X_test[['usd_discount_price']])
    y_pred = model.predict(X_test)
 
    correct = 0
    total   = 0
    start   = 0
 
    for group_size in groups_test:
        end          = start + group_size
        y_true_group = y_test[start:end]
        y_pred_group = y_pred[start:end]
 
        # Get indices of top-k predictions
        top_k_idx    = np.argsort(y_pred_group)[::-1][:k]
        actual_booked = np.where(y_true_group == 1)[0]
 
        if len(actual_booked) > 0:
            if actual_booked[0] in top_k_idx:
                correct += 1
            total += 1
 
        start = end
 
    acc_at_k = correct / total if total > 0 else 0
 
    print(f"\n{'='*60}")
    print(f"Evaluation Results")
    print(f"{'='*60}")
    print(f"  Accuracy@{k}  : {acc_at_k:.4f} ({acc_at_k*100:.2f}%)")
    print(f"  Queries eval : {total:,}")
 
    return {'accuracy@k': acc_at_k, 'k': k, 'num_queries': total}
 
def load_data(data_path = r'C:\Users\Radhakrishs\Desktop\Work\recommendrligtfm\a_trainDF.csv'):
    new_col = ['srch_id',
         'hotel_id',
         'srch_date_time',
         'user_id',
         'user_num_visits',
         'user_country',
         'user_region',
         'user_city',
         'user_special',
         'web_contienent',
         'web_country',
         'dest_id',
         'dest_longitude',
         'dest_latitude',
         'check-in',
         'check_out',
         'ci_day',
         'co_day',
         'duration_days',
         'advance_days',
         'num_adults',
         'num_childrens',
         'num_room',
         'mobile_user',
         'mobile_app_user',
         'device',
         'currency',
         'prop_ad',
         'dotd',
         'prop_price_without_discount_local',
         'prop_price_without_discount_usd',
         'prop_price_with_discount_local',
         'prop_price_with_discount_usd',
         'prop_imp_drr',
         'prop_booking_bool',
         'branded',
         'hotel_stars',
         'super_region',
         'prop_continent',
         'prop_country',
         'prop_market_id',
         'prop_submarket_id',
         'room_capacity',
         'user_rating',
         'review_count',
         'hostel',
         'srch_local_date']
    
    df = pd.read_csv(data_path, sep = ',')
    old_col = df.columns.tolist()
    rename_col = dict(zip(old_col, new_col))
    df = df.rename(columns=rename_col)  
    return df
 
    

    

def main():
    print("\n" + "=" * 70)
    print(" " * 20 + "Hotel LightGBM Ranking System")
    print("=" * 70)
 
    # ----------------------------------------
    # 1. Load Data
    # ----------------------------------------
    df = load_data()
 
    # ----------------------------------------
    # 2. Train / Test Split
    # ----------------------------------------
    print("\n" + "=" * 60)
    print("Splitting Data")
    print("=" * 60)
 
    # Split by srch_id so full searches stay together
    unique_searches = df['srch_id'].unique()
    train_searches, test_searches = train_test_split(
        unique_searches, test_size=0.2, random_state=42
    )
 
    train_df = df[df['srch_id'].isin(train_searches)].reset_index(drop=True)
    test_df  = df[df['srch_id'].isin(test_searches)].reset_index(drop=True)
 
    print(f"\n✓ Data split:")
    print(f"  Train: {len(train_df):,} rows ({len(train_searches):,} searches)")
    print(f"  Test : {len(test_df):,} rows ({len(test_searches):,} searches)")
 
    # ----------------------------------------
    # 3. Initialize Ranker
    # ----------------------------------------
    print("\n" + "=" * 60)
    print("Initializing Ranker")
    print("=" * 60)
 
    ranker = HotelRanker(
        objective='lambdarank',
        metric='auc',
        n_leaves=63,
        n_estimators=200,
        learning_rate=0.05
    )
 
    print(f"\n✓ Ranker initialized:")
    print(f"  Objective    : {ranker.objective}")
    print(f"  Metric       : {ranker.metric}")
    print(f"  Learning rate: {ranker.learning_rate}")
    print(f"  Num leaves   : {ranker.n_leaves}")
    print(f"  Num estimators: {ranker.n_estimators}")
 
    # ----------------------------------------
    # 4. Prepare Training Data
    # ----------------------------------------
    train_df, X_train, y_train, groups_train = ranker.prep_data(train_df)
    print(f"\n✓ Training data ready")
 
    # ----------------------------------------
    # 5. Prepare Test Data
    # ----------------------------------------
    test_df, X_test, y_test, groups_test = ranker.prep_data(test_df)
    print(f"\n✓ Test data ready")
 
    # ----------------------------------------
    # 6. Train
    # ----------------------------------------
    ranker.fit(
        X_train, y_train, groups_train,
        eval_set=(X_test, y_test, groups_test)
    )
    print("\n✓ Training complete!")
 
    # ----------------------------------------
    # 7. Evaluate
    # ----------------------------------------
    metrics = evaluate_model(
        ranker.model, X_test, y_test, groups_test,
        scaler=ranker.scaler, k=4
    )
 
    # ----------------------------------------
    # 8. Example — rank hotels for one search
    # ----------------------------------------
    print("\n" + "=" * 60)
    print("Example: Ranking hotels for one search")
    print("=" * 60)
 
    example_srch_id = test_df['srch_id'].iloc[0]
    candidate_df    = test_df[test_df['srch_id'] == example_srch_id].copy()
    ranked          = ranker.rank_hotels(example_srch_id, candidate_df)
 
    print(f"\nSearch ID: {example_srch_id}")
    print(f"Hotels shown: {len(ranked)}")
    print(f"\n{'Rank':<6} {'Hotel ID':<12} {'Score':<10} {'Booked':<8} {'Stars':<6} {'Price USD'}")
    print("-" * 60)
 
    for i, (_, row) in enumerate(ranked.head(10).iterrows(), 1):
        booked = "✅" if row.get('prop_booking_bool', 0) == 1 else "❌"
        print(f"{i:<6} {str(row.get('hotel_id', 'N/A')):<12} "
              f"{row['score']:<10.4f} {booked:<8} "
              f"{row.get('hotel_stars', 'N/A'):<6} "
              f"{row.get('prop_price_with_discount_usd', 'N/A')}")
 
    # ----------------------------------------
    # 9. Save Model
    # ----------------------------------------
    # ranker.save_model('hotel_lgbm_model.txt')
 
    # ----------------------------------------
    # Summary
    # ----------------------------------------
    print("\n" + "=" * 70)
    print(" " * 25 + "SUMMARY")
    print("=" * 70)
    print(f"\nDataset:")
    print(f"  Total rows : {len(df):,}")
    print(f"  Train rows : {len(train_df):,}")
    print(f"  Test rows  : {len(test_df):,}")
    print(f"\nModel Performance:")
    print(f"  Accuracy@4 : {metrics['accuracy@k']:.4f} ({metrics['accuracy@k']*100:.2f}%)")
    print(f"\nFeatures Used: {len(ranker.feature_names)}")
    for f in ranker.feature_names:
        print(f"  - {f}")
    print("\n" + "=" * 70)
    print(" " * 20 + "✓ Pipeline Complete!")
    print("=" * 70 + "\n")
 
    return ranker, metrics
 
 
if __name__ == "__main__":
    ranker, metrics = main()





# from sklearn.preprocessing import StandardScaler, LabelEncoder
# import random, os 
# import pandas as pd
# import numpy as np 
# import lightgbm as lgb
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import ndcg_score

# def load_data(datapath = r'C:\Users\Radhakrishs\Desktop\Work\recommendrligtfm\a_trainDF.csv'):
#     df = pd.read_csv(datapath, sep= ',')
#     old_name = df.columns.to_list()
#     new_name= ['srch_id','prop_id','srch_date_time','user_id','user_visit_num','user_country',
#                'user_region','user_city','user_spl','web_continent','web_country',
#                'dest_id','dest_longitude','dest_latitude','srch_ci','srch_co','ci_day','co_day','duration_days',
#                'advance_days','num_adults','num_children','user_room_count','mobile','mobile_app','device','currency',
#                'travelad','dotd','prop_price_without_discount_local','prop_price_without_discount_usd','prop_price_with_discount_local',
#                'prop_price_with_discount_usd','prop_imp_drr','booking_bool','branded','star_rating','super_region','prop_continent','prop_country',
#                'prop_market_id','prop_submarket_id','prop_room_capacity','prop_avg_rating','prop_review_count','hostel','srch_local_date']
    
#     rename_col = dict(zip(old_name, new_name))
#     df = df.rename(columns=rename_col)
#     return df

# class Practiceranker:
#     def __init__(self, objective = 'lambdarank', learning_rate = 0.01, 
#                 n_leaves = 63, n_estimators = 200, metric = 'ndcg',
#                 ):
#         self.model = None
#         self.feature_names = [ ]
#         self.objective = objective
#         self.learning_rate = learning_rate
#         self.n_leaves = n_leaves
#         self.n_estimators = n_estimators
#         self.metric = metric
#         self.scaler        = StandardScaler()

#     def create_features(self, df : pd.DataFrame, freq_cols, num_cols, enc_cols, bool_cols):
#         cols = df.columns.to_list()
#         for col in cols:
#             fav = df[col].mode()[0]
#             df[col] = df[col].fillna(fav)

#         for col in num_cols:
#             df[col] = df[col].astype(int)
#         for col in bool_cols:
#             df[col] = df[col].astype(int)
#         for col in enc_cols:
#             df[col] = df[col].astype(str)

#         for col in freq_cols:
#             freq = df[col].value_counts().to_dict()
#             df[col+'_freq'] = df[col].map(freq)
        
#         le = LabelEncoder()
#         for col in enc_cols:
#             df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        
#         df['price_comp'] = df['prop_price_with_discount_usd'] / df.groupby('srch_id')['prop_price_with_discount_usd'].transform('mean') 


#         df['booking_month'] = (pd.to_datetime(df['srch_ci'])).dt.month

#         df['rating_confidence'] = df['prop_avg_rating'] * np.log1p(df['prop_review_count'].astype(int))
#         df['price_vs_rating'] = df['prop_price_with_discount_usd'] / (df['prop_avg_rating']+ 1e-9)
#         return df
    
#     def extract_feature(self, row):
#         feature = {}

#         #user
#         feature['user_visit_num']  = row.get('user_visit_num')
#         feature['user_country']  = row.get('user_country_freq')
#         feature['user_region']  = row.get('user_region_freq')
#         feature['user_city']  = row.get('user_city_freq')
#         feature['num_adults']  = row.get('num_adults')
#         feature['num_children']  = row.get('num_children')
#         feature['user_room_count']  = row.get('user_room_count')
#         feature['currency']  = row.get('currency_freq')
#         feature['prop_price_with_discount_usd']  = row.get('prop_price_with_discount_usd')
#         feature['star_rating']  = row.get('star_rating')
#         feature['mobile']  = row.get('mobile')
#         feature['mobile_app']  = row.get('mobile_app')
#         feature['device']  = row.get('device_enc')

#         #item
#         feature['dest_id']  = row.get('dest_id_freq')
#         feature['ci_day']  = row.get('ci_day')
#         feature['co_day']  = row.get('co_day')
#         feature['duration_days']  = row.get('duration_days')
#         feature['advance_days']  = row.get('advance_days')
#         feature['travelad']  = row.get('travelad')
#         feature['dotd']  = row.get('dotd')
#         feature['branded']  = row.get('branded')
#         feature['prop_country']  = row.get('prop_country_freq')
#         feature['prop_market_id']  = row.get('prop_market_id_freq')
#         feature['prop_room_capacity']  = row.get('prop_room_capacity')
#         feature['prop_avg_rating']  = row.get('prop_avg_rating')
#         feature['prop_review_count']  = row.get('prop_review_count')
#         feature['hostel']  = row.get('hostel')
#         feature['super_region']  = row.get('super_region_enc')
#         feature['prop_continent']  = row.get('prop_continent_enc')

#         feature['price_comp'] = row.get('price_comp')
#         feature['booking_month'] = row.get('booking_month')
#         feature['rating_confidence'] = row.get('rating_confidence')
#         feature['price_vs_rating'] = row.get('price_vs_rating')


#         label = row.get('booking_bool', 0)

#         return feature, label

#     def prep_data(self, df):
#         freq_cols = ['prop_id','user_id','user_country','user_region','user_city','web_country','currency',
#                     'dest_id','prop_country','prop_market_id']
    
#         num_cols = ['user_visit_num','ci_day','co_day','duration_days','advance_days','num_adults','num_children',
#                     'user_room_count','prop_price_with_discount_local',
#                     'prop_price_with_discount_usd','star_rating','prop_room_capacity',
#                     'prop_avg_rating','prop_review_count']
        
#         enc_cols = ['device', 'super_region','prop_continent']

#         bool_cols = ['mobile','mobile_app','travelad','dotd','branded','hostel','booking_bool']

#         df = self.create_features(df, freq_cols, num_cols, enc_cols, bool_cols)
#         feature_list = []
#         label_list = []
#         group_list = []
#         for srch_id, group in df.groupby('srch_id'):
#             for idx, row in group.iterrows():
#                 feature, label = self.extract_feature(row)
#                 feature_list.append(feature)
#                 label_list.append(label)
#             group_list.append(len(group))
#         X=pd.DataFrame(feature_list)
#         y= np.array(label_list)
#         group= np.array(group_list)
#         self.feature_names = X.columns.tolist()

#         return df, X,y,group
    
#     def print_feature_imp(self):
#         if self.model is None:
#             return
#         importance = self.model.feature_importance(importance_type='gain')
#         feat_imp=pd.DataFrame({
#             'features' : self.feature_names,
#             'importance' : importance 

#         }).sort_values(by='importance', ascending=False)

#         print(feat_imp.head(10).to_string(index =False))

#     def fit(self, X, y, group, eval_set = None ):
#         train_data = lgb.Dataset(X,y,group=group, feature_name = self.feature_names)
#         valid_sets= [train_data]
#         valid_names = ['train']

#         if eval_set is not None :
#             X_test, y_test, group_test = eval_set
#             valid_data = lgb.Dataset(X_test,y_test,group=group_test, reference=train_data)
#             valid_sets.append(valid_data)
#             valid_names.append('valid')

#         params = {
#             'objective' : self.objective,
#             'metric' : self.metric,
#             'learning_rate' : self.learning_rate,
#             'n_leaves' : self.n_leaves,
#             'verbose' : -1,
#             'seed' : 42
#         }
#         self.model = lgb.train(
#             params,
#             train_data,
#             num_boost_round=self.n_estimators,
#             valid_sets=valid_sets,
#             valid_names=valid_names,
#             callbacks=[
#                 lgb.log_evaluation(period=10),
#                 lgb.early_stopping(stopping_rounds=50, verbose=True)
#             ]

#         )

#         self.print_feature_imp()

#         return self
    
#     def predict(self,X):
#         if self.model is None:
#             return
#         return self.model.predict(X)
    
#     def save_model(self, datapath):
#         if self.model is None:
#             return
#         self.model.save_model(filename=datapath)

#     def load_model(self, datapath):
#         self.model = lgb.Booster(model_file=datapath)

#     def rank_hotels(self, srch_id, candidate_df:pd.DataFrame):
#         feature_list = []
#         freq_cols = ['prop_id','user_id','user_country','user_region','user_city','web_country','currency',
#                     'dest_id','prop_country','prop_market_id']
    
#         num_cols = ['user_visit_num','ci_day','co_day','duration_days','advance_days','num_adults','num_children',
#                     'user_room_count','prop_price_with_discount_local',
#                     'prop_price_with_discount_usd','star_rating','prop_room_capacity',
#                     'prop_avg_rating','prop_review_count']
        
#         enc_cols = ['device', 'super_region','prop_continent']

#         bool_cols = ['mobile','mobile_app','travelad','dotd','branded','hostel','booking_bool']

#         candidate_df = self.create_features(candidate_df, freq_cols, num_cols, enc_cols, bool_cols)
#         for idx, row in candidate_df.iterrows():
#             feature, _ = self.extract_feature(row)
#             feature_list.append(feature)
#         X=pd.DataFrame(feature_list)[self.feature_names]
#         scores = self.predict(X)
#         candidate_df = candidate_df.copy()
#         candidate_df['score'] = scores
#         return candidate_df.sort_values(by='score', ascending=False)



# def evaluate_model(model, X_test, y_test, groups_test, scaler, k=4):
#     X_test = X_test.copy()
   
#     y_pred = model.predict(X_test)
 
#     correct = 0
#     total   = 0
#     start   = 0
 
#     for group_size in groups_test:
#         end          = start + group_size
#         y_true_group = y_test[start:end]
#         y_pred_group = y_pred[start:end]
 
#         # Get indices of top-k predictions
#         top_k_idx    = np.argsort(y_pred_group)[::-1][:k]
#         actual_booked = np.where(y_true_group == 1)[0]
 
#         if len(actual_booked) > 0:
#             if actual_booked[0] in top_k_idx:
#                 correct += 1
#             total += 1
 
#         start = end
 
#     acc_at_k = correct / total if total > 0 else 0
 
#     print(f"\n{'='*60}")
#     print(f"Evaluation Results")
#     print(f"{'='*60}")
#     print(f"  Accuracy@{k}  : {acc_at_k:.4f} ({acc_at_k*100:.2f}%)")
#     print(f"  Queries eval : {total:,}")
 
#     return {'accuracy@k': acc_at_k, 'k': k, 'num_queries': total}
# def main():
#     print("\n" + "=" * 70)
#     print(" " * 20 + "Hotel LightGBM Ranking System")
#     print("=" * 70)
 
#     # ----------------------------------------
#     # 1. Load Data
#     # ----------------------------------------
#     df = load_data()
 
#     # ----------------------------------------
#     # 2. Train / Test Split
#     # ----------------------------------------
#     print("\n" + "=" * 60)
#     print("Splitting Data")
#     print("=" * 60)
 
#     # Split by srch_id so full searches stay together
#     unique_searches = df['srch_id'].unique()
#     train_searches, test_searches = train_test_split(
#         unique_searches, test_size=0.2, random_state=42
#     )
 
#     train_df = df[df['srch_id'].isin(train_searches)].reset_index(drop=True)
#     test_df  = df[df['srch_id'].isin(test_searches)].reset_index(drop=True)
 
#     print(f"\n✓ Data split:")
#     print(f"  Train: {len(train_df):,} rows ({len(train_searches):,} searches)")
#     print(f"  Test : {len(test_df):,} rows ({len(test_searches):,} searches)")
 
#     # ----------------------------------------
#     # 3. Initialize Ranker
#     # ----------------------------------------
#     print("\n" + "=" * 60)
#     print("Initializing Ranker")
#     print("=" * 60)
 
#     ranker = Practiceranker(
#         objective='lambdarank',
#         metric='ndcg',
#         n_leaves=63,
#         n_estimators=200,
#         learning_rate=0.05
#     )
 
#     print(f"\n✓ Ranker initialized:")
#     print(f"  Objective    : {ranker.objective}")
#     print(f"  Metric       : {ranker.metric}")
#     print(f"  Learning rate: {ranker.learning_rate}")
#     print(f"  Num leaves   : {ranker.n_leaves}")
#     print(f"  Num estimators: {ranker.n_estimators}")
 
#     # ----------------------------------------
#     # 4. Prepare Training Data
#     # ----------------------------------------
#     train_df, X_train, y_train, groups_train = ranker.prep_data(train_df)
#     print(f"\n✓ Training data ready")
 
#     # ----------------------------------------
#     # 5. Prepare Test Data
#     # ----------------------------------------
#     test_df, X_test, y_test, groups_test = ranker.prep_data(test_df)
#     print(f"\n✓ Test data ready")
 
#     # ----------------------------------------
#     # 6. Train
#     # ----------------------------------------
#     ranker.fit(
#         X_train, y_train, groups_train,
#         eval_set=(X_test, y_test, groups_test)
#     )
#     print("\n✓ Training complete!")
 
#     # ----------------------------------------
#     # 7. Evaluate
#     # ----------------------------------------
#     metrics = evaluate_model(
#         ranker.model, X_test, y_test, groups_test,
#         scaler=ranker.scaler, k=4
#     )
 
#     # ----------------------------------------
#     # 8. Example — rank hotels for one search
#     # ----------------------------------------
#     print("\n" + "=" * 60)
#     print("Example: Ranking hotels for one search")
#     print("=" * 60)
    
#     example_srch_id = test_df['srch_id'].iloc[9]
#     candidate_df    = test_df[test_df['srch_id'] == example_srch_id].copy()
#     ranked          = ranker.rank_hotels(example_srch_id, candidate_df)
 
#     print(f"\nSearch ID: {example_srch_id}")
#     print(f"Hotels shown: {len(ranked)}")
#     print(f"\n{'Rank':<6} {'Hotel ID':<12} {'Score':<10} {'Booked':<8} {'Stars':<6} {'Price USD':<16} {'Price Rel':<16} {'Price vs Rating':<6}")
#     print("-" * 60)
 
#     for i, (_, row) in enumerate(ranked.head(10).iterrows(), 1):
#         booked = "✅" if row.get('booking_bool', 0) == 1 else "❌"
#         print(f"{i:<6} {str(row.get('prop_id', 'N/A')):<12} "
#               f"{row['score']:<10.4f} {booked:<8} "
#               f"{row.get('star_rating', 'N/A'):<6} "
#               f"{row.get('prop_price_with_discount_usd', 'N/A'):<16}"
#               f"{row.get('price_comp', 'N/A'):<16.4f}"
#               f"{row.get('price_vs_rating', 'N/A'):.4f}")
 
#     # ----------------------------------------
#     # 9. Save Model
#     # ----------------------------------------
#     # ranker.save_model('hotel_lgbm_model.txt')
 
#     # ----------------------------------------
#     # Summary
#     # ----------------------------------------
#     print("\n" + "=" * 70)
#     print(" " * 25 + "SUMMARY")
#     print("=" * 70)
#     print(f"\nDataset:")
#     print(f"  Total rows : {len(df):,}")
#     print(f"  Train rows : {len(train_df):,}")
#     print(f"  Test rows  : {len(test_df):,}")
#     print(f"\nModel Performance:")
#     print(f"  Accuracy@4 : {metrics['accuracy@k']:.4f} ({metrics['accuracy@k']*100:.2f}%)")
#     print(f"\nFeatures Used: {len(ranker.feature_names)}")
#     for f in ranker.feature_names:
#         print(f"  - {f}")
#     print("\n" + "=" * 70)
#     print(" " * 20 + "✓ Pipeline Complete!")
#     print("=" * 70 + "\n")
 
#     return ranker, metrics
 
 
# if __name__ == "__main__":
#     ranker, metrics = main()