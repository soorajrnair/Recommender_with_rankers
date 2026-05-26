

# import lightgbm as lgb 
# import pandas as pd 
# import numpy as np 
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from sklearn.model_selection import train_test_split

# def load_data(data_path = r'C:\Users\Radhakrishs\Desktop\Work\recommendrligtfm\a_trainDF.csv'):
#     df = pd.read_csv(data_path, sep = ',')
#     old_columns =df.columns.to_list()
#     new_col = ['srch_id','prop_id','srch_date_time','user_id','user_visit_num','user_country',
#                 'user_region','user_city','user_spl','web_continent','web_country',
#                 'dest_id','dest_longitude','dest_latitude','srch_ci','srch_co','ci_day','co_day','duration_days',
#                 'advance_days','num_adults','num_children','user_room_count','mobile','mobile_app','device','currency',
#                 'travelad','dotd','prop_price_without_discount_local','prop_price_without_discount_usd','prop_price_with_discount_local',
#                 'prop_price_with_discount_usd','prop_imp_drr','booking_bool','branded','star_rating','super_region','prop_continent','prop_country',
#                 'prop_market_id','prop_submarket_id','prop_room_capacity','prop_avg_rating','prop_review_count','hostel','srch_local_date']
#     rename_col = dict(zip(old_columns, new_col))
#     df = df.rename(columns=rename_col)
#     return df     

# class PracticeRanker:
#     def __init__(self, objective = 'lambdarank', metric = 'ndcg', n_leaves = 63, n_estimators  =200,
#                  learning_rate = 0.01):
#         self.model =  None
#         self.objective =  objective
#         self.metric =  metric
#         self.n_leaves =  n_leaves
#         self.n_estimators =  n_estimators
#         self.learning_rate =  learning_rate
#         self.feature_names =  []
#         self.le = LabelEncoder()

#     def create_features(self,df:pd.DataFrame, freq_col, bool_col, num_col, enc_col):

#         cols = df.columns.to_list()
#         for col in cols:
#             popular = df[col].mode()[0]
#             df[col] = df[col].fillna(popular)

#         for col in bool_col:
#             df[col] = df[col].astype(int)
#         for col in num_col:
#             df[col] = df[col].astype(int)
#         for col in enc_col:
#             df[col] = df[col].astype(str)
        
#         for col in freq_col:
#             freq = df[col].value_counts().to_dict()
#             df[col +'_freq']=df[col].map(freq)
        
#         le = LabelEncoder()
#         for col in enc_col:
#             df[col + '_enc'] = le.fit_transform(df[col].astype(str))

#         avg_price = df.groupby('srch_id')['prop_price_with_discount_usd'].transform('mean')
#         df['price_comp'] = df['prop_price_with_discount_usd'] / avg_price

#         df['price_vs_rating'] = df['prop_price_with_discount_usd'] / (df['prop_avg_rating']+ 1e-9)
        

#         df['booking_month'] = (pd.to_datetime(df['srch_ci'])).dt.month
#         df['rating_confidence'] = df['prop_avg_rating'] * np.log1p(df['prop_review_count'] + 1e-9)  
#         return df

#     def extract_feature(self, row):
#         feature = {}
#         #user_feature
#         feature['user_visit_num'] = row.get('user_visit_num')
#         feature['num_adults'] = row.get('num_adults')
#         feature['num_children'] = row.get('num_children')
#         feature['user_room_count'] = row.get('user_room_count')
#         feature['duration_days'] = row.get('duration_days')
#         feature['advance_days'] = row.get('advance_days')
#         feature['mobile'] = row.get('mobile')
#         feature['mobile_app'] = row.get('mobile_app')
#         feature['device'] = row.get('device_enc')
#         feature['user_country'] = row.get('user_country_freq')
#         feature['user_region'] = row.get('user_region_freq')
#         feature['user_city'] = row.get('user_city_freq')
#         feature['currency'] = row.get('currency_freq')
#         feature['ci_day'] = row.get('ci_day')
#         feature['co_day'] = row.get('co_day')

#         #item
#         feature['dest_id'] = row.get('dest_id_freq')
#         feature['prop_country'] = row.get('prop_country_freq')
#         feature['prop_market_id'] = row.get('prop_market_id_freq')
#         feature['prop_price_with_discount_usd'] = row.get('prop_price_with_discount_usd')
#         feature['star_rating'] = row.get('star_rating')
#         feature['prop_room_capacity'] = row.get('prop_room_capacity')
#         feature['prop_avg_rating'] = row.get('prop_avg_rating')
#         feature['prop_review_count'] = row.get('prop_review_count')
#         feature['branded'] = row.get('branded')
#         feature['travelad'] = row.get('travelad')
#         feature['dotd'] = row.get('dotd')
#         feature['hostel'] = row.get('hostel')
#         feature['super_region'] = row.get('super_region_enc')
#         feature['prop_continent'] = row.get('prop_continent_enc')

#         #computed features 
#         feature['price_vs_rating'] = row.get('price_vs_rating')
#         feature['price_comp'] = row.get('price_comp')
#         feature['rating_confidence'] = row.get('rating_confidence')
#         feature['booking_month'] = row.get('booking_month')

#         label = row.get('booking_bool')

#         return feature, label

#     def prep_data(self, df):
#         freq_col = ['user_id', 'prop_id','user_country', 'user_region','user_city','web_country', 'dest_id','currency',
#                 'prop_country','prop_market_id']

#         num_col = ['user_visit_num', 'ci_day','co_day','duration_days',
#                 'advance_days','num_adults','num_children','user_room_count','prop_price_with_discount_usd',
#                 'star_rating', 'prop_room_capacity','prop_avg_rating','prop_review_count']

#         bool_col = ['mobile','mobile_app','booking_bool','branded', 'travelad','dotd','hostel']

#         enc_col = ['super_region','prop_continent','device']

#         df = self.create_features(df, freq_col, bool_col, num_col, enc_col)

#         features_list = [ ]
#         labels_list = []
#         group_list =  []

#         for srch_id , group in df.groupby('srch_id'):
#             for _, row in group.iterrows():
#                 feature, label = self.extract_feature(row)
#                 features_list.append(feature)
#                 labels_list.append(label)

#             group_list.append(len(group))
#         X=pd.DataFrame(features_list)
#         y=np.array(labels_list)
#         group = np.array(group_list)
#         self.feature_names = X.columns.tolist()

#         return df, X,y, group

#     def print_feat_imp(self):
#         if self.model is None:
#             return 
#         imp = self.model.feature_importance(importance_type = 'gain')
#         feat_imp =pd.DataFrame({
#             'features' : self.feature_names,
#             'importance' : imp
#         }).sort_values(by = 'importance', ascending=False)
#         print(feat_imp.head(10).to_string(index =False))


#     def fit(self, X, y, group, eval_set =None):
#         train_data = lgb.Dataset(X,y,group=group,feature_name=self.feature_names)
#         valid_sets = [train_data]
#         valid_names = ['train']

#         if eval_set is not None:
#             X_test, y_test, group_test = eval_set
#             valid_data = lgb.Dataset(X_test,y_test,group=group_test,reference = train_data)
#             valid_sets.append(valid_data)
#             valid_names.append('valid')
        
#         params = {
#             'objective'     :self.objective,
#             'metric'        : self.metric,
#             'n_leaves'      : self.n_leaves,
#             'learning_rate' : self.learning_rate,
#             'verbose'       : -1,
#             'seed'          : 42
#         }

#         self.model = lgb.train(params,train_data, num_boost_round=self.n_estimators, 
#                                valid_sets=valid_sets,valid_names=valid_names,
#                                callbacks = [
#                                    lgb.log_evaluation(period=10),
#                                    lgb.early_stopping(stopping_rounds=50, verbose = False)
#                                ])
        
#         self.print_feat_imp()

#         return self
    
#     def predict(self, X):
#         if self.model is None:
#             return 
#         return self.model.predict(X)
#     def save_model(self, modelpath):
#         if self.model is None:
#             return 
#         self.model.save_model(modelpath)
#     def load_model(self, modelpath):
#         self.model = lgb.Booster(modelpath)

#     def rank_hotels(self, srch_id, candidate_df:pd.DataFrame):
#         feature_list = []
#         freq_col = ['user_id', 'prop_id','user_country', 'user_region','user_city','web_country', 'dest_id','currency',
#                 'prop_country','prop_market_id']

#         num_col = ['user_visit_num', 'ci_day','co_day','duration_days',
#                 'advance_days','num_adults','num_children','user_room_count','prop_price_with_discount_usd',
#                 'star_rating', 'prop_room_capacity','prop_avg_rating','prop_review_count']

#         bool_col = ['mobile','mobile_app','booking_bool','branded', 'travelad','dotd','hostel']

#         enc_col = ['super_region','prop_continent','device']
        
#         df = self.create_features(candidate_df, freq_col, bool_col, num_col, enc_col)
#         for idx,row in df.iterrows():
#             feature,_ = self.extract_feature(row)
#             feature_list.append(feature)
#         X = pd.DataFrame(feature_list)[self.feature_names]
#         y = self.model.predict(X)
#         candidate_df = candidate_df.copy()
#         candidate_df['score'] = y
#         return candidate_df.sort_values(by='score', ascending=False)

# def evaluate_model(model:PracticeRanker, X_test, y_test, group_test, k = 5):
#         from sklearn.metrics import ndcg_score
#         y_pred = model.predict(X_test)
#         start=0
#         correct=0
#         total = 0
#         for groupsize in group_test:
#             end = start + groupsize
#             y_test_g = y_test[start:end]
#             y_pred_g = y_pred[start:end]

#             top_k_idx  = np.argsort(y_pred_g)[::-1][:k]
#             actally_booke_idx = np.where(y_test_g==1)[0]

#             if actally_booke_idx in top_k_idx:
#                 correct +=1
#             total+=1
#             start=end
#         acc_at_k = correct / total if total > 0 else 0
#         print(f"\n {'='*60}")
#         print(f"\n Model Evaluation ")
#         print(f"\n {'='*60}")
#         print(f"\n {'='*60}")
#         print(f"\n AUC@{k} = {acc_at_k * 100:.4f}%")
#         return {'accuracy@k': acc_at_k, 'k': k, 'num_queries': total}

# def main():
#     df =load_data()
#     unique_searches = df['srch_id'].unique()
#     train_searches, test_searches = train_test_split(unique_searches, test_size=0.2, random_state=42)
#     train_df = df[df['srch_id'].isin(train_searches)].reset_index(drop=True)
#     test_df = df[df['srch_id'].isin(test_searches)].reset_index(drop=True)

#     ranker =PracticeRanker()
#     df_train, X_train, y_train, group_train = ranker.prep_data(train_df)
#     df_test, X_test, y_test, group_test = ranker.prep_data(test_df)

#     ranker.fit(X_train, y_train,group_train,eval_set=(X_test,y_test,group_test))
#     metrics = evaluate_model(
#         ranker.model, X_test, y_test, group_test,
#          k=4
#     )
            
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


# import lightgbm as lgb 
# import pandas as pd 
# import numpy as np 
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder

# def load_data(data_path= r'C:\Users\Radhakrishs\Desktop\Work\recommendrligtfm\a_trainDF.csv'):
#     df = pd.read_csv(data_path, sep=',')
#     col = df.columns.tolist()
#     new_col = ['srch_id','prop_id','srch_date_time','user_id','user_visit_num','user_country',
#                 'user_region','user_city','user_spl','web_continent','web_country',
#                 'dest_id','dest_longitude','dest_latitude','srch_ci','srch_co','ci_day','co_day','duration_days',
#                 'advance_days','num_adults','num_children','user_room_count','mobile','mobile_app','device','currency',
#                 'travelad','dotd','prop_price_without_discount_local','prop_price_without_discount_usd','prop_price_with_discount_local',
#                 'prop_price_with_discount_usd','prop_imp_drr','booking_bool','branded','star_rating','super_region','prop_continent','prop_country',
#                 'prop_market_id','prop_submarket_id','prop_room_capacity','prop_avg_rating','prop_review_count','hostel','srch_local_date']
#     rename_col = dict(zip(col, new_col))

#     df = df.rename(columns=rename_col)
#     return df

# class practiceRanker:
#     def __init__(self, objective = 'lambdarank', metric = 'ndcg', n_leaves = 63, n_estimators = 200, learning_rate = 0.01):
#         self.model = None
#         self.objective = objective
#         self.metric = metric
#         self.n_leaves = n_leaves
#         self.n_estimators = n_estimators
#         self.learning_rate = learning_rate
#         self.feature_name = []
#         self.le = LabelEncoder()

#     def create_features(self, df:pd.DataFrame):

#         cols = df.columns.tolist()

#         for col in cols:
#             popular = df[col].mode()[0]
#             df[col] = df[col].fillna(popular)
        
#         for col in self.bool_col:
#             df[col] = df[col].astype(int)
#         for col in self.enc_col:
#             df[col] = df[col].astype(str)
        

#         for col in self.freq_col:
#             freq = df[col].value_counts().to_dict()
#             df[col + '_freq'] = df[col].map(freq)

#         for col in self.enc_col:
            
#             df[col + '_enc'] = self.le.fit_transform(df[col])

#         df['price_vs_rating'] = df['prop_price_with_discount_usd'] / (df['prop_avg_rating'] + 1e-9) 


#         avg_preice = df.groupby('srch_id')['prop_price_with_discount_usd'].transform('mean')
#         df['price_comp'] = df['prop_price_with_discount_usd'] / ( avg_preice + 1e-9) 

#         df['rating_confidence']  = df['prop_avg_rating'] * np.log1p(df['prop_review_count'])

#         df['booking_month'] = (pd.to_datetime(df['srch_ci'])).dt.month

#         return df         

#     def extract_feature(self,row:pd.Series):
#         feature = {}

#         #user
#         feature['user_visit_num'] = row.get('user_visit_num')
#         feature['user_country'] = row.get('user_country_freq')
#         feature['user_region'] = row.get('user_region_freq')
#         feature['user_city'] = row.get('user_city_freq')
#         feature['ci_day'] = row.get('ci_day')
#         feature['co_day'] = row.get('co_day')
#         feature['duration_days'] = row.get('duration_days')
#         feature['advance_days'] = row.get('advance_days')
#         feature['num_adults'] = row.get('num_adults')
#         feature['num_children'] = row.get('num_children')
#         feature['user_room_count'] = row.get('user_room_count')
#         feature['mobile'] = row.get('mobile')
#         feature['mobile_app'] = row.get('mobile_app')
#         feature['device'] = row.get('device_enc')
#         feature['currency'] = row.get('currency_freq')

#         #item
#         #feature['dest_id'] = row.get('dest_id_freq')
#         feature['travelad'] = row.get('travelad')
#         feature['dotd'] = row.get('dotd')
#         feature['prop_price_with_discount_usd'] = row.get('prop_price_with_discount_usd')
#         feature['branded'] = row.get('branded')
#         feature['star_rating'] = row.get('star_rating')
#         feature['super_region'] = row.get('super_region_enc')
#         feature['prop_continent'] = row.get('prop_continent_enc')
#         feature['prop_country'] = row.get('prop_country_freq')
#         #feature['prop_market_id'] = row.get('prop_market_id_freq')
#         feature['prop_room_capacity'] = row.get('prop_room_capacity')
#         feature['prop_avg_rating'] = row.get('prop_avg_rating')
#         feature['prop_review_count'] = row.get('prop_review_count')
#         feature['hostel'] = row.get('hostel')

#         #computed
#         feature['price_comp'] = row.get('price_comp')
#         feature['rating_confidence'] = row.get('rating_confidence')
#         feature['price_vs_rating'] = row.get('price_vs_rating')
#         feature['booking_month'] = row.get('booking_month')

#         label = row.get('booking_bool')

#         return feature, label


#     def prep_data(self, df: pd.DataFrame):
#         self.freq_col = ['prop_id','user_id','user_country','user_region','user_city','dest_id','currency','prop_country','prop_market_id']

#         self.num_col = ['user_visit_num','ci_day','co_day','duration_days','advance_days','num_adults','num_children','user_room_count','prop_price_with_discount_usd','star_rating'
#                         ,'prop_room_capacity','prop_avg_rating','prop_review_count']

#         self.enc_col = ['device','super_region','prop_continent']

#         self.bool_col = ['mobile','mobile_app','travelad','dotd','booking_bool','branded','hostel']

#         df = self.create_features(df)
#         features_list = []
#         labels_list = []
#         groups_list = []
#         for srch_id, group in df.groupby('srch_id'):
#             for idx, row in group.iterrows():
#                 feature,label =self.extract_feature(row)
#                 features_list.append(feature)
#                 labels_list.append(label)
#             groups_list.append(len(group))
#         X =pd.DataFrame(features_list)
#         y = np.array(labels_list)
#         group = np.array(groups_list)
#         self.feature_name  =X.columns.to_list()
#         return df, X, y, group
    
#     def print_feat_imp(self):
#         if self.model is None:
#             return
#         imp = self.model.feature_importance(importance_type='gain')
#         feat_imp = pd.DataFrame({
#             'feature' : self.feature_name,
#             'importance' : imp
#         }).sort_values(by='importance', ascending=False)

#         print (feat_imp.head(10).to_string(index = False))


#     def fit(self, X, y, group, eval_set = None):

#         train_data = lgb.Dataset(X,y, group=group, feature_name = self.feature_name)

#         valid_set = [train_data]
#         valid_names = ['train']

#         if eval_set is not None:
#             X_test, y_test, group_test = eval_set
#             valid_data = lgb.Dataset(X_test, y_test, group = group_test, reference=train_data)

#             valid_names.append('valid')
#             valid_set.append(valid_data)
        
#         params = {
#             'objective' : self.objective,
#             'metric'    : self.metric,
#             'n_leaves'  : self.n_leaves,
#             'learning_rate'     : self.learning_rate,
#             'verbose'   : -1,
#             'seed'      : 42
#         }

#         self.model = lgb.train(params,train_data,num_boost_round= self.n_estimators, valid_sets = valid_set, valid_names=valid_names,
#                                callbacks=[
#                                    lgb.log_evaluation(period=10),
#                                    lgb.early_stopping(stopping_rounds=20, verbose=False)
#                                ])
        
#         self.print_feat_imp()
#         return self
    
#     def predict(self, X):
#         if self.model is None:
#                 return
#         return self.model.predict(X)
#     def rank_hotel(self, candidate_df:pd.DataFrame):
#         candidate_df = self.create_features(candidate_df)
#         feature_lsit = []

#         for _, row in candidate_df.iterrows():
#             feature,_ = self.extract_feature(row)
#             feature_lsit.append(feature)
#         X=pd.DataFrame(feature_lsit)[self.feature_name]
#         score = self.predict(X)
#         candidate_df = candidate_df.copy()
#         candidate_df['score'] = score

#         return candidate_df.sort_values(by = 'score', ascending=False)
    
# def evaluate_model(model:practiceRanker,X_test, y_test, group_test, k =5):
#     X_test = X_test.copy()
#     y_pred = model.predict(X_test)
#     start = 0
#     correct = 0
#     total = 0
#     for groupsize in group_test:
#         end= start + groupsize
#         y_test_g = y_test[start:end]
#         y_pred_g = y_pred[start:end]

#         actual_booked_idx = np.where(y_test_g == 1)[0]
#         top_k_idx = np.argsort(y_pred_g)[::-1][:k]

#         if actual_booked_idx in top_k_idx:
#             correct+=1
#         total+=1
#         start=end

#     auc_k = correct/total
#     print(f"\n {'='*60}")
#     print(f"\n Evaluation")
#     print(f"\n {'='*60}")
#     print(f"Acc @ {k} : {auc_k:.4f} ")

#     return {'accuracy@k' : auc_k, 'k' : k, 'Queries' : total}

# def main():
#     df =load_data()

#     unique_srch = df['srch_id'].unique()
#     train_ids, test_ids = train_test_split(unique_srch,test_size=0.2,random_state=42)

#     train_df = df[df['srch_id'].isin(train_ids)].reset_index(drop=True)
#     test_df = df[df['srch_id'].isin(test_ids)].reset_index(drop=True)

#     ranker =practiceRanker()
#     train_df , X_train, y_train, group_train = ranker.prep_data(train_df)
#     test_df , X_test, y_test, group_test = ranker.prep_data(test_df)

#     eval_set= (X_test, y_test, group_test)
#     ranker.fit(X_train, y_train, group_train, eval_set)

#     metrics = evaluate_model(ranker.model, X_test,y_test, group_test, 5)


#     srch_id = test_df['srch_id'].iloc[9]
#     candidate_df = test_df[test_df['srch_id'] == srch_id].copy()
#     ranked  = ranker.rank_hotel(candidate_df)

#     print(f"{'-'*120}")
#     print(f"{'Rank' :<6} {'Hotel_id' :<12}{'score' :<12}{'booked' :<12}{'Price' :<12}{'price_vs_rating' :<12}{'price_comp' :<12}")
#     print(f"{'-'*120}")

#     for i , (_, row) in enumerate(ranked.head(10).iterrows(),1):
#         booked = "✅" if row.get('booking_bool') == 1 else "❌"
#         print(f"{i :<6} {str(row['prop_id']):<12}"
#                 f"{(row['score']):<12.4f}"
#                 f"{booked:<12}"
#                 f"{int(row['prop_price_with_discount_usd']):<12}"
#                 f"{(row['price_vs_rating']):<12.4f}"
#                 f"{(row['price_comp']):<12.4f}")

#     return ranker, metrics

# if __name__ == "__main__":
#     ranker, metrics = main()

import lightgbm as lgb
import pandas as pd 
import numpy as np  
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_data(data_pata = r'C:\Users\Radhakrishs\Desktop\Work\recommendrligtfm\a_trainDF.csv'):
    df = pd.read_csv(data_pata,sep=',')
    old_cols = df.columns.tolist()
    new_col = ['srch_id','prop_id','srch_date_time','user_id','user_visit_num','user_country',
                'user_region','user_city','user_spl','web_continent','web_country',
                'dest_id','dest_longitude','dest_latitude','srch_ci','srch_co','ci_day','co_day','duration_days',
                'advance_days','num_adults','num_children','user_room_count','mobile','mobile_app','device','currency',
                'travelad','dotd','prop_price_without_discount_local','prop_price_without_discount_usd','prop_price_with_discount_local',
                'prop_price_with_discount_usd','prop_imp_drr','booking_bool','branded','star_rating','super_region','prop_continent','prop_country',
                'prop_market_id','prop_submarket_id','prop_room_capacity','prop_avg_rating','prop_review_count','hostel','srch_local_date']
    rename_dict = dict(zip(old_cols,new_col))
    df=df.rename(columns=rename_dict)
    return df

class practice:
    def __init__(self, objective ='lambdarank',n_leaves =63, n_estimators = 200, learning_rate = 0.01, metric = 'ndcg') :
        self.model =None
        self.objective = objective
        self.n_leaves = n_leaves
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.metric = metric
        self.feature_name = []
        self.freq_cols = ['user_country','user_region','user_city','dest_id','currency','prop_country'] 
        self.num_cols = ['user_visit_num','ci_day','co_day','duration_days','advance_days','num_adults',
                         'num_children','user_room_count','prop_price_with_discount_usd','star_rating','prop_room_capacity',
                         'prop_avg_rating','prop_review_count'] 
        self.bool_cols = ['mobile','mobile_app','travelad','dotd','booking_bool','branded','hostel'] 
        self.enc__cols = ['device','super_region','prop_continent'] 

    def create_features(self,df:pd.DataFrame):
        le =LabelEncoder()
        cols = df.columns.tolist()
        for col in cols:
            popular = df[col].mode()[0]
            df[col] =df[col].fillna(popular)

        for col in self.bool_cols:
            df[col] = df[col].astype(int)
        for col in self.enc__cols:
            df[col] = df[col].astype(str)

        for col in self.freq_cols:
            freq = df[col].value_counts().to_dict()
            df[col+'_freq'] = df[col].map(freq)

        for col in self.enc__cols:
            df[col+'_enc']=le.fit_transform(df[col])

        df['price_vs_rating'] = df['prop_price_with_discount_usd'] / (df['prop_avg_rating'] + 1e-9)

        avg_price = df.groupby('srch_id')['prop_price_with_discount_usd'].transform('mean')
        df['price_comp'] = df['prop_price_with_discount_usd'] / avg_price

        df['rating_confidence'] = df['prop_avg_rating'] * np.log1p(df['prop_review_count'].astype(int))

        df['booking_month'] = pd.to_datetime(df['srch_ci']).dt.month

        return df
    
    def extract_feature(self, row:pd.Series):
        feature ={}

        feature['user_country'] = row.get('user_country_freq')
        feature['user_region'] = row.get('user_region_freq')
        feature['user_city'] = row.get('user_city_freq')
        feature['dest_id'] = row.get('dest_id_freq')
        feature['currency'] = row.get('currency_freq')
        feature['prop_country'] = row.get('prop_country_freq')
        feature['user_visit_num'] = row.get('user_visit_num')
        feature['ci_day'] = row.get('ci_day')
        feature['co_day'] = row.get('co_day')
        feature['duration_days'] = row.get('duration_days')
        feature['advance_days'] = row.get('advance_days')
        feature['num_adults'] = row.get('num_adults')
        feature['num_children'] = row.get('num_children')
        feature['user_room_count'] = row.get('user_room_count')
        feature['prop_price_with_discount_usd'] = row.get('prop_price_with_discount_usd')
        feature['star_rating'] = row.get('star_rating')
        feature['prop_room_capacity'] = row.get('prop_room_capacity')
        feature['prop_avg_rating'] = row.get('prop_avg_rating')
        feature['prop_review_count'] = row.get('prop_review_count')

        feature['mobile'] = row.get('mobile')
        feature['mobile_app'] = row.get('mobile_app')
        feature['travelad'] = row.get('travelad')
        feature['dotd'] = row.get('dotd')
        label = row.get('booking_bool')
        feature['branded'] = row.get('branded')
        feature['hostel'] = row.get('hostel')

        feature['device'] = row.get('device_enc')
        feature['super_region'] = row.get('super_region_enc')
        feature['prop_continent'] = row.get('prop_continent_enc')

        feature['price_vs_rating']  =row.get('price_vs_rating')
        feature['price_comp']  =row.get('price_comp')
        feature['rating_confidence']  =row.get('rating_confidence')
        feature['booking_month']  =row.get('booking_month')

        return feature, label
    def prep_data(self, df:pd.DataFrame):

        df = self.create_features(df)
        features_list = []
        labels_list = []
        groups_list = []
        for srch_id, group in df.groupby('srch_id'):
            for idx, row in group.iterrows():
                feature,label = self.extract_feature(row)
                features_list.append(feature)
                labels_list.append(labels_list)

            groups_list.append(len(group))

        X = pd.DataFrame(features_list)
        self.feature_name=X.columns.tolist()
        y = np.array(labels_list)
        group = np.array(groups_list)

        return df, X, y, group
    
    def print_feat_imp(self):
        if self.model is None:
            return 
        imp = self.model.feature_importance(importance_type='gain')

        feat_imp = pd.DataFrame({
            'feature': self.feature_name,
            'imp' : imp
        }).sort_values(by='imp', ascending=False)

        print(feat_imp.head(10).to_string(index = False))


    def fit(self, X, y, group, eval_set=None):
        train_data = lgb.Dataset(X,y,group=group, feature_name = self.feature_name)
        valid_sets = [train_data]
        valid_names = ['train']

        if eval_set is not None :
            X_test, y_test, group_test = eval_set
            valid_data = lgb.Dataset(X_test,y_test
            ,group=group_test, reference=train_data)

            valid_names.append('valid')
            valid_sets.append(valid_data)

        params = {
            'objective' : self.objective,
            'metric'    : self.metric,
            'learning_rate' : self.learning_rate,
            'n_leaves'  : self.n_leaves,
            'verbose'   : -1,
            'seed'  : 42
        }

        self.model = lgb.train(
            params,train_data, num_boost_round=self.n_estimators,
            valid_names=valid_names,valid_sets=valid_sets,callbacks=[
                lgb.log_evaluation(period=10),
                lgb.early_stopping(stopping_rounds=50, verbose=False)
            ]
        )
        self.print_feat_imp()

        return self 
    
    def predict(self,X):
        if self.model is None:
            return
        return self.model.predict(X)
    
    def save_model(self, datapath):
        if self.model is None:
            return
        self.model.save_model(filename=datapath)

    def load_model(self, datapath):
        self.model = lgb.Booster(model_file=datapath)

    def rank_hotels(self, candidate_df:pd.DataFrame):
        
        candidate_df = self.create_features(candidate_df)
        feature_list=[]
        for idx, row in candidate_df.iterrows():
            feature , _ = self.extract_feature(row)
            feature_list.append(feature)

        X =pd.DataFrame(feature_list)[self.feature_name]
        score = self.predict(X)
        candidate_df = candidate_df.copy()
        candidate_df['score'] = score 

        return candidate_df.sort_values(by='score', ascending=False)
    

def evaluate_model(model:practice, X_test, y_test, group_test, k=4):
    y_pred = model.predict(X_test)

    start = 0
    total = 0
    correct = 0

    for g_size in group_test:
        end = start + g_size
        y_pred_g = y_pred[start:end]
        y_test_g = y_test[start:end]

        actual_booked = np.where(y_test_g ==1)[0]
        top_k = np.argsort(y_pred_g)[::-1][:k]

        if actual_booked in top_k:
            correct+=1

        total+=1

    auc_k = correct /total if total>0 else 0

    print(f"Auc @5 is {auc_k} , that is {auc_k*100:.4f}")

    return {'accuracy@k': auc_k, 'k': k, 'num_queries': total}

def main():

    df : pd.DataFrame= load_data()
    unique_ids = df['srch_id'].unique()

    train_ids, test_ids = train_test_split(unique_ids, test_size=0.2, random_state=42)

    train_df = df[df['srch_id'].isin(train_ids)].reset_index(drop=True)
    test_df =  df[df['srch_id'].isin(test_ids)].reset_index(drop= True)

    ranker =  practice()
    train_df, X_train, y_train, group_train =  ranker.prep_data(train_df)
    test_df, X_test, y_test, group_test =  ranker.prep_data(test_df)

    ranker.fit(X_train,y_train, group_train, eval_set=(X_test, y_test, group_test))

    metrics =  evaluate_model(ranker.model,X_test, y_test, group_test )

    srch_id_ex = test_df['srch_id'].iloc[9]
    candiidate_df = test_df[test_df['srch_id'] == srch_id_ex]
    ranked = ranker.rank_hotels(candiidate_df)
    print(f"{'rank':<12} {'prop_id':<12}  {'booking':<12}  {'star':<12}  {'score':<12} {'price':<12} {'price_vs_ratinf':<12}  ")
    for i , (_, row) in enumerate(ranked.head(10).iterrows(),1):
        

        booking = "✅" if row.get('booking_bool', 0)== 1 else "❌"

        print(f"{i:<12}"
              f"{str(row.get('prop_id', 'N/A')):<12}"
              f"{booking:<12}"
              f"{row.get('star_rating', 'N/A'):<12}"
              f"{row.get('score', 'N/A'):<12.4f}"
              f"{row.get('price_comp', 'N/A'):<12.4f}"
              f"{row.get('price_vs_rating', 'N/A'):<12.4f}"
              )
        

    return metrics, ranked
    



if __name__ == '__main__':
     metrics, ranked = main()


        
            