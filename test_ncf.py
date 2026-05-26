import numpy as np
import pandas as pd
from collections import defaultdict
import random
import math
from models.ncf.ncf_dataset import NCFDataset
from models.ncf.ncf_keras import NCF
from models.recommenders import load_movielens_100k
from models.two_stage import NCFCandidateGenerator,TwoStageRecommender, RankingModel,FeatureExtractor,prepare_ranking_training_data

# Your functions (keep these as-is)
def leave_one_out_split(df):
    df = df.sort_values(["user_id"])
    train_list = []
    test_list = []

    for user, group in df.groupby("user_id"):
        test_item = group.iloc[-1]
        test_list.append(test_item)
        train_list.append(group.iloc[:-1])

    train_df = pd.concat(train_list)
    test_df = pd.DataFrame(test_list)
    
    return train_df, test_df

def build_user_item_set(train_df):
    user_interactions = defaultdict(set)
    for _, row in train_df.iterrows():
        user_interactions[row["user_id"]].add(row["item_id"])
    return user_interactions

def generate_test_data(train_df, test_df, n_items, num_negatives=99):
    user_interactions = build_user_item_set(train_df)
    test_data = []
    all_items = set(range(1, n_items + 1))

    for _, row in test_df.iterrows():
        user = row["user_id"]
        pos_item = row["item_id"]
        negatives = []

        while len(negatives) < num_negatives:
            neg_item = random.randint(1, n_items)
            if (neg_item not in user_interactions[user] and 
                neg_item != pos_item and 
                neg_item not in negatives):  # ← Added: avoid duplicates
                negatives.append(neg_item)

        test_data.append((user, pos_item, negatives))

    return test_data

def evaluate_model(model, test_data, K=10):
    hits = []
    ndcgs = []

    for user, true_item, negative_items in test_data:
        # Check if user and true_item exist in model
        if user not in model.user2id or true_item not in model.item2id:
            continue

        # Filter negatives that exist in model
        items = [i for i in negative_items if i in model.item2id]
        items.append(true_item)

        # Get predictions
        scores = [model.predict(user, item) for item in items]
        
        # Rank items
        ranked_items = [x for _, x in sorted(zip(scores, items), reverse=True)]

        # Top K
        topK = ranked_items[:K]

        # Hit Ratio
        if true_item in topK:
            hits.append(1)
            rank = topK.index(true_item) + 1
            ndcgs.append(math.log(2) / math.log(rank + 1))
        else:
            hits.append(0)
            ndcgs.append(0)

    return np.mean(hits), np.mean(ndcgs)




# ✅ CORRECT WORKFLOW
print("="*60)
print("NCF with Leave-One-Out Evaluation")
print("="*60 + "\n")

# 1. Load data
df, item_features_df, user_features_df = load_movielens_100k('./ml-100k/u.data')

# 2. Convert to implicit (recommended for NCF)
df_implicit = df[df['rating'] >= 4].copy()
df_implicit['rating'] = 1
print(f"Implicit feedback: {len(df):,} positive interactions\n")

# 3. ✅ Do leave-one-out split FIRST
print("Performing leave-one-out split...")
train_df, test_df = leave_one_out_split(df)

print(f"Train: {len(train_df):,}")
print(f"Test: {len(test_df):,}\n")

# 4. ✅ Create NCF dataset with LEAVE-ONE-OUT training data
ncf_data = NCFDataset(
    train_df,  # ← Use leave-one-out training data
    n_negative_samples=4,
    implicit_threshold=None  # ← Already converted to implicit
)

# 5. Train model
print("Training NCF model...")
model = NCF(
    n_users=ncf_data.n_users,
    n_items=ncf_data.n_items,
    model_type="NeuMF",
    n_factors=8,
    layer_sizes=[16, 8, 4],
    n_epochs=10,  # Start with fewer epochs for testing
    batch_size=256,
    learning_rate=0.001,
    verbose=1
)

model.fit(ncf_data)

print("\n✓ Training complete!\n")

# 6. Generate test data
print("Generating test data (1 positive + 99 negatives per user)...")
n_items = df_implicit["item_id"].max()

test_data = generate_test_data(
    train_df,
    test_df,
    n_items,
    num_negatives=99
)

print(f"Test samples: {len(test_data)}\n")

# 7. Evaluate
print("="*60)
print("Evaluating...")
print("="*60 + "\n")

# Evaluate on full test set (not just first 10)
hits, ndcgs = evaluate_model(model=model, test_data=test_data[:50], K=10)

print(f"HR@10:   {hits:.4f}")
print(f"NDCG@10: {ndcgs:.4f}")

print("\n✓ Evaluation complete!")
canidate=NCFCandidateGenerator(model,train_df)
score_100=canidate.get_top_n_candidates(1,100)
print(score_100)

feature_extractor = FeatureExtractor(
        train_df=train_df,
        item_features_df=item_features_df,
        user_features_df=user_features_df  # Can add user demographics if available
    )

print("✓ Feature extractor ready\n")
X_train, y_train = prepare_ranking_training_data(
        ncf_model=model,
        train_df=train_df,
        test_df=test_df,  # Use validation set for ranking model training
        feature_extractor=feature_extractor,
        n_candidates=100
    )

print("="*60)
print("STEP 5: Training Ranking Model")
print("="*60)

ranking_model = RankingModel(model_type='xgboost')
ranking_model.fit(X_train, y_train)

recommender = TwoStageRecommender(
        ncf_model=model,
        ranking_model=ranking_model,
        feature_extractor=feature_extractor,
        candidate_generator=canidate
    )

user_id = 1

print(f"Getting recommendations for User {user_id}...")
print(f"  Stage 1 (NCF): Top 100 candidates")
print(f"  Stage 2 (Ranking): Re-rank to top 10\n")

recommendations = recommender.recommend(
    user_id=user_id,
    n_candidates=100,
    top_k=10
)

# Add movie titles
recommendations = recommendations.merge(
    item_features_df[['itemID', 'movie_title']],
    left_on='item_id',
    right_on='itemID',
    how='left'
)

print(f"Top 10 Recommendations for User {user_id}:")
print("-" * 80)
print(f"{'Rank':<6} {'Movie':<50} {'NCF Score':<12} {'Ranking Score':<12}")
print("-" * 80)

for _, row in recommendations.iterrows():
    print(f"{row['final_rank']:<6} {row['movie_title'][:48]:<50} "
            f"{row['ncf_score']:<12.4f} {row['ranking_score']:<12.4f}")

print("-" * 80)

