import pandas as pd
import numpy as np
import os


def load_pandas_df(
    data_path='./ml-100k',
    size='100k',
    genres_col='genre',
    header=["userID", "itemID", "rating"],
    include_timestamp=False
):
    """
    Load MovieLens 100K dataset as pandas DataFrame with genre information
    
    Args:
        data_path: Path to ml-100k directory
        size: Dataset size (only '100k' supported)
        genres_col: Name for the genre column
        header: Column names for the main rating data
        include_timestamp: Whether to include timestamp column
        
    Returns:
        df: DataFrame with ratings
        item_features_df: DataFrame with item (movie) features including genres
        user_features_df: DataFrame with user demographic features
    """
    
    if size != '100k':
        raise ValueError("Only '100k' size is supported")
    
    # Check if data directory exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Data directory not found: {data_path}\n"
            f"Please download MovieLens 100K from:\n"
            f"https://files.grouplens.org/datasets/movielens/ml-100k.zip"
        )
    
    # Load ratings data (u.data)
    ratings_file = os.path.join(data_path, 'u.data')
    
    if include_timestamp:
        col_names = header + ['timestamp']
    else:
        col_names = header
    
    df = pd.read_csv(
        ratings_file,
        sep='\t',
        names=['userID', 'itemID', 'rating', 'timestamp'],
        engine='python'
    )
    
    # Keep only requested columns
    if not include_timestamp:
        df = df[['userID', 'itemID', 'rating']]
    
    # Rename columns to match header
    column_mapping = {
        'userID': header[0],
        'itemID': header[1],
        'rating': header[2]
    }
    if include_timestamp and len(header) > 3:
        column_mapping['timestamp'] = header[3]
    
    df = df.rename(columns=column_mapping)
    
    # Load item features (u.item)
    item_file = os.path.join(data_path, 'u.item')
    
    # Genre columns in u.item
    genre_columns = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
    ]
    
    item_columns = ['itemID', 'movie_title', 'release_date', 'video_release_date', 'IMDb_URL'] + genre_columns
    
    item_features_df = pd.read_csv(
        item_file,
        sep='|',
        names=item_columns,
        encoding='latin-1',
        engine='python'
    )
    
    # Create a genre string column (comma-separated list of genres)
    def get_genres(row):
        genres = [genre for genre in genre_columns if row[genre] == 1]
        return '|'.join(genres) if genres else 'unknown'
    
    item_features_df[genres_col] = item_features_df.apply(get_genres, axis=1)
    
    # Load user features (u.user)
    user_file = os.path.join(data_path, 'u.user')
    
    user_features_df = pd.read_csv(
        user_file,
        sep='|',
        names=['userID', 'age', 'gender', 'occupation', 'zip_code'],
        engine='python'
    )
    
    print(f"\n{'='*60}")
    print("MovieLens 100K Dataset Loaded Successfully")
    print(f"{'='*60}")
    print(f"\nRatings DataFrame:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Total ratings: {len(df):,}")
    print(f"  Unique users: {df[header[0]].nunique():,}")
    print(f"  Unique items: {df[header[1]].nunique():,}")
    print(f"  Rating range: {df[header[2]].min()}-{df[header[2]].max()}")
    
    print(f"\nItem Features DataFrame:")
    print(f"  Shape: {item_features_df.shape}")
    print(f"  Columns: {list(item_features_df.columns)}")
    print(f"  Sample genres: {item_features_df[genres_col].head(3).tolist()}")
    
    print(f"\nUser Features DataFrame:")
    print(f"  Shape: {user_features_df.shape}")
    print(f"  Columns: {list(user_features_df.columns)}")
    print(f"  Age range: {user_features_df['age'].min()}-{user_features_df['age'].max()}")
    print(f"  Gender distribution: {dict(user_features_df['gender'].value_counts())}")
    print(f"{'='*60}\n")
    
    return df, item_features_df, user_features_df


def prepare_lightfm_data(df, item_features_df, user_features_df):
    """
    Prepare data in LightFM-compatible format
    
    Args:
        df: Ratings DataFrame
        item_features_df: Item features DataFrame
        user_features_df: User features DataFrame
        
    Returns:
        Dictionary with processed data ready for LightFM
    """
    from scipy.sparse import coo_matrix
    
    # Create user-item interaction matrix
    n_users = df['userID'].max()
    n_items = df['itemID'].max()
    
    # Convert to 0-indexed
    user_ids = df['userID'].values - 1
    item_ids = df['itemID'].values - 1
    ratings = df['rating'].values
    
    # Create interaction matrix
    interactions = coo_matrix(
        (ratings, (user_ids, item_ids)),
        shape=(n_users, n_items)
    )
    
    # Prepare item features (genre one-hot encoding)
    genre_columns = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
    ]
    
    item_feature_matrix = item_features_df[genre_columns].values
    
    # Prepare user features
    # One-hot encode categorical features
    user_features_encoded = pd.get_dummies(
        user_features_df[['gender', 'occupation']], 
        columns=['gender', 'occupation']
    )
    
    # Add age (normalized)
    user_features_encoded['age_normalized'] = (
        user_features_df['age'] - user_features_df['age'].mean()
    ) / user_features_df['age'].std()
    
    user_feature_matrix = user_features_encoded.values
    
    print(f"\nLightFM Data Prepared:")
    print(f"  Interaction matrix shape: {interactions.shape}")
    print(f"  Number of ratings: {interactions.nnz:,}")
    print(f"  Sparsity: {(1 - interactions.nnz / (n_users * n_items)) * 100:.2f}%")
    print(f"  Item features shape: {item_feature_matrix.shape}")
    print(f"  User features shape: {user_feature_matrix.shape}")
    
    return {
        'interactions': interactions,
        'item_features': item_feature_matrix,
        'user_features': user_feature_matrix,
        'n_users': n_users,
        'n_items': n_items,
        'item_feature_labels': genre_columns,
        'user_feature_labels': list(user_features_encoded.columns)
    }


def get_genre_statistics(item_features_df, genres_col='genre'):
    """
    Get statistics about genre distribution
    
    Args:
        item_features_df: Item features DataFrame
        genres_col: Name of genre column
        
    Returns:
        DataFrame with genre statistics
    """
    genre_columns = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
    ]
    
    genre_counts = item_features_df[genre_columns].sum().sort_values(ascending=False)
    
    print(f"\n{'='*60}")
    print("Genre Statistics")
    print(f"{'='*60}")
    print(f"\n{'Genre':<20} {'Count':<10} {'Percentage':<10}")
    print("-" * 40)
    
    total_items = len(item_features_df)
    for genre, count in genre_counts.items():
        percentage = (count / total_items) * 100
        print(f"{genre:<20} {count:<10} {percentage:<10.2f}%")
    
    print(f"{'='*60}\n")
    
    # Movies per genre distribution
    movies_per_genre = item_features_df[genre_columns].sum(axis=1)
    print(f"Movies per genre distribution:")
    print(f"  Mean: {movies_per_genre.mean():.2f}")
    print(f"  Median: {movies_per_genre.median():.0f}")
    print(f"  Min: {movies_per_genre.min()}")
    print(f"  Max: {movies_per_genre.max()}")
    print(f"  Movies with 0 genres: {(movies_per_genre == 0).sum()}")
    print(f"  Movies with 1 genre: {(movies_per_genre == 1).sum()}")
    print(f"  Movies with 2+ genres: {(movies_per_genre >= 2).sum()}\n")
    
    return genre_counts


# Example usage
if __name__ == "__main__":
    
    # Example 1: Basic loading
    print("\n" + "="*60)
    print("Example 1: Basic Data Loading")
    print("="*60)
    
    df, item_features_df, user_features_df = load_pandas_df(
        data_path='./ml-100k',
        size='100k',
        genres_col='genre',
        header=["userID", "itemID", "rating"]
    )
    
    # Show sample data
    print("\nSample ratings:")
    print(df.head(10))
    
    print("\nSample item features:")
    print(item_features_df[['itemID', 'movie_title', 'genre']].head(10))
    
    print("\nSample user features:")
    print(user_features_df.head(10))
    
    # Example 2: Genre statistics
    print("\n" + "="*60)
    print("Example 2: Genre Analysis")
    print("="*60)
    
    genre_stats = get_genre_statistics(item_features_df, genres_col='genre')
    
    # Example 3: Prepare for LightFM
    print("\n" + "="*60)
    print("Example 3: Prepare Data for LightFM")
    print("="*60)
    
    lightfm_data = prepare_lightfm_data(df, item_features_df, user_features_df)
    
    print("\nData ready for LightFM!")
    print(f"Use lightfm_data['interactions'] for training")
    print(f"Use lightfm_data['item_features'] for item side information")
    print(f"Use lightfm_data['user_features'] for user side information")
    
    # Example 4: Filter by genre
    print("\n" + "="*60)
    print("Example 4: Filter Movies by Genre")
    print("="*60)
    
    # Get all Action movies
    action_movies = item_features_df[item_features_df['Action'] == 1]
    print(f"\nAction movies: {len(action_movies)}")
    print(action_movies[['itemID', 'movie_title', 'genre']].head(10))
    
    # Get all Comedy movies
    comedy_movies = item_features_df[item_features_df['Comedy'] == 1]
    print(f"\nComedy movies: {len(comedy_movies)}")
    print(comedy_movies[['itemID', 'movie_title', 'genre']].head(10))
    
    # Movies with multiple genres
    multi_genre = item_features_df[item_features_df['genre'].str.contains('\|')]
    print(f"\nMovies with multiple genres: {len(multi_genre)}")
    print(multi_genre[['itemID', 'movie_title', 'genre']].head(10))