import numpy as np

class SVDRecommender:
    def __init__(self, R, n_factors=10, 
                 lr_all=0.005, reg_all=0.02, epochs=30,verbose=True):
        self.R = R
        self.num_users, self.num_items = R.shape
        self.n_factors = n_factors
        self.lr_all = lr_all  # Not actually used in ALS (it's for SGD)
        self.reg_all = reg_all
        self.epochs = epochs
        self.verbose=verbose
        
        # Initialize embeddings(user embedding , item embedding , user bias , item bias and global avg )
        self.U = np.random.rand(self.num_users, self.n_factors)
        self.V = np.random.rand(self.num_items, self.n_factors)
        self.b_u=np.zeros(self.num_users)
        self.b_i=np.zeros(self.num_items)
        self.mu=np.mean(self.R[self.R>0])

    def fit(self):
        """Train the model using SVD and SGD """
        user_indices,item_indices =np.where(self.R >0) 
        n_ratings=len(user_indices)

        for epoch in range(self.epochs):
            shuffle_idicies=np.random.permutation(n_ratings)
            epoch_loss=0

            for idx in shuffle_idicies:
                u=user_indices[idx]
                i=item_indices[idx]
                r_ui=self.R[u,i]

                pred_ui=self.U[u]@ self.V[i]
                pred_ui += self.mu + self.b_u[u] + self.b_i[i]

                error_ui=r_ui-pred_ui

                epoch_loss+=error_ui**2

                self.b_u[u]=self.b_u[u] + self.lr_all*(error_ui - self.reg_all*self.b_u[u])
                self.b_i[i]=self.b_i[i] + self.lr_all*(error_ui - self.reg_all*self.b_i[i])

                old_U=self.U[u]
                self.U[u] += self.lr_all*(error_ui*self.V[i] + self.reg_all*self.U[u] )
                self.V[i] += self.lr_all*(error_ui*old_U + self.reg_all*self.V[i] )

            rmse=np.sqrt(epoch_loss/n_ratings)
            if self.verbose:
                print(f"Epoch {epoch + 1}/{self.epochs}: RMSE = {rmse:.4f}")


        return self

    def predict(self, user, item):
        """Predict rating for a single user-item pair"""
        pred = self.mu + self.b_u[user] + self.b_i[item]
        pred += self.U[user] @ self.V[item]
        return pred
    
    def full_prediction(self):
        """Get full rating matrix prediction"""
        pred = self.mu + self.b_u[:, np.newaxis] + self.b_i
        pred += self.U @ self.V.T
        return pred
    def recommend(self, user, n_items=10, exclude_rated=True):
        """
        Recommend top N items for a user
        
        Args:
            user: User index
            n_items: Number of items to recommend
            exclude_rated: Whether to exclude already rated items
            
        Returns:
            List of (item_index, predicted_rating) tuples
        """
        predictions = self.full_prediction()[user]
        
        if exclude_rated:
            # Mask already rated items
            rated_items = self.R[user] > 0
            predictions = predictions.copy()
            predictions[rated_items] = -np.inf
        
        # Get top N items
        top_items = np.argsort(predictions)[::-1][:n_items]
        top_scores = predictions[top_items]
        
        return list(zip(top_items, top_scores))

# Usage:
# model = ALSSVDRecommender(R, n_factors=10, reg_all=0.02, iterations=30)
# model.fit()
# prediction = model.predict(user_id, item_id)