import numpy as np

class ALSRecommender:
    def __init__(self, R, n_factors=10, 
                 lr_all=0.005, reg_all=0.02, iterations=30):
        self.R = R
        self.num_users, self.num_items = R.shape
        self.n_factors = n_factors
        self.lr_all = lr_all  # Not actually used in ALS (it's for SGD)
        self.reg_all = reg_all
        self.iterations = iterations
        
        # Initialize embeddings
        self.U = np.random.rand(self.num_users, self.n_factors)
        self.V = np.random.rand(self.num_items, self.n_factors)

    def fit(self):
        """Train the model using Alternating Least Squares"""
        for itr in range(self.iterations):
            # Update user embeddings
            for u in range(self.num_users):
                rated_items = self.R[u, :] > 0 
                v_rated = self.V[rated_items]
                if len(v_rated) == 0:
                    continue
                A = v_rated.T @ v_rated + self.reg_all * np.eye(self.n_factors)
                b = v_rated.T @ self.R[u, rated_items]
                self.U[u] = np.linalg.solve(A, b)

            # Update item embeddings
            for i in range(self.num_items):
                rated_users = self.R[:, i] > 0 
                u_rated = self.U[rated_users]
                if len(u_rated) == 0:
                    continue
                A = u_rated.T @ u_rated + self.reg_all * np.eye(self.n_factors)
                b = u_rated.T @ self.R[rated_users, i]
                self.V[i] = np.linalg.solve(A, b)

            # Calculate loss
            pred = self.U @ self.V.T
            loss = np.sum((self.R[self.R > 0] - pred[self.R > 0]) ** 2)
            print(f"Iteration {itr + 1}: loss = {loss:.4f}")
        
        return self

    def predict(self, user, item):
        """Predict rating for a single user-item pair"""
        return self.U[user] @ self.V[item]

    def full_prediction(self):
        """Get full rating matrix prediction"""
        return self.U @ self.V.T


# Usage:
# model = ALSSVDRecommender(R, n_factors=10, reg_all=0.02, iterations=30)
# model.fit()
# prediction = model.predict(user_id, item_id)