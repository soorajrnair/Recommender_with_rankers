import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from time import time
import logging

logger = logging.getLogger(__name__)
MODEL_CHECKPOINT = "model_keras.h5"

class NCF:
    def __init__(
        self,
        n_users,
        n_items,
        n_user_features=0,
        n_item_features=0,
        model_type="NeuMF",
        n_factors=8,
        layer_sizes=[16, 8, 4],
        n_epochs=50,
        batch_size=64,
        learning_rate=5e-3,
        verbose=1,
        seed=None,
    ):
        if seed is not None:
            tf.random.set_seed(seed)
            np.random.seed(seed)
        self.seed = seed
        self.n_users = n_users
        self.n_items = n_items
        self.n_user_features = n_user_features
        self.n_item_features = n_item_features
        self.model_type = model_type.lower()
        self.n_factors = n_factors
        self.layer_sizes = layer_sizes
        self.n_epochs = n_epochs
        self.verbose = verbose
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        model_options = ["gmf", "mlp", "neumf"]
        if self.model_type not in model_options:
            raise ValueError(f"Wrong model type, please select one of: {model_options}")

        self.model = self._create_model()
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['accuracy']
        )

    def _create_model(self):
        # Inputs
        user_input = layers.Input(shape=(1,), name='user_input', dtype='int32')
        item_input = layers.Input(shape=(1,), name='item_input', dtype='int32')
        user_feat_input = layers.Input(shape=(self.n_user_features,), name='user_feat_input', dtype='float32')
        item_feat_input = layers.Input(shape=(self.n_item_features,), name='item_feat_input', dtype='float32')

        # GMF embeddings
        gmf_user_emb = layers.Embedding(self.n_users, self.n_factors,
                                        embeddings_initializer=keras.initializers.TruncatedNormal(stddev=0.01, seed=self.seed),
                                        name='gmf_user_emb')(user_input)
        gmf_item_emb = layers.Embedding(self.n_items, self.n_factors,
                                        embeddings_initializer=keras.initializers.TruncatedNormal(stddev=0.01, seed=self.seed),
                                        name='gmf_item_emb')(item_input)

        gmf_user_latent = layers.Flatten()(gmf_user_emb)
        gmf_item_latent = layers.Flatten()(gmf_item_emb)

        # Feature latent vectors
        user_feat_latent = layers.Dense(self.n_factors, activation='relu')(user_feat_input)
        item_feat_latent = layers.Dense(self.n_factors, activation='relu')(item_feat_input)

        # Combine embeddings + features
        gmf_vector = layers.Multiply()([
            layers.Add()([gmf_user_latent, user_feat_latent]),
            layers.Add()([gmf_item_latent, item_feat_latent])
        ])

        # MLP embeddings
        mlp_user_emb = layers.Embedding(self.n_users, int(self.layer_sizes[0]/2),
                                        embeddings_initializer=keras.initializers.TruncatedNormal(stddev=0.01, seed=self.seed),
                                        name='mlp_user_emb')(user_input)
        mlp_item_emb = layers.Embedding(self.n_items, int(self.layer_sizes[0]/2),
                                        embeddings_initializer=keras.initializers.TruncatedNormal(stddev=0.01, seed=self.seed),
                                        name='mlp_item_emb')(item_input)

        mlp_user_latent = layers.Flatten()(mlp_user_emb)
        mlp_item_latent = layers.Flatten()(mlp_item_emb)

        # Concatenate embeddings + features
        mlp_vector = layers.Concatenate()([
            mlp_user_latent + user_feat_latent,
            mlp_item_latent + item_feat_latent
        ])

        # MLP hidden layers
        for layer_size in self.layer_sizes[1:]:
            mlp_vector = layers.Dense(layer_size, activation='relu',
                                      kernel_initializer=keras.initializers.VarianceScaling(scale=1.0, mode='fan_avg', distribution='uniform', seed=self.seed))(mlp_vector)

        # Output layer
        if self.model_type == "gmf":
            output = layers.Dense(1, activation='sigmoid', use_bias=False,
                                  kernel_initializer=keras.initializers.VarianceScaling(seed=self.seed),
                                  name='output')(gmf_vector)
        elif self.model_type == "mlp":
            output = layers.Dense(1, activation='sigmoid', use_bias=False,
                                  kernel_initializer=keras.initializers.VarianceScaling(seed=self.seed),
                                  name='output')(mlp_vector)
        elif self.model_type == "neumf":
            ncf_vector = layers.Concatenate()([gmf_vector, mlp_vector])
            output = layers.Dense(1, activation='linear', use_bias=False,
                                  kernel_initializer=keras.initializers.VarianceScaling(seed=self.seed),
                                  name='output')(ncf_vector)

        # Model
        model = models.Model(inputs=[user_input, item_input, user_feat_input, item_feat_input], outputs=output)
        return model

    def fit(self, data):
        """
        data: object with
            data.user2id, data.item2id, data.id2user, data.id2item
            data.train_loader(batch_size) yielding user_input, item_input, labels
            data.user_features_dict, data.item_features_dict (ID -> feature vector)
        """
        self.user2id = data.user2id
        self.item2id = data.item2id
        
        self.user_features_dict = data.user_features_dict
        self.item_features_dict = data.item_features_dict

        for epoch in range(1, self.n_epochs + 1):
            train_begin = time()
            epoch_losses = []

            for user_input, item_input, labels in data.train_loader(self.batch_size):
                user_ids = np.array([self.user2id[x] for x in user_input])
                item_ids = np.array([self.item2id[x] for x in item_input])
                labels_array = np.array(labels)

                user_feats_array = np.array([self.user_features_dict[u] for u in user_input])
                item_feats_array = np.array([self.item_features_dict[i] for i in item_input])

                history = self.model.train_on_batch(
                    [user_ids, item_ids, user_feats_array, item_feats_array],
                    labels_array
                )
                epoch_losses.append(history[0])  # loss

            train_time = time() - train_begin
            if self.verbose:
                logger.info(f"Epoch {epoch} [{train_time:.2f}s]: train_loss = {np.mean(epoch_losses):.6f}")

    def predict(self, user_input, item_input, user_feat=None, item_feat=None, is_list=False):
        if is_list:
            user_ids = np.array([self.user2id[x] for x in user_input])
            item_ids = np.array([self.item2id[x] for x in item_input])
            user_feats_array = np.array([self.user_features_dict[u] for u in user_input]) if user_feat is None else np.array(user_feat)
            item_feats_array = np.array([self.item_features_dict[i] for i in item_input]) if item_feat is None else np.array(item_feat)
            predictions = self.model.predict([user_ids, item_ids, user_feats_array, item_feats_array], verbose=0)
            return predictions.flatten().tolist()
        else:
            user_id = np.array([self.user2id[user_input]])
            item_id = np.array([self.item2id[item_input]])
            user_feat_vec = np.array([self.user_features_dict[user_input]]) if user_feat is None else np.array([user_feat])
            item_feat_vec = np.array([self.item_features_dict[item_input]]) if item_feat is None else np.array([item_feat])
            prediction = self.model.predict([user_id, item_id, user_feat_vec, item_feat_vec], verbose=0)
            return float(prediction[0][0])