import os
import numpy as np
import tensorflow as tf
from models.ncf.ncf_dataset import NCFDataset
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from time import time
import logging
import math

logger = logging.getLogger(__name__)
MODEL_CHECKPOINT = "model_keras.h5"

class NCF:
    def __init__(
        self,
        n_users,
        n_items,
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
        self.model_type = model_type.lower()
        self.n_factors = n_factors
        self.layer_sizes = layer_sizes
        self.n_epochs = n_epochs
        self.verbose = verbose
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        model_options = ["gmf", "mlp", "neumf"]
        if self.model_type not in model_options:
            raise ValueError(
                f"Wrong model type, please select one of: {model_options}"
            )
        self.model = self._create_model()
        # self.model.compile(
        #     optimizer=optimizers.Adam(learning_rate=self.learning_rate),
        #     loss='binary_crossentropy',
        #     metrics=['accuracy']
        # )
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['accuracy']
        )

    def _create_model(self):

        user_input= layers.Input(shape=(1,),name='user_input', dtype='int32')
        item_input= layers.Input(shape=(1,),name='item_input', dtype='int32')

        gmf_user_embedding = layers.Embedding(
            input_dim=self.n_users,
            output_dim=self.n_factors,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0,stddev=0.01,seed=self.seed
            ),
            name="gmf_user_embedding"
        )(user_input)

        gmf_item_embedding= layers.Embedding(
            input_dim=self.n_items,
            output_dim=self.n_factors,
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0,stddev=0.01,seed=self.seed
            ),
            name="gmf_item_embedding"
        )(item_input)

        gmf_user_latent = layers.Flatten()(gmf_user_embedding)
        gmf_item_latent = layers.Flatten()(gmf_item_embedding)
        gmf_vector = layers.Multiply()([gmf_user_latent, gmf_item_latent])

        # MLP part
        mlp_user_embedding = layers.Embedding(
            input_dim=self.n_users,
            output_dim=int(self.layer_sizes[0] / 2),
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0, stddev=0.01, seed=self.seed
            ),
            name='mlp_user_embedding'
        )(user_input)
        
        mlp_item_embedding = layers.Embedding(
            input_dim=self.n_items,
            output_dim=int(self.layer_sizes[0] / 2),
            embeddings_initializer=keras.initializers.TruncatedNormal(
                mean=0.0, stddev=0.01, seed=self.seed
            ),
            name='mlp_item_embedding'
        )(item_input)

        mlp_user_latent = layers.Flatten()(mlp_user_embedding)
        mlp_item_latent = layers.Flatten()(mlp_item_embedding)
        mlp_vector = layers.Concatenate()([mlp_user_latent, mlp_item_latent])


        for layer_size in self.layer_sizes[1:]:
            mlp_vector=layers.Dense(
                layer_size,
                activation='relu',
                kernel_initializer = keras.initializers.VarianceScaling(
                    scale=1.0, mode='fan_avg', distribution='uniform', seed=self.seed
                )
            )(mlp_vector)

        
        if self.model_type == "gmf":
            output=layers.Dense(
                1,
                activation='sigmoid',
                use_bias=False,
                kernel_initializer=keras.initializers.VarianceScaling(
                    scale=1.0,mode='fan_avg',distribution='uniform', seed=self.seed
                ),
                name='output'
            )(gmf_vector)

        elif self.model_type == "mlp":
            output=layers.Dense(
                1,
                activation='sigmoid',
                use_bias=False,
                kernel_initializer=keras.initializers.VarianceScaling(
                    scale=1.0, mode='fan_avg', distribution='uniform', seed=self.seed
                ),name='output'
            )(mlp_vector)

        elif self.model_type == 'neumf':
            ncf_vector=layers.Concatenate()([gmf_vector,mlp_vector])
            output=layers.Dense(
                1,
                activation='linear',
                use_bias=False,
                kernel_initializer=keras.initializers.VarianceScaling(
                    scale=1.0,mode='fan_avg',distribution='uniform', seed=self.seed
                ),name='output'

            )(ncf_vector)
        # elif self.model_type == 'neumf':
        #     ncf_vector=layers.Concatenate()([gmf_vector,mlp_vector])
        #     output=layers.Dense(
        #         1,
        #         activation='sigmoid',
        #         use_bias=False,
        #         kernel_initializer=keras.initializers.VarianceScaling(
        #             scale=1.0,mode='fan_avg',distribution='uniform', seed=self.seed
        #         ),name='output'

        #     )(ncf_vector)

        model = models.Model(inputs=[user_input,item_input],outputs=output)
        return model
    
    def save(self, dir_name):
        """Save model parameters

        Args:
            dir_name (str): Directory name to save the model
        """
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
        self.model.save(os.path.join(dir_name, MODEL_CHECKPOINT))

    def load(self, gmf_dir=None, mlp_dir=None, neumf_dir=None, alpha=0.5):
        """Load model parameters

        Args:
            gmf_dir (str): Directory name for GMF model.
            mlp_dir (str): Directory name for MLP model.
            neumf_dir (str): Directory name for NeuMF model.
            alpha (float): Concatenation hyper-parameter for GMF and MLP output layer.
        """
        if self.model_type == 'gmf' and gmf_dir is not None:
            self.model = keras.models.load_model(os.path.join(gmf_dir, MODEL_CHECKPOINT))
            
        elif self.model_type == 'mlp' and mlp_dir is not None:
            self.model = keras.models.load_model(os.path.join(mlp_dir, MODEL_CHECKPOINT))
            
        elif self.model_type == 'neumf' and neumf_dir is not None:
            self.model = keras.models.load_model(os.path.join(neumf_dir, MODEL_CHECKPOINT))
            
        elif self.model_type == 'neumf' and gmf_dir is not None and mlp_dir is not None:
            self._load_neumf(gmf_dir, mlp_dir, alpha)
            
        else:
            raise NotImplementedError("Invalid loading configuration")
        
    def _load_neumf(self, gmf_dir, mlp_dir, alpha):
        """Load GMF and MLP models and combine them for NeuMF"""
        gmf_model = keras.models.load_model(os.path.join(gmf_dir, MODEL_CHECKPOINT))
        mlp_model = keras.models.load_model(os.path.join(mlp_dir, MODEL_CHECKPOINT))

        # Load GMF embeddings
        for layer in self.model.layers:
            if 'gmf' in layer.name:
                for gmf_layer in gmf_model.layers:
                    if gmf_layer.name == layer.name:
                        layer.set_weights(gmf_layer.get_weights())

        # Load MLP embeddings and layers
        for layer in self.model.layers:
            if 'mlp' in layer.name:
                for mlp_layer in mlp_model.layers:
                    if mlp_layer.name == layer.name:
                        layer.set_weights(mlp_layer.get_weights())

        # Combine output layers
        gmf_output_weights = gmf_model.get_layer('output').get_weights()[0]
        mlp_output_weights = mlp_model.get_layer('output').get_weights()[0]
        combined_weights = np.concatenate([
            alpha * gmf_output_weights,
            (1 - alpha) * mlp_output_weights
        ], axis=0)
        
        self.model.get_layer('output').set_weights([combined_weights])


    def fit(self,data):
        self.user2id = data.user2id
        self.item2id = data.item2id
        self.id2user = data.id2user
        self.id2item = data.id2item
        
        for epoch in range(1,self.n_epochs + 1):
            train_begin=time()
            epoch_losses=[]

            for user_input, item_input , labels in data.train_loader(self.batch_size):

                user_ids= np.array([self.user2id[x] for x in user_input])
                item_ids= np.array([self.item2id[x] for x in item_input])
                labels_array=np.array(labels)

                history = self.model.train_on_batch(
                    [user_ids,item_ids],
                    labels_array
                )
                epoch_losses.append(history)
            
            train_time = time() - train_begin

            if self.verbose and epoch % self.verbose == 0:
                logger.info(
                    f"Epoch {epoch} [{train_time:.2f}s]: train_loss = {np.mean(epoch_losses):.6f}"
                )


    def predict(self, user_input, item_input, is_list=False):
        """Predict ratings

        Args:
            user_input: User ID or list of user IDs
            item_input: Item ID or list of item IDs
            is_list (bool): Whether inputs are lists

        Returns:
            Predicted rating(s)
        """
        if is_list:
            user_ids = np.array([self.user2id[x] for x in user_input])
            item_ids = np.array([self.item2id[x] for x in item_input])
            predictions = self.model.predict([user_ids, item_ids], verbose=0)
            return predictions.flatten().tolist()
        else:
            user_id = np.array([self.user2id[user_input]])
            item_id = np.array([self.item2id[item_input]])
            prediction = self.model.predict([user_id, item_id], verbose=0)
            return float(prediction[0][0])
        
    