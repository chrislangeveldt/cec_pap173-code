import random
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import warnings
import numpy as np

class Centroid:
    def __init__(self):
        self.centre = None
        self.class_label = None
        self.std_dev = None


def random_index_based_on_weights(weights: list, rng: random.Random):
    prob_sum = sum(weights)
    val = rng.random() * prob_sum
    index = 0
    sum_value = 0.0
    while (sum_value <= val) & (index < len(weights)):
        sum_value += weights[index]
        index += 1
    return index - 1

class RandomRBF():
    def __init__(self, seed_model, seed_sample, 
        n_classes, n_features, n_centroids,
    ):
        self.seed_sample = seed_sample
        self.seed_model = seed_model
        self.n_classes = n_classes
        self.n_features = n_features
        self.n_centroids = n_centroids
        self.centroids: list = []
        self.centroid_weights: list = []
        self.target_values = [i for i in range(self.n_classes)]

    def __iter__(self):
        self._generate_centroids()
        rng_sample = random.Random(self.seed_sample)

        while True:
            x, y = self._generate_sample(rng_sample)
            yield x, y

    def _generate_sample(self, rng_sample: random.Random):
        idx = random_index_based_on_weights(self.centroid_weights, rng_sample)
        current_centroid = self.centroids[idx]
        att_vals = dict()
        magnitude = 0.0
        for i in range(self.n_features):
            att_vals[i] = (rng_sample.random() * 2.0) - 1.0
            magnitude += att_vals[i] * att_vals[i]
        magnitude = magnitude**0.5
        desired_mag = rng_sample.gauss(0, 1) * current_centroid.std_dev
        scale = desired_mag / magnitude
        x = {i: current_centroid.centre[i] + att_vals[i] * scale for i in range(self.n_features)}
        y = current_centroid.class_label
        return x, y

    def _generate_centroids(self):
        rng_model = random.Random(self.seed_model)
        self.centroids = []
        self.centroid_weights = []

        # First, create one centroid for each class
        for class_id in range(self.n_classes):
            self.centroids.append(Centroid())
            rand_centre = []
            for _ in range(self.n_features):
                rand_centre.append(rng_model.random())
            self.centroids[class_id].centre = rand_centre
            self.centroids[class_id].class_label = class_id  # Ensure each class gets one
            self.centroids[class_id].std_dev = rng_model.random()
            self.centroid_weights.append(rng_model.random())

        # Then, create the remaining centroids
        for i in range(self.n_classes, self.n_centroids):
            self.centroids.append(Centroid())
            rand_centre = []
            for _ in range(self.n_features):
                rand_centre.append(rng_model.random())
            self.centroids[i].centre = rand_centre
            self.centroids[i].class_label = rng_model.randint(0, self.n_classes - 1)
            self.centroids[i].std_dev = rng_model.random()
            self.centroid_weights.append(rng_model.random())


class RandomRBFDrift(RandomRBF):
    def __init__(self, seed_model, seed_sample,
        n_classes, n_features, n_centroids,
        change_speed, n_drift_centroids,
    ):
        super().__init__(
            seed_model=seed_model,
            seed_sample=seed_sample,
            n_classes=n_classes,
            n_features=n_features,
            n_centroids=n_centroids,
        )
        self.rng_drift = random.Random(seed_model)

        self.change_speed = change_speed
        
        if n_drift_centroids <= n_centroids:
            self.n_drift_centroids = n_drift_centroids
        else:
            warnings.warn(
                f"n_drift_centroids ({n_drift_centroids}) can not be larger than"
                f"n_centroids ({n_centroids}). Will use n_centroids instead."
            )
            self.n_drift_centroids = n_centroids
        self.centroid_speed = None

    def __iter__(self):
        self._generate_centroids()
        rng_sample = random.Random(self.seed_sample)

        while True:
            x, y = self._generate_sample(rng_sample)
            yield x, y

    def _generate_centroids(self):
        super()._generate_centroids()
        rng_model = random.Random(self.seed_model)
        self.centroid_speed = []

        for i in range(self.n_drift_centroids):
            rand_speed = [0] * self.n_features
            norm_speed = 0.0

            for j in range(self.n_features):
                # rand_speed[j] = rng_model.random()
                rand_speed[j] = rng_model.uniform(-1, 1)
                norm_speed += rand_speed[j] * rand_speed[j]

            norm_speed = norm_speed**0.5

            for j in range(self.n_features):
                rand_speed[j] /= norm_speed


            self.centroid_speed.append(rand_speed)
    
    def _move_centroids(self):
        for i in range(self.n_drift_centroids):
            # Generate a random unit vector in the feature space
            random_vector = np.array([self.rng_drift.uniform(-1, 1) for _ in range(self.n_features)])
            random_unit_vector = random_vector / np.linalg.norm(random_vector)
            # Update the centroid's position
            self.centroids[i].centre = [
                self.centroids[i].centre[j] + random_unit_vector[j] * self.rng_drift.uniform(self.change_speed[0], self.change_speed[1])
                for j in range(self.n_features)
            ]
                
def get_rbf_data(environment="static", drift_magnitude=None, drift_frequency=None,
                 n_classes=5, n_features=10, n_centroids=20, seed=42):
    rng = random.Random(seed)

    if environment == "static":
        change_speed = [0.0, 0.0]
        split = 10000
    elif environment == "drift":
        magnitude_map = {
            "gradual": [0.05, 0.1],
            "moderate": [0.15, 0.25],
            "abrupt": [0.35, 0.5]
        }
        frequency_map = {
            "infrequent": 5000,
            "periodic": 2500,
            "frequent": 1000
        }
        bs = magnitude_map.get(drift_magnitude)
        split = frequency_map.get(drift_frequency)
        if bs is None or split is None:
            raise ValueError("Invalid magnitude or frequency")
        
        # change_speed = rng.uniform(bs[0], bs[1])
        change_speed = bs.copy()
    else:
        raise ValueError("Invalid environment")
    

    rbf = RandomRBFDrift(seed_model=seed, seed_sample=seed, 
                        n_classes=n_classes, n_features=n_features, 
                        n_centroids=n_centroids, change_speed=change_speed, n_drift_centroids=n_centroids)

    data = []
    rbf_iterator = iter(rbf)  # Create the iterator once
    centroids = [] # store all centroids after each change
    
    current_split = 0
    for i in range(10000):
        if i % split == 0 and i != 0 and environment == "drift":
            # only move centroids if the environment is drift
            rbf._move_centroids()
            # store the centroids after each chang
            for c in rbf.centroids:
                centroids.append({"split":current_split, "label":c.class_label, "sd":c.std_dev, **dict(enumerate(c.centre))})   
            current_split += 1
        x, y = next(rbf_iterator)  # Use the same iterator
        data.append({**x, 'y': y})

        if i == 0:
            # Store the initial centroids
            for c in rbf.centroids:
                centroids.append({"split":current_split, "label":c.class_label, "sd":c.std_dev, **dict(enumerate(c.centre))})   
            current_split += 1

    return pd.DataFrame(data), pd.DataFrame(centroids)


class RandomRBFDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        x = torch.tensor(item.drop('y').values, dtype=torch.float)
        y = torch.tensor(item['y'], dtype=torch.float)
        return x, y
    
def get_rbf_dataloader(data, batch_size=32, shuffle=True):
    dataset = RandomRBFDataset(data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader        