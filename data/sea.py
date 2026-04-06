import random
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

random.seed(42)

class SEA():
    def __init__(self, bounds = [0,10], threshold=8, noise=0.0, seed: int = None):
        self.bounds = bounds
        self.threshold = threshold
        self.noise = noise
        self.seed = seed

    def __iter__(self):
        rng = random.Random(self.seed)

        while True:
            x = {i: rng.uniform(self.bounds[0], self.bounds[1]) for i in range(3)}
            y = x[0] + x[1] > self.threshold

            if self.noise and rng.random() < self.noise:
                y = not y

            yield x, y

def get_sea_data(environment="static", drift_magnitude=None, drift_frequency=None, seed=42):
    rng = random.Random(seed)
    threshold = 9
    sea = SEA(bounds=[0, 10], threshold=threshold, noise=0.1, seed=seed)

    if environment == "static":
        bs = None
        split = 10000
    elif environment == "drift":
        magnitude_map = {
            "gradual": [0.5, 1],
            "moderate": [1.5, 2.5], 
            "abrupt": [3.5, 5]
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
    else:
        raise ValueError("Invalid environment")

    thresholds = [9]
    previous_change_is_positive = True
    data = []
    sea_iterator = iter(sea)

    for i in range(10000):
        if i != 0 and i % split == 0 and environment == "drift":
            change = rng.uniform(bs[0], bs[1])
            if not previous_change_is_positive:
                change = -change
                
            if rng.uniform(0, 1) > 0.70:
                change = -change

            threshold = sea.threshold + change

            if threshold < 3 or threshold > 17:
                change = -change
                threshold = sea.threshold + change
            
            previous_change_is_positive = change > 0
            sea.threshold = threshold
            thresholds.append(threshold)
            
        x, y = next(sea_iterator)
        data.append({**x, 'y': y})

    return pd.DataFrame(data), thresholds

class SEADataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        x = torch.tensor([item[0], item[1], item[2]], dtype=torch.float32)
        y = torch.tensor(item['y'], dtype=torch.float32)
        return x, y
    
def get_dataloader(data, batch_size=32, shuffle=True):
    dataset = SEADataset(data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader