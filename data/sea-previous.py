import random
import pandas as pd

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



def get_sea_data(environment: str="static", magnitude: str="small", frequency: str="small", seed: int = None):
    rng = random.Random(seed)
    
    threshold = 9
    sea = SEA(bounds=[0, 10], threshold=threshold, noise=0.1, seed=42)

    if environment == "static":
        bs = None
        split = 10000

    elif environment == "drift":
        if magnitude == "small":
            bs = [0.5, 1] # 5-10 percent of the feature bounds
        elif magnitude == "medium": 
            bs = [1.5, 2.5] 
            
        elif magnitude == "large":  
            bs = [3.5, 5]
        else:
            print("Invalid magnitude")
            return
        
        if frequency == "small":
            split = 5000
        elif frequency == "medium":
            split = 2500
        elif frequency == "large":
            split = 1000
        else:
            print("Invalid frequency")
            return

    else:
        print("Invalid environment")
        return


    thresholds = [9]

    previous_change_is_positive = True # we will try and keep the tendency of change with 75% change

    data = []
    sea_iterator = iter(sea)  # Create the iterator once

    for i in range(10000):
        if i != 0 and i % split == 0:
            change = rng.uniform(bs[0], bs[1])
            if not previous_change_is_positive:
                change = -change
                
            if rng.uniform(0,1) > 0.70: # 70% chance of maintaing change tendency/direction
                change = -change

            threshold = sea.threshold + change

            if threshold < 3 or threshold > 17:
                change = -change
                threshold = sea.threshold + change
            
            if change > 0:
                previous_change_is_positive = True
            else:
                previous_change_is_positive = False

            sea.threshold = threshold
            thresholds.append(threshold)
        x, y = next(sea_iterator)  # Use the same iterator
        data.append({**x, 'y': y})

    data = pd.DataFrame(data)

    return data, thresholds