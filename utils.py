import numpy as np

def features(w):  # w shape: (N, 3)
    mag = np.linalg.norm(w, axis=1)
    return [mag.max(), mag.min(), mag.mean(), mag.std(), mag.max() - mag.min(),
            *w.mean(0), *w.std(0)]