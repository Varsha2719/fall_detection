import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from utils import features

def synth(n=1500, T=100):  # demo data: 0 = normal, 1 = fall
    X, y = [], []
    for _ in range(n):
        w = np.random.normal([0, 0, 9.8], 0.5, (T, 3))
        label = 0
        if np.random.rand() < 0.5:
            i = np.random.randint(20, 70)
            w[i:i+3] += np.random.normal(0, 25, (3, 3))
            w[i+3:] = np.random.normal([9.8, 0, 0], 0.3, (T-i-3, 3))
            label = 1
        X.append(features(w)); y.append(label)
    return np.array(X), np.array(y)

X, y = synth()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xtr, ytr)
pred = model.predict(Xte)
print(classification_report(yte, pred, target_names=["ADL", "Fall"]))
print(confusion_matrix(yte, pred))
joblib.dump(model, "fall_model.pkl")