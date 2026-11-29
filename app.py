import numpy as np, streamlit as st
from sklearn.ensemble import RandomForestClassifier
from utils import features

st.set_page_config(page_title="Fall Detection", page_icon="🚨")

def synth(n=1500, T=100):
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

@st.cache_resource
def get_model():
    X, y = synth()
    return RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)

def make_window(fall):
    w = np.random.normal([0, 0, 9.8], 0.5, (100, 3))
    if fall:
        w[40:43] += 30
        w[43:] = [9.8, 0, 0]
    return w

model = get_model()
st.title("🚨 Smart Fall Detection & Emergency Alert")
st.write("Accelerometer window → features → Random Forest → alert")

c1, c2 = st.columns(2)
w = None
if c1.button("Simulate normal activity"):
    w = make_window(False)
if c2.button("Simulate fall"):
    w = make_window(True)

if w is not None:
    st.line_chart(w)
    if model.predict([features(w)])[0] == 1:
        st.error("🚨 Fall detected! Emergency alert triggered (demo).")
    else:
        st.success("✅ Normal activity")