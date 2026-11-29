import numpy as np, joblib, requests
from utils import features

TOKEN = ""      # Telegram token yahan quotes ke andar daalna (abhi khali rehne do)
CHAT_ID = ""    # Telegram chat id yahan quotes ke andar daalna (abhi khali rehne do)
model = joblib.load("fall_model.pkl")

def send_alert(msg):
    if not TOKEN or not CHAT_ID:
        print("ALERT (Telegram not set):", msg)
        return
    requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                  data={"chat_id": CHAT_ID, "text": msg})

def check_window(window):
    if model.predict([features(window)])[0] == 1:
        send_alert("🚨 Fall detected! Please check immediately.")
        return True
    return False

# Demo: fake fall
w = np.random.normal([0, 0, 9.8], 0.5, (100, 3))
w[40:43] += 30
w[43:] = [9.8, 0, 0]
print("Fall detected:", check_window(w))