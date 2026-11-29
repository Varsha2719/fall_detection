# 🚨 Smart Fall Detection & Emergency Alert

A machine learning project that detects falls from accelerometer data and sends an emergency alert.

## 🔗 Links
- **Live Demo:** [Open the app](https://falldetection-fzvv4ars8shcwcfsb9sohs.streamlit.app/)
- **GitHub Repo:** [Varsha2719/fall_detection](https://github.com/Varsha2719/fall_detection)

## How it works
1. Accelerometer readings (x, y, z) are split into windows of 100 samples
2. Features are extracted from each window (magnitude max/min/mean/std, per-axis mean/std)
3. A Random Forest classifier predicts: normal activity (ADL) or fall
4. If a fall is detected, an emergency alert is triggered (Telegram bot)

## Project structure
| File | Purpose |
|---|---|
| `utils.py` | Feature extraction |
| `train.py` | Trains the model and prints precision, recall, confusion matrix |
| `detect.py` | Detects a fall and sends the Telegram alert |
| `app.py` | Streamlit web demo |
| `requirements.txt` | Python dependencies |

## Run locally
```bash
git clone https://github.com/Varsha2719/fall_detection.git
cd fall_detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train.py
python detect.py
streamlit run app.py
```

## Telegram alert setup (optional)
1. Create a bot with **@BotFather** and copy the token
2. Get your chat id from **@userinfobot**
3. Set `TOKEN` and `CHAT_ID` in `detect.py`

Without these, the alert is printed in the terminal instead.

## Tech stack
Python, NumPy, scikit-learn, joblib, Streamlit, Telegram Bot API

## Note
The demo currently uses synthetic accelerometer data to test the pipeline. Evaluation on a real dataset (SisFall / MobiAct) is the next phase.

## Future scope
- Train on real datasets (SisFall / MobiAct)
- Hardware version with MPU6050 + ESP32
- GPS location in the alert
- "I'm OK" cancel button to reduce false alarms

## Author
Varsha