from pathlib import Path
import pandas as pd
from xgboost import XGBRegressor

FEATURES = ['PULocationID','DOLocationID','pickup_hour','pickup_dayofweek','pickup_month','is_weekend']

def load_model():
    model = XGBRegressor()
    model.load_model(Path(__file__).with_name('taxi_model.ubj'))
    return model

def predict(model, pickup, dropoff, day, time):
    frame = pd.DataFrame([[pickup, dropoff, time.hour, day.weekday(), day.month, int(day.weekday() >= 5)]], columns=FEATURES)
    for col in FEATURES[:2]:
        frame[col] = frame[col].astype('int16').astype('category')
    return float(model.predict(frame)[0])
