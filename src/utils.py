import joblib
from tensorflow.keras.models import load_model

def save_model(model, path):
    if path.endswith(".pkl"):
        joblib.dump(model, path)
    else:
        model.save(path)

def load_saved_model(path):
    if path.endswith(".pkl"):
        return joblib.load(path)
    else:
        return load_model(path)