import sys
from pathlib import Path
import joblib

def predict(text, model_path="outputs/feedback_sentiment.joblib"):
    if not isinstance(text, str):
        raise TypeError("Feedback must be text")
    if not text.strip():
        raise ValueError("Feedback cannot be blank")
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError("Train the model first by running: python run.py")
    model = joblib.load(path)
    return model.predict([text])[0]

if __name__ == "__main__":
    user_text = " ".join(sys.argv[1:])
    print("Predicted sentiment:", predict(user_text))
