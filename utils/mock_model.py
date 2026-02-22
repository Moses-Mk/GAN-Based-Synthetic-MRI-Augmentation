import random

def mock_predict():
    """
    Placeholder for future ML model.
    """
    classes = ["CN", "EMCI", "AD"]
    prediction = random.choice(classes)
    confidence = random.uniform(0.70, 0.95)
    return prediction, confidence
