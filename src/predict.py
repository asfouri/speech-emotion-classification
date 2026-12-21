"""Use the trained model on new recordings."""
import joblib

from . import speech_descriptors as smile
from .model_inputs import recording_row


def load_model(path):
    """Load a trained model bundle and prepare the feature extractors."""
    bundle = joblib.load(path)
    smile.init()
    return bundle


def predict_recording(source, bundle):
    """
    Classify one recording.

    Parameters:
        source: Path or binary file object with the audio.
        bundle: Trained model from load_model().

    Returns:
        (emotion, scores): the predicted label, and the Ridge decision score of
        each emotion. The scores are not probabilities.
    """
    model = bundle["model"]
    frame = recording_row(source, bundle)
    scores = model.decision_function(frame)[0]
    return str(model.predict(frame)[0]), dict(zip(model.classes_.tolist(), scores.tolist()))
