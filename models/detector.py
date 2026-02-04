import os
import joblib
import torch
import numpy as np
import logging
from transformers import AutoFeatureExtractor, AutoModel
from config import settings

logger = logging.getLogger(__name__)

class AudioDetector:
    def __init__(self):
        self.feature_extractor = None
        self.model = None
        self.classifier = None
        self.model_id = settings.MODEL_ID
    
    def load_model(self):
        """Loads the Wav2Vec2 model and the custom classifier."""
        logger.info(f"Loading feature extractor: {self.model_id}...")
        try:
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
            self.model = AutoModel.from_pretrained(self.model_id)
            
            # Load custom classifier
            if os.path.exists(settings.CLASSIFIER_PATH):
                self.classifier = joblib.load(settings.CLASSIFIER_PATH)
                logger.info("Custom classifier loaded successfully.")
            else:
                 raise RuntimeError(f"Classifier not found at {settings.CLASSIFIER_PATH}")
                 
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Could not load model assets: {e}")

    def predict(self, audio: np.ndarray, language: str = "english"):
        """
        Analyzes audio and returns label, confidence, and explanation.
        """
        if self.model is None or self.classifier is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if len(audio) < settings.MIN_AUDIO_LEN:
            return "HUMAN", 0.5, "Audio too short for reliable analysis"

        try:
            with torch.no_grad():
                inputs = self.feature_extractor(
                    audio, 
                    sampling_rate=settings.SAMPLE_RATE, 
                    return_tensors="pt", 
                    padding=True
                )
                outputs = self.model(**inputs)
                # Mean pooling for embedding
                embedding = torch.mean(outputs.last_hidden_state, dim=1).squeeze().numpy()
                
                # Reshape for sklearn (1, -1)
                embedding = embedding.reshape(1, -1)
                
                # Predict
                probs = self.classifier.predict_proba(embedding)[0]
                pred_idx = np.argmax(probs) # 0=AI, 1=Human (based on training)
                confidence = float(probs[pred_idx])
                
                if pred_idx == 0:
                    label = "AI_GENERATED"
                    explanation = "Deepfake signature detected by custom classifier"
                else:
                    label = "HUMAN"
                    explanation = "Natural voice signature confirmed"

                return label, confidence, explanation

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise RuntimeError("Error during model inference")
