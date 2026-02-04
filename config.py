import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    API_KEY: str = "sk_test_123456789"
    # Switching to standard base model for feature extraction
    MODEL_ID: str = "facebook/wav2vec2-base" 
    CLASSIFIER_PATH: str = "custom_classifier.joblib"
    SAMPLE_RATE: int = 16000
    MIN_AUDIO_LEN: int = 16000  # Minimum samples required
    
    class Config:
        env_file = ".env"

settings = Settings()
