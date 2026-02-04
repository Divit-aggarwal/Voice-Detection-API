import sys
import os
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from config import settings

# Add parent directory to path so we can import main values
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock the expensive model loading part
with patch("models.detector.AudioDetector.load_model") as mock_load:
    from main import app, detector

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_unauthorized_access():
    data = {
        "language": "English",
        "audioFormat": "mp3",
        "audioBase64": "dummy_base64"
    }
    response = client.post("/api/voice-detection", json=data, headers={"x-api-key": "wrong_key"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API Key"

@patch("models.detector.AudioDetector.predict")
@patch("main.decode_base64_audio")
def test_voice_detection_success(mock_decode, mock_predict):
    # Setup mocks
    mock_decode.return_value = "fake_numpy_array"
    mock_predict.return_value = ("AI_GENERATED", 0.95, "Test explanation")
    
    headers = {"x-api-key": "sk_test_123456789"}
    data = {
        "language": "English",
        "audioFormat": "mp3",
        "audioBase64": "dummy_base64"
    }
    
    response = client.post("/api/voice-detection", json=data, headers=headers)
    
    assert response.status_code == 200
    json_resp = response.json()
    assert json_resp["status"] == "success"
    assert json_resp["classification"] == "AI_GENERATED"
    assert json_resp["confidenceScore"] == 0.95

def test_invalid_language():
    headers = {"x-api-key": "sk_test_123456789"}
    data = {
        "language": "Mars",
        "audioFormat": "mp3",
        "audioBase64": "dummy_base64"
    }
    
    response = client.post("/api/voice-detection", json=data, headers=headers)
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported language"
