import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
from config import settings
from utils.audio import decode_base64_audio, check_ffmpeg
from models.detector import AudioDetector

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("api")

# Global dependencies
detector = AudioDetector()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting API...")
    if not check_ffmpeg():
        logger.error("FFmpeg not found! Audio processing will fail.")
    
    try:
        detector.load_model()
    except Exception as e:
        logger.critical(f"Failed to load AI model on startup: {e}")
        # We might continue running to serve health checks, or fail hard.
        # For now, we'll log critical error.
    
    yield
    # Shutdown logic if needed
    logger.info("Shutting down API...")

app = FastAPI(title="AI Voice Detector API", lifespan=lifespan)

# --- Dependencies ---
async def verify_api_key(x_api_key: str = Header(..., description="API Key for authentication")):
    if x_api_key != settings.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

# --- Pydantic Models ---
class VoiceRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

class VoiceResponse(BaseModel):
    status: str
    language: str
    classification: str
    confidenceScore: float
    explanation: str

class ErrorResponse(BaseModel):
    status: str
    message: str

# --- Endpoints ---

@app.get("/health")
def health_check():
    model_status = "loaded" if detector.model is not None else "not_loaded"
    return {"status": "ok", "model_status": model_status}

@app.post("/api/voice-detection", response_model=VoiceResponse, responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def detect_voice(req: VoiceRequest, api_key: str = Depends(verify_api_key)):
    # Basic validation
    supported_formats = ["mp3", "wav", "m4a"] # simplified check
    if req.language.lower() not in ["english", "hindi", "tamil", "telugu", "malayalam"]:
         # Strict requirement from previous code, though model is 'en', we keep logic
         raise HTTPException(status_code=400, detail="Unsupported language")

    try:
        # Decode Audio
        audio = decode_base64_audio(req.audioBase64)
        
        # Predict
        label, confidence, explanation = detector.predict(audio, language=req.language)

        return VoiceResponse(
            status="success",
            language=req.language,
            classification=label,
            confidenceScore=round(confidence, 3),
            explanation=explanation
        )

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        logger.error(f"Processing error: {re}")
        raise HTTPException(status_code=500, detail="Internal processing error")
    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail="An unexpected error occurred")
