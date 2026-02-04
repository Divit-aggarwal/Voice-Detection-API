import base64
import subprocess
import tempfile
import os
import shutil
import logging
import numpy as np
import librosa
from config import settings

logger = logging.getLogger(__name__)

def check_ffmpeg() -> bool:
    """Check if ffmpeg is installed and available."""
    return shutil.which("ffmpeg") is not None

def decode_base64_audio(b64_string: str) -> np.ndarray:
    """
    Decodes a base64 string to a numpy array of audio samples.
    Converts to 16kHz mono.
    """
    try:
        mp3_bytes = base64.b64decode(b64_string)
    except Exception as e:
        logger.error(f"Failed to decode base64 string: {e}")
        raise ValueError("Invalid base64 string provided")

    with tempfile.TemporaryDirectory() as d:
        mp3_path = os.path.join(d, "in.mp3")
        wav_path = os.path.join(d, "out.wav")

        try:
            with open(mp3_path, "wb") as f:
                f.write(mp3_bytes)
        except IOError as e:
            logger.error(f"Failed to write temp file: {e}")
            raise RuntimeError("Internal server error during file processing")

        # Convert to 16kHz mono wav
        try:
            cmd = [
                "ffmpeg", "-y", "-i", mp3_path, 
                "-ac", "1", "-ar", str(settings.SAMPLE_RATE), 
                wav_path
            ]
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        except subprocess.CalledProcessError:
            logger.error("FFmpeg conversion failed")
            raise RuntimeError("Audio conversion failed (FFmpeg error)")
        except FileNotFoundError:
             logger.error("FFmpeg not found")
             raise RuntimeError("Audio processing dependency missing")

        try:
            # Load with librosa
            audio, _ = librosa.load(wav_path, sr=settings.SAMPLE_RATE, mono=True)
            return audio.astype(np.float32)
        except Exception as e:
            logger.error(f"Librosa load failed: {e}")
            raise RuntimeError("Failed to load audio data")
