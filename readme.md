# 🎙️ AI Voice Detector API

A powerful FastAPI-based tool designed to distinguish between **AI-generated** and **human** speech with high accuracy.

##  Features

- **High Accuracy Detection**: Uses advanced audio analysis to classify voice samples.
- **Multi-Language Support**: Optimized for English, Hindi, Tamil, Telugu, and Malayalam.
- **Detailed Analysis**: Returns confidence scores and explanations for predictions.
- **RESTful API**: Easy-to-integrate endpoints for seamless application usage.

##  Prerequisites

- **Python 3.8+**
- **FFmpeg** (Required for audio processing)
  - *Mac*: `brew install ffmpeg`
  - *Linux*: `sudo apt install ffmpeg`
  - *Windows*: Download from [ffmpeg.org](https://ffmpeg.org/download.html)

## 📦 Installation

1.  **Clone the repository**
    ```bash
    git clone <repository-url>
    cd Audio Detection
    ```

2.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

## 🏃‍♂️ Usage

1.  **Start the API server**
    ```bash
    uvicorn main:app --reload
    ```

2.  **API Endpoint**
    - **URL**: `/api/voice-detection`
    - **Method**: `POST`
    - **Headers**: `x-api-key: <YOUR_API_KEY>`

3.  **Example Request**
    ```json
    {
      "language": "english",
      "audioFormat": "mp3",
      "audioBase64": "<BASE64_ENCODED_AUDIO_STRING>"
    }
    ```

## 🔒 Configuration

- Ensure `config.py` is set up with your `API_KEY`.
- The model loads automatically on startup.

## 📄 License

[MIT License](LICENSE)
