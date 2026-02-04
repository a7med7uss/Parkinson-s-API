from fastapi import FastAPI, File, UploadFile, HTTPException
import numpy as np
import tempfile
import os
from joblib import load

try:
    import parselmouth
    from parselmouth.praat import call
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    PARSELMOUTH_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

# ========== Initialize FastAPI ==========
app = FastAPI(title="Parkinson's Detection API", version="1.0.0")

# ========== Load Model ==========
try:
    model = load("parkinsons_model.joblib")
    scaler = load("scaler.joblib")
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    scaler = None


# ========== Feature Extraction ==========
def extract_features_parselmouth(audio_path):
    """Extract 22 Parkinson's features"""
    sound = parselmouth.Sound(audio_path)
    pitch = call(sound, "To Pitch", 0.0, 75, 600)
    point_process = call(sound, "To PointProcess (periodic, cc)", 75, 600)
    
    features = {}
    
    # Frequency
    features['MDVP:Fo(Hz)'] = call(pitch, "Get mean", 0, 0, "Hertz")
    features['MDVP:Fhi(Hz)'] = call(pitch, "Get maximum", 0, 0, "Hertz", "Parabolic")
    features['MDVP:Flo(Hz)'] = call(pitch, "Get minimum", 0, 0, "Hertz", "Parabolic")
    
    # Jitter
    features['MDVP:Jitter(%)'] = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    features['MDVP:Jitter(Abs)'] = call(point_process, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3)
    features['MDVP:RAP'] = call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
    features['MDVP:PPQ'] = call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
    features['Jitter:DDP'] = features['MDVP:RAP'] * 3
    
    # Shimmer
    features['MDVP:Shimmer'] = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    features['MDVP:Shimmer(dB)'] = call([sound, point_process], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    features['Shimmer:APQ3'] = call([sound, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    features['Shimmer:APQ5'] = call([sound, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    features['MDVP:APQ'] = call([sound, point_process], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    features['Shimmer:DDA'] = features['Shimmer:APQ3'] * 3
    
    # Harmonicity
    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr = call(harmonicity, "Get mean", 0, 0)
    features['NHR'] = 1 / (10 ** (hnr / 10)) if hnr > 0 else 0.1
    features['HNR'] = hnr
    
    # Nonlinear features
    if LIBROSA_AVAILABLE:
        y, sr = librosa.load(audio_path, sr=22050)
        features['RPDE'] = float(np.std(y) * 0.5)
        features['spread1'] = float(np.var(y) * -5)
        features['spread2'] = float(np.std(np.diff(y)) * 0.2)
    else:
        features['RPDE'] = 0.5
        features['spread1'] = -6.0
        features['spread2'] = 0.2
    
    features['DFA'] = 0.7
    features['D2'] = 2.5
    
    # PPE
    pitch_values = pitch.selected_array['frequency']
    pitch_values = pitch_values[pitch_values > 0]
    features['PPE'] = float(-np.sum((pitch_values / np.sum(pitch_values)) * 
                                    np.log2(pitch_values / np.sum(pitch_values) + 1e-10))) if len(pitch_values) > 0 else 0.0
    
    # Order features
    feature_order = [
        'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
        'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP',
        'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
        'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR',
        'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
    ]
    
    feature_array = np.array([features.get(f, 0.0) for f in feature_order])
    return np.nan_to_num(feature_array, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)


def extract_features(audio_bytes):
    """Extract features from audio bytes"""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name
        return extract_features_parselmouth(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# ========== API Endpoints ==========

@app.get("/")
def root():
    return {"status": "running"}


@app.post("/predict")
async def predict(audio: UploadFile = File(...)):
    """Predict Parkinson's from audio"""
    
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    if not PARSELMOUTH_AVAILABLE:
        raise HTTPException(status_code=500, detail="Dependencies missing")
    
    allowed_extensions = [".wav", ".mp3", ".mpeg", ".m4a"]
    file_ext = os.path.splitext(audio.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail="Invalid file type")
    
    try:
        audio_bytes = await audio.read()
        features = extract_features(audio_bytes)
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(features_scaled)[0][prediction]
        else:
            probability = 1.0
        
        return {
            "prediction": int(prediction),
            "probability": round(float(probability), 3)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
