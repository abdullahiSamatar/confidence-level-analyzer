# Confidence Analyzer — Complete Project Documentation

> Last Updated: April 14, 2026  
> Project Location: `d:\Confidence-Analyzer`

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Project Architecture](#2-project-architecture)
3. [Folder Structure](#3-folder-structure)
4. [Layer 1 — AI / Machine Learning](#4-layer-1--ai--machine-learning)
5. [Layer 2 — Django Web Backend](#5-layer-2--django-web-backend)
6. [Layer 3 — Frontend UI](#6-layer-3--frontend-ui)
7. [How Confidence is Detected from 7 Emotions](#7-how-confidence-is-detected-from-7-emotions)
8. [The Confidence Formula (Exact Code Location)](#8-the-confidence-formula-exact-code-location)
9. [Live Video Feature — Complete Flow](#9-live-video-feature--complete-flow)
10. [API Endpoints Reference](#10-api-endpoints-reference)
11. [Training the Model](#11-training-the-model)
12. [Expected Model Accuracy](#12-expected-model-accuracy)
13. [How to Run the Project](#13-how-to-run-the-project)
14. [Database — Complete Tables & Columns Reference](#14-database--complete-tables--columns-reference)
15. [Complete Tech Stack](#15-complete-tech-stack--every-library-language--framework)
16. [Authentication System](#16-authentication-system)

---

## 1. Project Overview

**Confidence Analyzer** is a web-based AI application that analyzes a person's **confidence level** by reading their **facial expressions** in real time or from uploaded media.

> **Core Idea:** Look at someone's face → detect their emotion → determine how confident they appear.

### Use Case
- Analyze job interview candidates
- Measure confidence during presentations
- Real-time or recorded session analysis

### Supported Modes
| Mode | Description |
|------|-------------|
| 📷 Image Upload | Upload a photo, get instant confidence result |
| 🎬 Video Upload | Upload a video, analyzed frame by frame |
| 📹 Live Webcam | Real-time analysis via browser webcam |

---

## 2. Project Architecture

The project has **3 main layers**:

```
┌─────────────────────────────────────────────────────────┐
│                    FRONTEND (Browser)                   │
│         HTML + CSS + JavaScript (Vanilla)               │
│    app.html | live_feed.html | index.html               │
└────────────────────┬────────────────────────────────────┘
                     │  HTTP Requests (REST API)
┌────────────────────▼────────────────────────────────────┐
│                 BACKEND (Django)                        │
│         views.py | urls.py | models.py                  │
│         Handles requests, saves to DB                   │
└────────────────────┬────────────────────────────────────┘
                     │  Calls ML functions
┌────────────────────▼────────────────────────────────────┐
│              AI / ML LAYER (PyTorch)                    │
│   emotion_inference.py | confidence_analyzer.py         │
│   DeiT-Base Vision Transformer + MTCNN face detector    │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Folder Structure

```
Confidence-Analyzer/
│
├── manage.py                        # Django entry point
├── requirements.txt                 # Python dependencies
├── train_emotion_local.py           # Model training script
├── PROJECT_DOCUMENTATION.md         # This file
│
├── fer_app/                         # Main Django app
│   ├── views.py                     # API request handlers
│   ├── models.py                    # Database models (Analysis, OTPVerification)
│   ├── urls.py                      # URL routing
│   ├── api_urls.py                  # REST API URL routing
│   ├── auth_views.py                # Authentication views (register/OTP/login/logout)
│   ├── serializers.py               # API data formatting + password validation
│   ├── constants.py                 # Emotion weights & thresholds
│   ├── utils.py                     # File validation helpers
│   │
│   └── ml/                          # Machine Learning modules
│       ├── emotion_inference.py     # Loads model, runs predictions
│       ├── model_inference.py       # Face detection + prediction pipeline
│       └── confidence_analyzer.py  # Emotion → Confidence formula
│
├── fer_project/                     # Django project settings
│   ├── settings.py
│   └── urls.py
│
├── fer2013_data/                    # Dataset (FER2013)
│   ├── train/                       # Training images (7 emotion folders)
│   └── test/                        # Test images (7 emotion folders)
│
├── checkpoints/                     # Saved trained model files
│   ├── best_emotion_model.pth       # Best checkpoint during training
│   └── emotion_deit_inference.pth   # Final inference model
│
├── templates/                       # HTML pages
│   ├── index.html                   # Landing page
│   ├── app.html                     # Main app UI
│   └── live_feed.html               # Live webcam page
│
└── static/                          # CSS files
    └── css/
        ├── app.css
        ├── index.css
        └── live_feed.css
```

---

## 4. Layer 1 — AI / Machine Learning

### 4.1 Dataset — FER2013
- **FER2013** = Facial Expression Recognition 2013 dataset
- ~28,000 training images, ~7,000 test images
- 7 emotion classes: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`
- Images are 48×48 grayscale, upscaled to 224×224 for the model

### 4.2 Model — DeiT-Base Vision Transformer
- **DeiT** = Data-efficient Image Transformer (`deit_base_patch16_224`)
- Loaded from `timm` library with ImageNet pretrained weights
- The backbone outputs a **768-dimensional feature vector** per image
- A custom **classification head** is added on top:

```
Input Image (224×224)
      ↓
DeiT-Base Backbone (pretrained)
      ↓
Feature Vector (768-dim)
      ↓
Dropout(0.3) → Linear(768→512) → ReLU → Dropout(0.3) → Linear(512→7)
      ↓
7 Emotion Probabilities (softmax)
```

### 4.3 Face Detection — MTCNN
- **MTCNN** = Multi-task Cascaded Convolutional Networks
- Detects faces in an image and crops/aligns them
- Ensures the model only sees the face region, not background
- Falls back to simple resize if no face is detected

### 4.4 Training Configuration (`train_emotion_local.py`)

| Setting | Value |
|---------|-------|
| Batch Size | 128 |
| Epochs | 25 (max) |
| Learning Rate | 3e-5 |
| Optimizer | AdamW (betas: 0.9, 0.999) |
| Weight Decay | 0.05 |
| Label Smoothing | 0.1 |
| Scheduler | CosineAnnealingWarmRestarts (T0=10, Tmult=2) |
| Early Stopping | Patience = 20 epochs |
| Gradient Clipping | max_norm = 1.0 |
| GPU Target | NVIDIA RTX A4000 (16GB VRAM) |

### 4.5 Data Augmentation (Training)
- Random Horizontal Flip (50%)
- Random Rotation (±15°)
- Color Jitter (brightness, contrast, saturation, hue)
- Random Resized Crop (scale 0.8–1.0)
- Random Grayscale (10%)
- Gaussian Blur (30%)
- Random Erasing (20%)
- Normalize (ImageNet mean/std)

### 4.6 Class Imbalance Handling
FER2013 has unequal samples per emotion. The script computes **inverse-frequency class weights**:
```python
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(class_weights)
```
These weights are passed to `CrossEntropyLoss` so rare emotions (e.g. disgust) get more training attention.

---

## 5. Layer 2 — Django Web Backend

### 5.1 Database Model (`models.py`)
The `Analysis` model stores every analysis result:

| Field | Type | Description |
|-------|------|-------------|
| `user` | ForeignKey | Linked user account |
| `candidate_name` | CharField | Name of person analyzed |
| `analysis_type` | CharField | `image`, `video`, or `live` |
| `emotion` | CharField | Detected dominant emotion |
| `emotion_probability` | FloatField | How certain the model was |
| `confidence_score` | FloatField | Final calculated score (0–1) |
| `confidence_level` | CharField | High / Moderate / Low / Very Low |
| `description` | TextField | Human-readable description |
| `emotion_distribution` | TextField | JSON of all 7 emotion probabilities |
| `face_count` | IntegerField | Number of faces detected |
| `timestamp` | DateTimeField | When it was analyzed |

### 5.2 Request Flow (Image Example)
```
POST /api/analyze/image
      ↓
Validate file (size, extension)
      ↓
Save file to MEDIA_ROOT
      ↓
fer_model.predict(image)  ← calls emotion_inference.py
      ↓
analyzer.get_confidence_level(emotion_index, probability)
      ↓
Analysis.objects.create(...)  ← save to DB
      ↓
Return JSON response
```

---

## 6. Layer 3 — Frontend UI

### Pages
| URL | Template | Description |
|-----|----------|-------------|
| `/` | `index.html` | Landing page |
| `/app/` | `app.html` | Main app (upload image/video) |
| `/live/` | `live_feed.html` | Live webcam analysis |

### Live Feed UI Elements
- 🟢/🔴 Status indicator dot
- Mirrored webcam video feed
- Green bounding box drawn on canvas overlay over detected face
- Emotion badge (e.g. "Happy")
- Animated confidence progress bar (color changes by level)
- All 7 emotion probability bars (live updating)
- Detection history (last 10 results with timestamps)
- FPS counter
- "Save Snapshot" button

---

## 7. How Confidence is Detected from 7 Emotions

This is the **core logic** of the whole project. It works in 2 steps:

### Step 1 — Each emotion has a fixed "confidence weight"

Defined in `fer_app/constants.py` based on psychology:

| Emotion | Weight | Reasoning |
|---------|--------|-----------|
| 😄 Happy | **0.85** | Confident people smile |
| 😲 Surprise | **0.70** | Engaged and alert |
| 😐 Neutral | **0.50** | Calm baseline |
| 😠 Angry | **0.40** | Defensive, low confidence |
| 🤢 Disgust | **0.35** | Negative reaction |
| 😨 Fear | **0.25** | Nervous, anxious |
| 😢 Sad | **0.20** | Withdrawn, low confidence |

### Step 2 — Multiply weight by prediction probability

The AI model returns a probability (how sure it is), and the formula is:

```
Confidence Score = Emotion Weight × Prediction Probability
```

**Example 1 — High Confidence:**
```
Model predicts: happy at 92%
Score = 0.85 × 0.92 = 0.782 → "High Confidence ✅"
```

**Example 2 — Very Low Confidence:**
```
Model predicts: fear at 80%
Score = 0.25 × 0.80 = 0.200 → "Very Low Confidence ❌"
```

### Step 3 — Compare score to thresholds

| Score Range | Level |
|-------------|-------|
| ≥ 0.70 | **High** — "The candidate appears very confident and composed." |
| ≥ 0.50 | **Moderate** — "The candidate shows moderate confidence levels." |
| ≥ 0.30 | **Low** — "The candidate appears somewhat anxious or uncertain." |
| < 0.30 | **Very Low** — "The candidate shows signs of nervousness or lack of confidence." |

### For Videos — Weighted Average Across All Frames
```
avg_probabilities = mean of all frame probabilities
Overall Score = Σ (emotion_weight[i] × avg_probability[i])  for i in 0..6
```

---

## 8. The Confidence Formula (Exact Code Location)

### Single Image Formula
**File:** `fer_app/ml/confidence_analyzer.py` — Line 32–33

```python
base_confidence = EMOTION_TO_CONFIDENCE[emotion]   # fixed weight (e.g. 0.85)
adjusted_confidence = base_confidence * probability  # weight × AI certainty
```

### Video Weighted Sum Formula
**File:** `fer_app/ml/confidence_analyzer.py` — Line 67–70

```python
for idx, prob in enumerate(predictions):       # loop all 7 emotions
    emotion = EMOTION_LABELS[idx]
    base_conf = EMOTION_TO_CONFIDENCE[emotion]
    weighted_confidence += base_conf * prob    # accumulate weighted sum
```

### Threshold Decision Logic
**File:** `fer_app/ml/confidence_analyzer.py` — Line 35–43

```python
if adjusted_confidence >= 0.70:    → "High"
elif adjusted_confidence >= 0.50:  → "Moderate"
elif adjusted_confidence >= 0.30:  → "Low"
else:                              → "Very Low"
```

### Where Each Piece Lives

| What | File | Line(s) |
|------|------|---------|
| Emotion weights (0.85, 0.20...) | `constants.py` | 11–18 |
| Thresholds (0.70, 0.50, 0.30) | `constants.py` | 21–25 |
| Single image formula | `confidence_analyzer.py` | 32–33 |
| Video weighted sum | `confidence_analyzer.py` | 67–70 |
| Level decision | `confidence_analyzer.py` | 35–43 |
| Descriptions | `constants.py` | 65–70 |

---

## 9. Live Video Feature — Complete Flow

### How It Works (Step by Step)

**Step 1 — Start Camera**
```javascript
navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
```
- Browser requests webcam permission
- Video is displayed **mirrored** for natural appearance

**Step 2 — Continuous Loop**
- `requestAnimationFrame(continuousAnalysis)` runs as fast as possible
- **Performance optimizations:**
  - Skips every 2 frames (processes every 3rd)
  - Minimum 300ms gap between server calls

**Step 3 — Capture & Send Frame**
```
Webcam frame
    ↓ drawn to hidden <canvas>
    ↓ un-mirrored (flipped back for correct AI input)
    ↓ converted to Base64 JPEG (60% quality)
    ↓ POST /api/analyze/frame
```

**Step 4 — Server Analysis**
```
Base64 received
    ↓ decoded → NumPy array → OpenCV image
    ↓ MTCNN detects & crops face
    ↓ DeiT-Base model → 7 emotion probabilities
    ↓ confidence_weight × probability = score
    ↓ returns { emotion, confidence_score, confidence_level, face_location }
```

**Step 5 — UI Updates in Real Time**
```
Response received
    ↓ Green bounding box drawn on canvas at face_location (mirrored coords)
    ↓ Emotion badge updated
    ↓ Confidence bar fills + color changes
    ↓ All 7 emotion bars updated
    ↓ Detection history log updated
    ↓ Loop continues...
```

**Step 6 — Save Snapshot (Optional)**
- Click "Save Snapshot"
- Current frame + emotion data → `POST /api/live/save`
- Saved to database as `analysis_type='live'`

### Live Feed Performance Settings

| Setting | Value |
|---------|-------|
| Video resolution | 640×480 |
| Frame skip | Every 3rd frame |
| Min analysis interval | 300ms |
| JPEG quality | 60% |
| History kept | Last 10 detections |

---

## 10. API Endpoints Reference

### Authentication Endpoints

| Method | URL | Auth Required | Description |
|--------|-----|--------------|-------------|
| POST | `/api/v1/auth/register/` | ❌ No | Step 1 — submit details, sends OTP to email |
| POST | `/api/v1/auth/verify-otp/` | ❌ No | Step 2 — verify OTP, creates account |
| POST | `/api/v1/auth/resend-otp/` | ❌ No | Resend a fresh OTP to same identifier |
| POST | `/api/v1/auth/login/` | ❌ No | Login with username or email + password |
| POST | `/api/v1/auth/logout/` | ✅ Yes | Blacklist refresh token, log out |
| GET  | `/api/v1/auth/me/` | ✅ Yes | Get current logged-in user info |
| POST | `/api/v1/auth/token/refresh/` | ❌ No | Get new access token from refresh token |
| POST | `/api/v1/auth/token/verify/` | ❌ No | Verify if a token is still valid |

### Analysis Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/` | Redirect to app |
| GET | `/app/` | Main application UI |
| GET | `/live/` | Live webcam analysis page |
| GET | `/health` | Server health check |
| POST | `/api/analyze/image` | Analyze uploaded image |
| POST | `/api/analyze/video` | Analyze uploaded video |
| POST | `/api/analyze/frame` | Analyze single webcam frame |
| POST | `/api/live/save` | Save live session snapshot |
| GET | `/api/analysis/<id>` | Get analysis by ID |
| GET | `/api/analyses` | List recent analyses |
| GET | `/api/candidate/<name>` | Get all analyses for a candidate |

### Example Response (`/api/analyze/frame`)
```json
{
  "success": true,
  "result": {
    "emotion": "happy",
    "emotion_probability": 0.92,
    "confidence_score": 0.782,
    "confidence_level": "High",
    "description": "The candidate appears very confident and composed.",
    "face_location": { "x": 120, "y": 80, "w": 160, "h": 160 },
    "face_count": 1,
    "emotion_probabilities": [0.02, 0.01, 0.01, 0.92, 0.01, 0.02, 0.01]
  },
  "timestamp": "2026-04-13T10:30:00.000Z"
}
```

---

## 11. Training the Model

### Requirements
- NVIDIA GPU (RTX A4000 recommended, 16GB VRAM)
- FER2013 dataset downloaded to `fer2013_data/`
- Python environment with all packages from `requirements.txt`

### Folder structure needed
```
fer2013_data/
├── train/
│   ├── angry/    ← .jpg images
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
└── test/
    └── (same structure)
```

### Run Training
```cmd
python train_emotion_local.py
```

### Training Output
- `checkpoints/best_emotion_model.pth` — saved whenever validation accuracy improves
- `checkpoints/emotion_deit_inference.pth` — final inference-ready model
- `checkpoints/training_history.png` — loss/accuracy/LR plots
- `checkpoints/confusion_matrix.png` — per-emotion confusion matrix

### Training Pipeline Summary
```
[1/6] Initialize MTCNN face detector
[2/6] Setup data augmentation (train: strong | val: minimal)
[3/6] Load FER2013 dataset + compute class weights
[4/6] Build DeiT-Base model
[5/6] Setup AdamW optimizer + CosineAnnealing scheduler
[6/6] Train loop → validate → save best → early stop
      ↓
Evaluate best model → classification report
      ↓
Save plots + export inference model
```

---

## 12. Expected Model Accuracy

For FER2013 with this architecture:

| Approach | Expected Accuracy |
|----------|------------------|
| Basic CNN | ~65–68% |
| VGG / ResNet | ~70–73% |
| **DeiT-Base + MTCNN + Augmentation (this project)** | **~73–76%** |
| State-of-the-art (ensembles) | ~76–78% |

> Note: FER2013 is a hard dataset — even humans agree only ~65% of the time on some expressions.

---

## 13. How to Run the Project

### 1. Install Dependencies
```cmd
pip install -r requirements.txt
```

### 2. Run Database Migrations
```cmd
python manage.py migrate
```

### 3. Train the Model (if not already trained)
```cmd
python train_emotion_local.py
```

### 4. Start the Django Server
```cmd
python manage.py runserver
```

### 5. Open in Browser
| Page | URL |
|------|-----|
| Landing page | http://localhost:8000/ |
| Main app | http://localhost:8000/app/ |
| Live webcam | http://localhost:8000/live/ |
| Health check | http://localhost:8000/health |

---

## 15. Complete Tech Stack — Every Library, Language & Framework

### 🐍 Programming Language

| Language | Version | Where Used |
|----------|---------|------------|
| **Python** | 3.10 | Entire backend — Django server, ML training, inference, API |
| **JavaScript** | ES6+ (Vanilla) | Frontend — webcam capture, API calls, canvas drawing |
| **HTML5** | — | Page structure for all 3 pages |
| **CSS3** | — | Styling — animations, gradient bars, layout |
| **SQL** | SQLite dialect | Database queries (Django ORM generates these automatically) |

---

### 🌐 Web Framework & Backend

| Library | Version | Why It's Used |
|---------|---------|---------------|
| **Django** | ≥ 4.2.0 | Main web framework — URL routing, views, ORM (database), user authentication, admin panel, session management |
| **djangorestframework** | ≥ 3.14.0 | Adds REST API capabilities — serializers to convert DB objects to JSON, API views, pagination (50 items per page) |
| **djangorestframework-simplejwt** | ≥ 5.3.0 | JWT authentication — when user logs in they get an access token (1 hour) + refresh token (7 days). Every API request sends `Bearer <token>` in the header |
| **django-cors-headers** | ≥ 4.3.0 | Allows cross-origin requests — so a frontend on port 3000 can call the Django API on port 8000 without browser blocking it |
| **SQLite** | Built-in | The database — stored as a single file `db.sqlite3`. No installation required, Django handles everything |

---

### 🤖 AI & Machine Learning

| Library | Version | Why It's Used |
|---------|---------|---------------|
| **PyTorch (torch)** | ≥ 2.0.0 | Core deep learning engine — builds the neural network, runs forward pass, backpropagation, gradient descent during training |
| **torchvision** | ≥ 0.15.0 | Image preprocessing transforms — resize, normalize (ImageNet mean/std), random augmentations like flip, rotation, color jitter, random erasing |
| **torchaudio** | ≥ 2.0.0 | Installed as part of the PyTorch ecosystem (not directly used in this project) |
| **timm** | ≥ 0.9.0 | PyTorch Image Models library — provides the pretrained **DeiT-Base Vision Transformer** (`deit_base_patch16_224`) with ImageNet weights |
| **facenet-pytorch** | ≥ 2.5.0 | Provides the **MTCNN** face detector — detects faces, crops them, and aligns them to 224×224 pixels before passing to DeiT |

---

### 🖼️ Computer Vision & Data Processing

| Library | Version | Why It's Used |
|---------|---------|---------------|
| **OpenCV (opencv-python)** | Latest | Reads images (`cv2.imread`), reads video frames (`VideoCapture`), converts color formats BGR→RGB, resizes images, decodes webcam Base64 frames |
| **Pillow (PIL)** | Latest | Opens and processes images in Python — MTCNN requires PIL Image format as input, used to convert NumPy arrays to PIL and back |
| **NumPy** | Latest | Array math — decoding base64 frames to arrays, averaging emotion probabilities across video frames, computing class weights |
| **Pandas** | Latest | Data handling and analysis (used during training for dataset statistics) |
| **scikit-learn** | Latest | Post-training evaluation — `accuracy_score`, `classification_report` (precision/recall/F1 per emotion), `confusion_matrix` |

---

### 📊 Visualization (Training Only)

| Library | Version | Why It's Used |
|---------|---------|---------------|
| **Matplotlib** | Latest | Saves training plots as PNG — loss curve, accuracy curve, learning rate schedule graph |
| **Seaborn** | Latest | Draws the confusion matrix as a colour heatmap (which emotions get confused with which) |
| **tqdm** | Latest | Shows live progress bars in terminal during training — shows loss and accuracy per batch |

---

### 🖥️ Frontend (Browser Side)

| Technology | Why It's Used |
|-----------|---------------|
| **HTML5** | Structure of all 3 pages — `app.html`, `live_feed.html`, `index.html` |
| **CSS3** | Styling — gradient confidence bars, animations, responsive grid layout, color-coded confidence levels |
| **Vanilla JavaScript (ES6+)** | No framework used — handles webcam access (`getUserMedia`), captures frames to canvas, converts to Base64, sends `fetch()` POST requests to Django API, updates UI in real time |
| **Django Template Engine** | Server-side rendering — `{% load static %}`, `{% url %}` tags to inject dynamic values into HTML |
| **Google Fonts — Inter** | Clean modern sans-serif font used across all pages |
| **HTML5 Canvas API** | Draws the green bounding box and emotion label overlay on top of the live webcam feed |
| **Web MediaDevices API** | `navigator.mediaDevices.getUserMedia()` — requests webcam access from the browser |
| **requestAnimationFrame** | Runs the continuous frame capture loop as efficiently as possible (synced to screen refresh rate) |

---

### 🔐 Security & Auth

| Feature | How It Works |
|---------|-------------|
| **OTP Email Verification** | Before an account is created, a 6-digit OTP is emailed via Gmail SMTP (port 465 SSL). The account only exists after the correct OTP is entered. |
| **JWT Authentication** | Login returns an access token (1hr) + refresh token (7 days). Sent as `Authorization: Bearer <token>` header. |
| **Token Blacklisting** | On logout the refresh token is blacklisted using `djangorestframework-simplejwt`'s `token_blacklist` app — prevents reuse after logout. |
| **Strong Password Validation** | Passwords must be ≥ 8 chars, contain uppercase, lowercase, digit, and special character. Validated on both backend (serializer) and frontend (real-time checklist UI). |
| **CSRF Protection** | Django's built-in CSRF middleware protects form submissions. |
| **Password Hashing** | Django hashes all passwords using PBKDF2 — never stored as plain text. |
| **CORS** | Only `localhost:8000`, `localhost:3000`, and `127.0.0.1:8000` are whitelisted. |
| **File Validation** | Images max 10MB, Videos max 100MB, only specific extensions allowed. |
| **OTP Expiry & Rate Limiting** | OTPs expire in 10 minutes. After 5 wrong attempts the OTP record is deleted and the user must register again. |

---

### 🗂️ Summary Table

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10, JavaScript (ES6+), HTML5, CSS3 |
| **Web Framework** | Django 4.2 |
| **REST API** | Django REST Framework + SimpleJWT |
| **Database** | SQLite (via Django ORM) |
| **Deep Learning** | PyTorch, timm (DeiT-Base Transformer) |
| **Face Detection** | facenet-pytorch (MTCNN) |
| **Computer Vision** | OpenCV, Pillow |
| **Data & Math** | NumPy, Pandas, scikit-learn |
| **Visualization** | Matplotlib, Seaborn, tqdm |
| **Frontend** | Vanilla JS, HTML5 Canvas, MediaDevices API |
| **Auth** | JWT (SimpleJWT), Django sessions |
| **GPU Support** | CUDA (NVIDIA RTX A4000 target) |

---

## 14. Database — Complete Tables & Columns Reference

### Which Database?
**SQLite** — a single file stored at `d:\Confidence-Analyzer\db.sqlite3`
- No server needed, Django manages it automatically
- Defined in `fer_project/settings.py`:
```python
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}
```

### How to View It
- **VS Code**: Install "SQLite Viewer" extension → click `db.sqlite3` in file explorer
- **DB Browser for SQLite**: Free desktop app — https://sqlitebrowser.org
- **Django Shell**: `python manage.py shell` then query with Python ORM

---

### All Tables in the Database

The database has **2 categories** of tables:
1. **Your app tables** — created by `fer_app` migrations
2. **Django built-in tables** — created automatically by Django

---

### 📊 Table 1: `analyses` (Main App Table)

Defined in: `fer_app/models.py` | Created in: `migrations/0001_initial.py`

Every time an image, video, or live snapshot is analyzed and saved → **1 row is inserted here**.

| Column | Data Type | Can be Empty | Example Value | Description |
|--------|-----------|-------------|---------------|-------------|
| `id` | Integer (PK) | ❌ No | `1, 2, 3...` | Auto-generated unique ID for each analysis |
| `user_id` | Integer (FK) | ✅ Yes | `5` | Links to `auth_user.id` — which user ran it |
| `candidate_name` | Text (100) | ❌ No | `"John Doe"` | Name typed before analysis |
| `analysis_type` | Text (20) | ❌ No | `"image"` / `"video"` / `"live"` | How it was analyzed |
| `file_path` | Text (255) | ✅ Yes | `"uploads/123_photo.jpg"` | Path to uploaded file on disk |
| `timestamp` | DateTime | ❌ No | `2026-04-13 10:30:00` | When the analysis was done |
| `emotion` | Text (20) | ❌ No | `"happy"` | Dominant emotion detected by AI |
| `emotion_probability` | Float | ❌ No | `0.92` | AI model certainty (0.0 to 1.0) |
| `confidence_score` | Float | ❌ No | `0.782` | Final score = emotion_weight × probability |
| `confidence_level` | Text (20) | ❌ No | `"High"` | High / Moderate / Low / Very Low |
| `description` | Text | ❌ No | `"The candidate appears very confident..."` | Human-readable result sentence |
| `emotion_distribution` | Text (JSON) | ✅ Yes | `{"happy":0.92,"sad":0.01,...}` | All 7 emotion probabilities as JSON string |
| `face_count` | Integer | ❌ No | `1` | Number of faces detected in the image/frame |

**Allowed values for `emotion`:**
`angry` | `disgust` | `fear` | `happy` | `neutral` | `sad` | `surprise`

**Allowed values for `analysis_type`:**
`image` | `video` | `live`

**Allowed values for `confidence_level`:**
`Very Low` | `Low` | `Moderate` | `High`

**Example Row:**
```
id=1 | user_id=1 | candidate_name="Ali" | analysis_type="image"
emotion="happy" | emotion_probability=0.92 | confidence_score=0.782
confidence_level="High" | face_count=1
emotion_distribution={"happy":0.92,"sad":0.01,"angry":0.02,...}
timestamp=2026-04-13 10:30:00
```

---

### 📊 Django Built-in Tables (Auto-created)

#### `auth_user` — User Accounts
| Column | Type | Description |
|--------|------|-------------|
| `id` | Integer (PK) | Unique user ID |
| `username` | Text | Login username |
| `password` | Text | Hashed password (never plain text) |
| `email` | Text | User email address |
| `first_name` | Text | First name |
| `last_name` | Text | Last name |
| `is_staff` | Boolean | Can access Django admin panel |
| `is_superuser` | Boolean | Has all permissions |
| `is_active` | Boolean | Account enabled/disabled |
| `date_joined` | DateTime | When account was created |
| `last_login` | DateTime | Last login time |

#### `django_session` — Login Sessions
| Column | Type | Description |
|--------|------|-------------|
| `session_key` | Text (PK) | Unique session token |
| `session_data` | Text | Encoded session data |
| `expire_date` | DateTime | When session expires |

#### `django_admin_log` — Admin Panel Activity
| Column | Type | Description |
|--------|------|-------------|
| `id` | Integer (PK) | Log entry ID |
| `user_id` | FK → auth_user | Who performed the action |
| `content_type_id` | FK | Which model was affected |
| `object_repr` | Text | String of the affected object |
| `action_flag` | Integer | 1=Add, 2=Change, 3=Delete |
| `change_message` | Text | What was changed |
| `action_time` | DateTime | When it happened |

#### `auth_permission` & `auth_group` — Permissions System
Stores user roles and permissions (not heavily used in this project).

---

### 🔗 Entity Relationship Diagram

```
auth_user
    │
    │ (user_id FK — who ran the analysis)
    │
    ▼
analyses ◄──── Every image/video/live result stored here
    │
    Fields:
    ├── id (PK)
    ├── user_id (FK → auth_user)
    ├── candidate_name
    ├── analysis_type (image/video/live)
    ├── file_path
    ├── timestamp
    ├── emotion
    ├── emotion_probability
    ├── confidence_score
    ├── confidence_level
    ├── description
    ├── emotion_distribution (JSON)
    └── face_count
```

---

### 📌 Migration History (How Tables Were Built Over Time)

| Migration File | What It Did |
|---------------|-------------|
| `0001_initial.py` | Created the `analyses` table with all basic columns |
| `0002_candidate_interview_...py` | Added `Candidate` and `Interview` tables + linked them to analyses (later removed) |
| `0003_remove_interview_...py` | Removed `Candidate` and `Interview` tables, removed those FK links from analyses, added `user` FK to analyses instead |
| `0004_otp_verification.py` | Added `OTPVerification` table for the email-OTP registration system |

> **Why were Candidate and Interview tables removed?**
> The project was simplified — instead of tracking candidates and interviews as separate entities, it just uses `candidate_name` as a plain text field and links analyses directly to the logged-in `User`.

---

### 📊 Table 2: `fer_app_otpverification` (Auth Table)

Defined in: `fer_app/models.py` | Created in: `migrations/0004_otp_verification.py`

Stores a temporary OTP record per registration attempt. Deleted/marked verified once the user completes OTP verification.

| Column | Type | Description |
|--------|------|-------------|
| `id` | Integer (PK) | Auto ID |
| `identifier` | Text (255) | Email or phone number being verified |
| `otp_type` | Text (10) | `'email'` or `'phone'` |
| `otp_code` | Text (6) | 6-digit random code |
| `username` | Text (150) | Desired username (saved until verified) |
| `password_hash` | Text | Hashed password (saved until verified) |
| `first_name` | Text (150) | First name |
| `last_name` | Text (150) | Last name |
| `created_at` | DateTime | When the OTP was first generated |
| `expires_at` | DateTime | `created_at + 10 minutes` |
| `attempts` | Integer | Wrong OTP attempts (max 5, then record deleted) |
| `is_verified` | Boolean | `True` once correct OTP entered and user created |

---

### 📍 Where in Code Data is Saved

| When | File | Line | What gets saved |
|------|------|------|-----------------|
| Image uploaded | `fer_app/views.py` | Line 130 | `analysis_type='image'`, emotion, score, file_path |
| Video uploaded | `fer_app/views.py` | Line 247 | `analysis_type='video'`, averaged emotion across frames |
| Live snapshot saved | `fer_app/views.py` | Line 449 | `analysis_type='live'`, current frame emotion data |

---

### How to Query Data (Django Shell)

Run `python manage.py shell` then:

```python
from fer_app.models import Analysis

# Count all rows
Analysis.objects.count()

# Get all analyses
Analysis.objects.all()

# Filter by confidence level
Analysis.objects.filter(confidence_level='High')

# Filter by emotion
Analysis.objects.filter(emotion='happy')

# Filter by candidate name
Analysis.objects.filter(candidate_name='John Doe')

# Get latest 10
Analysis.objects.order_by('-timestamp')[:10]

# Get a specific one
Analysis.objects.get(id=1)
```

---

## 16. Authentication System

> **Added:** April 14, 2026

### What Was Built

A complete secure user authentication system built from scratch with:

| Feature | Status |
|---------|--------|
| Registration with email or phone number | ✅ Done |
| OTP verification sent via Gmail before account is created | ✅ Done |
| Strong password rules with real-time frontend feedback | ✅ Done |
| Login with username **or** email — validated against database only | ✅ Done |
| JWT tokens issued on login (access 1hr + refresh 7 days) | ✅ Done |
| Logout with refresh token blacklisting | ✅ Done |
| No auto-login after registration — must log in manually | ✅ Done |

---

### Files Changed

| File | What Was Added / Changed |
|------|--------------------------|
| `fer_app/models.py` | Added `OTPVerification` model |
| `fer_app/serializers.py` | Added `RegisterInitSerializer`, `OTPVerifySerializer`, `LoginSerializer`, `validate_strong_password()` |
| `fer_app/auth_views.py` | New file — all 6 auth view functions |
| `fer_app/api_urls.py` | Added 6 new auth endpoints, removed old `TokenObtainPairView` |
| `fer_project/settings.py` | Added `token_blacklist` to `INSTALLED_APPS`, Gmail SMTP config |
| `templates/app.html` | Rewrote auth UI: login/register/OTP forms, password strength checklist, show/hide toggle |
| `static/css/app.css` | Added CSS for auth forms, password rules, OTP input |
| `fer_app/migrations/0004_otp_verification.py` | Migration for `OTPVerification` table |

---

### Registration Flow (Step by Step)

```
User fills in: username, email, password, confirm_password, first_name, last_name
      ↓
POST /api/v1/auth/register/
      ↓
Backend validates:
  - Username not already taken
  - Email not already registered
  - Password strong enough (≥8 chars, upper, lower, digit, special char)
  - Passwords match
      ↓
OTPVerification record created in DB (stores hashed password + user details)
      ↓
6-digit OTP generated, emailed via Gmail SMTP (port 465 SSL)
      ↓
Frontend shows OTP input form
      ↓
User enters OTP → POST /api/v1/auth/verify-otp/
      ↓
Backend checks: not expired (10 min), not too many attempts (max 5)
      ↓
If correct: User account created in auth_user table
      ↓
Frontend shows success message → redirects to LOGIN form
      ↓
User must now log in manually with their credentials
```

---

### Login Flow

```
User enters: username (or email) + password
      ↓
POST /api/v1/auth/login/
      ↓
If email: looks up username from auth_user by email
      ↓
Django authenticate() — checks password against DB hash
      ↓
If wrong: 401 Unauthorized — "Invalid username/email or password."
If correct: JWT issued
      ↓
Frontend stores access_token + refresh_token in localStorage
      ↓
User enters the dashboard
```

---

### Password Strength Rules

Enforced on **both** backend (serializer) and **frontend** (live checklist):

| Rule | Requirement |
|------|-------------|
| Length | Minimum 8 characters |
| Uppercase | At least one A–Z |
| Lowercase | At least one a–z |
| Digit | At least one 0–9 |
| Special character | At least one of `!@#$%^&*()_+-=[]{}` etc. |

The frontend shows a live checklist that turns green as each rule is satisfied while the user types.

---

### OTP Security Details

| Setting | Value |
|---------|-------|
| OTP length | 6 digits |
| Expiry | 10 minutes |
| Max wrong attempts | 5 (then record deleted, must register again) |
| Resend | Available — generates a fresh code, resets attempt counter |
| Email delivery | Gmail SMTP, port 465, SSL, `ahsanaliasghar2004@gmail.com` |
| Fallback | If SMTP not configured, OTP is printed in server terminal |

---

### Email Configuration (`settings.py`)

```python
EMAIL_BACKEND     = 'django.core.mail.backends.smtp.EmailBackend'
EMAIL_HOST        = 'smtp.gmail.com'
EMAIL_PORT        = 465
EMAIL_USE_SSL     = True
EMAIL_USE_TLS     = False
EMAIL_HOST_USER   = 'ahsanaliasghar2004@gmail.com'
EMAIL_HOST_PASSWORD = '<app_password>'   # Gmail App Password (not account password)
DEFAULT_FROM_EMAIL = 'ahsanaliasghar2004@gmail.com'
```

> **Note:** Gmail requires a 16-character **App Password** (not your account password).
> Generate one at: Google Account → Security → 2-Step Verification → App Passwords

---

### `OTPVerification` Model

```python
class OTPVerification(models.Model):
    identifier    = models.CharField(max_length=255)   # email or phone
    otp_type      = models.CharField(max_length=10)    # 'email' or 'phone'
    otp_code      = models.CharField(max_length=6)
    username      = models.CharField(max_length=150)
    password_hash = models.TextField()
    first_name    = models.CharField(max_length=150, blank=True)
    last_name     = models.CharField(max_length=150, blank=True)
    created_at    = models.DateTimeField(auto_now_add=True)
    expires_at    = models.DateTimeField()
    attempts      = models.IntegerField(default=0)
    is_verified   = models.BooleanField(default=False)

    def generate_otp(self):
        self.otp_code = f"{random.randint(0, 999999):06d}"

    def is_expired(self):
        return timezone.now() > self.expires_at
```

---

### Auth Views Summary (`fer_app/auth_views.py`)

| Function | Route | Description |
|----------|-------|-------------|
| `register_init` | `POST /api/v1/auth/register/` | Validates form, creates OTP record, sends email |
| `register_verify` | `POST /api/v1/auth/verify-otp/` | Checks OTP, creates user — **no auto-login** |
| `resend_otp` | `POST /api/v1/auth/resend-otp/` | Regenerates + resends OTP |
| `login_view` | `POST /api/v1/auth/login/` | Authenticates against DB, issues JWT |
| `logout_view` | `POST /api/v1/auth/logout/` | Blacklists refresh token |
| `current_user` | `GET /api/v1/auth/me/` | Returns current user's profile |

---

### Tests Written (All Passed ✅)

9 automated tests in `fer_app/tests.py`:

| # | Test | Expected Result |
|---|------|-----------------|
| 1 | Register with weak password | 400 — rejected |
| 2 | Register valid details | 200 — OTP sent |
| 3 | Verify with wrong OTP | 400 — error message + attempts counter |
| 4 | Verify with correct OTP | 201 — user created, no JWT issued |
| 5 | Login with username | 200 — JWT tokens returned |
| 6 | Login with email | 200 — JWT tokens returned |
| 7 | Login with wrong password | 401 — rejected |
| 8 | Login with unknown username | 401 — rejected |
| 9 | Register duplicate username | 400 — rejected |

