# Confidence Analyzer - Complete Code Flow Guide for Beginners

**A step-by-step explanation of how the entire project works, from start to finish.**

---

## Table of Contents

1. [Part 1: What is This Project?](#part-1-what-is-this-project)
2. [Part 2: The Three Layers](#part-2-the-three-layers)
3. [Part 3: Detailed Image Analysis](#part-3-detailed-image-analysis)
4. [Part 4: Inside the AI Brain](#part-4-inside-the-ai-brain)
5. [Part 5: Video Analysis](#part-5-video-analysis)
6. [Part 6: Live Feed Analysis](#part-6-live-feed-analysis)
7. [Complete Flow Summary](#complete-flow-summary)

---

## Part 1: What is This Project?

### The Big Picture

Imagine you're a hiring manager interviewing job candidates. You want to know: **"Is this person confident?"**

**This project does exactly that!** 🎯

### The Simple Idea

```
Upload a photo/video or use your webcam
           ↓
System looks at person's face
           ↓
System recognizes emotions (smile = happy, frown = sad, etc.)
           ↓
System says: "This person is 85% confident!"
           ↓
Result is saved and shown to you
```

### Real-World Analogy

Think of it like a **lie detector machine for emotions**:
- A lie detector measures your heartbeat to know if you're lying
- This project measures your **facial expressions** to know if you're confident

---

## Part 2: The Three Layers

This project is like a **sandwich with 3 layers**:

```
┌─────────────────────────────────────┐
│  LAYER 3: BRAIN 🧠                  │
│  (The AI/ML - PyTorch)              │
│  The smart part that recognizes     │
│  emotions from faces                │
└─────────────────────────────────────┘
         ↑        ↓
┌─────────────────────────────────────┐
│  LAYER 2: MIDDLE 🔧                 │
│  (Django Backend)                   │
│  The coordinator - receives requests│
│  sends to brain, saves results      │
└─────────────────────────────────────┘
         ↑        ↓
┌─────────────────────────────────────┐
│  LAYER 1: TOP 👁️                    │
│  (Frontend - HTML/CSS/JavaScript)   │
│  What you see on screen             │
│  Buttons, upload forms, results     │
└─────────────────────────────────────┘
```

### What Each Layer Does

**LAYER 1 - Frontend (What you see):**
- It's like the **window of a store**
- You see pretty buttons saying "Upload Image" or "Start Webcam"
- You can click and interact with it
- Files: `templates/app.html`, `templates/live_feed.html`

**LAYER 2 - Backend (The coordinator):**
- It's like the **store manager**
- Receives your request (e.g., "analyze this image")
- Tells the AI brain to analyze it
- Saves the results in a database (like a filing cabinet)
- Sends results back to you
- Files: `fer_app/views.py`, `fer_app/api_views.py`, `fer_app/models.py`

**LAYER 3 - AI Brain (The smart part):**
- It's like the **expert psychologist**
- Looks at the image
- Recognizes emotions
- Calculates confidence score
- Files: `fer_app/ml/emotion_inference.py`, `fer_app/ml/confidence_analyzer.py`

---

## Part 3: Detailed Image Analysis

### The Complete Image Analysis Journey

```
USER UPLOADS IMAGE
       ↓
FRONTEND: Browser shows upload button → User clicks "Analyze"
       ↓
SENDS TO BACKEND: Image travels to Django server
       ↓
BACKEND: Receives image, saves it to disk
       ↓
BACKEND: Calls AI Brain to analyze
       ↓
AI BRAIN: Detects face → Recognizes emotion → Calculates confidence
       ↓
AI BRAIN: Sends result back to Backend
       ↓
BACKEND: Saves result in database (filing cabinet)
       ↓
BACKEND: Sends result back to Frontend
       ↓
FRONTEND: Shows result to user
       ↓
USER SEES: "Confidence: 85%, Emotion: Happy"
```

### Step-by-Step Code Breakdown

#### **STEP 1: User Uploads Image (Frontend)**

**File:** `templates/app.html` (Lines 1-100+)

The HTML form:

```html
<!-- LINE 45 onwards in app.html -->
<form id="upload-form">
    <input type="file" id="image-file" accept="image/*" required>
    <input type="text" id="candidate-name" placeholder="Candidate Name">
    <button type="submit">Analyze Image</button>
</form>
```

JavaScript that handles the upload:

```javascript
// When user clicks "Analyze Image" button
document.getElementById('upload-form').addEventListener('submit', function(event) {
    event.preventDefault();  // Stop default form behavior
    
    // Get the image file
    const file = document.getElementById('image-file').files[0];
    const candidateName = document.getElementById('candidate-name').value;
    
    // Create FormData (like an envelope with the file inside)
    const formData = new FormData();
    formData.append('file', file);
    formData.append('candidate_name', candidateName);
    
    // Send to backend
    fetch('/api/v1/analyze/image/', {  // This calls the backend function
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        // Display result: "Confidence: 85%"
        document.getElementById('result').innerHTML = 
            `<h2>Emotion: ${data.emotion}</h2>
             <p>Confidence: ${data.confidence_score}%</p>`;
    });
});
```

**What's happening:**
- User selects an image file and name
- Click "Analyze"
- Create FormData (like an envelope)
- Add file and name to envelope
- Send to backend using `fetch`

---

#### **STEP 2: Backend Receives Request**

**File:** `fer_app/api_urls.py` (Line 42)

```python
# URL routing - when browser sends to '/api/v1/analyze/image/'
path('analyze/image/', analyze_image_api, name='analyze_image_api'),
```

This tells Django: **"If someone sends data to /analyze/image/, call the function `analyze_image_api`"**

---

#### **STEP 3: The Main Function Starts**

**File:** `fer_app/api_views.py` (Lines 176-250+)

```python
@api_view(['POST'])                              # Line 176: Only accepts POST requests
@permission_classes([AllowAny])                  # Line 177: Anyone can use this
def analyze_image_api(request):                  # Line 178: Function starts
    """
    Analyze an uploaded image (API endpoint)
    
    POST /api/v1/analyze/image
    Form data:
        - file: Image file
        - candidate_name: Optional candidate name
    """
    
    # ─────────────────────────────────────────────────────────────
    # PART 1: LOAD THE AI MODEL (The Expert Brain)
    # ─────────────────────────────────────────────────────────────
    fer_model = get_fer_model()  # Line 179: Load the emotion recognition model
    
    # Check if model loaded successfully
    if fer_model is None or fer_model.model is None:  # Line 181
        # If model not loaded, send error to user
        return Response({
            'error': 'Emotion model not initialized. Please check server logs.'
        }, status=status.HTTP_503_SERVICE_UNAVAILABLE)  # Status 503 = server error
```

**What does `get_fer_model()` do?**

**File:** `fer_app/api_views.py` (Lines 37-40)

```python
def get_fer_model():
    """Get the FER model from app config (lazy loaded)"""
    fer_config = apps.get_app_config('fer_app')  # Line 39: Get Django app config
    return fer_config.get_fer_model()             # Line 40: Return the model object
```

**Real-world analogy:** It's like calling a company's hotline and saying "Let me talk to the AI expert who recognizes emotions."

---

#### **STEP 4: Extract File from Request**

**File:** `fer_app/api_views.py` (Lines 184-187)

```python
    # Check if file was actually provided
    if 'file' not in request.FILES:  # Line 184
        return Response({'error': 'No file provided'}, 
                       status=status.HTTP_400_BAD_REQUEST)  # Error: bad request

    file = request.FILES['file']                    # Line 186: Get the image file
    candidate_name = request.data.get('candidate_name', 'Unknown')  # Line 187
```

**What's happening:**
- `request.FILES['file']` = the image you uploaded (stored in computer RAM temporarily)
- `request.data.get('candidate_name')` = the person's name (or "Unknown" if not provided)

---

#### **STEP 5: Validate the Image File**

**File:** `fer_app/api_views.py` (Lines 189-191)

```python
    try:                                          # Line 189: Try to validate
        validate_image_file(file)
    except ValidationError as e:                  # Line 190: If validation fails
        return Response({'error': str(e)}, 
                       status=status.HTTP_400_BAD_REQUEST)
```

**What does `validate_image_file()` do?**

**File:** `fer_app/utils.py` (Lines 14-35)

```python
def validate_image_file(file):              # Line 14
    """Validate uploaded image file"""
    
    # Check 1: File size must be <= 10 MB
    if file.size > MAX_IMAGE_SIZE:          # Line 23
        # MAX_IMAGE_SIZE is defined in constants.py
        raise ValidationError(...)          # Reject file
    
    # Check 2: File extension must be .jpg, .png, etc.
    ext = os.path.splitext(file.name)[1].lower()  # Line 28: Get file extension
    if ext not in ALLOWED_IMAGE_EXTENSIONS:        # Line 29
        # ALLOWED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        raise ValidationError(...)          # Reject file
    
    return True  # If all checks pass, return True
```

**Real-world analogy:** It's like a security guard at a theme park checking:
1. ✓ Is your bag under the size limit?
2. ✓ Do you have a valid ticket?

**File:** `fer_app/constants.py` (Lines 24-26)

```python
# File upload settings
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
```

---

#### **STEP 6: Save Image to Disk**

**File:** `fer_app/api_views.py` (Lines 194-199)

```python
    # Create a filename with timestamp
    timestamp = timezone.now().timestamp()   # Line 194: Get current time (e.g., 1705315530.123456)
    filename = f"{timestamp}_{file.name}"    # Line 195: Create filename like "1705315530.123456_photo.jpg"
    
    # Create the full file path
    file_path = os.path.join(settings.MEDIA_ROOT, filename)  # Line 196
    # settings.MEDIA_ROOT = "uploads/" folder
    # So file_path = "uploads/1705315530.123456_photo.jpg"
    
    # Create the uploads folder if it doesn't exist
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)  # Line 197
    
    # Write the file to disk (save it permanently)
    with open(file_path, 'wb+') as destination:      # Line 198: Open file for writing
        for chunk in file.chunks():                  # Line 199: Read file in chunks
            destination.write(chunk)                 # Write each chunk to disk
```

**What's happening:**
- `timestamp = 1705315530.123456` (Unix timestamp = seconds since January 1, 1970)
- `filename = "1705315530.123456_photo.jpg"` (unique name so files don't overwrite each other)
- File is saved to: `uploads/1705315530.123456_photo.jpg`

**Real-world analogy:** It's like filing a document in a filing cabinet with a unique ID number.

---

#### **STEP 7: Load Image & Predict Emotions**

**File:** `fer_app/api_views.py` (Lines 201-213)

```python
    try:
        # Load the image from disk using OpenCV
        image = cv2.imread(file_path)        # Line 202: Read image file into memory
        
        # Check if image loaded successfully
        if image is None:                    # Line 203: If reading failed
            return Response({'error': 'Invalid image file'}, 
                           status=status.HTTP_400_BAD_REQUEST)
        
        # SEND TO AI BRAIN FOR EMOTION DETECTION
        predictions = fer_model.predict(image)  # Line 206: Main AI analysis happens here!
        
        # Check if any faces were found
        if len(predictions) == 0:            # Line 208: If no faces detected
            return Response({
                'success': False,
                'message': 'No faces detected in the image',
                'face_count': 0
            })
```

**What does `fer_model.predict(image)` do?** This is explained in Part 4.

---

#### **STEP 8: Calculate Confidence Score**

**File:** `fer_app/api_views.py` (Line 210-223)

```python
    # Analyze confidence for each face
    results = []
    for pred in predictions:  # predictions = list from AI brain
        # Call ConfidenceAnalyzer to convert emotion → confidence
        confidence_result = analyzer.get_confidence_level(
            pred['emotion_index'],              # 3 (happy)
            pred['emotion_probabilities'][pred['emotion_index']],  # 0.85 (85% certain)
            pred['emotion_probabilities']       # Full distribution [0.02, 0.03, 0.01, 0.85...]
        )
        results.append(confidence_result)
```

---

#### **STEP 9: Save to Database**

**File:** `fer_app/api_views.py` (Lines 225-240)

```python
    # Save to database
    analysis = Analysis.objects.create(
        user=request.user if request.user.is_authenticated else None,
        candidate_name=candidate_name,          # "John Doe"
        analysis_type='image',                  # "image"
        emotion=primary_result['emotion'],      # "happy"
        emotion_probability=primary_result['emotion_probability'],  # 0.85
        confidence_score=primary_result['confidence_score'],        # 0.90
        confidence_level=primary_result['confidence_level'],        # "High"
        description=primary_result['description'],                  # "The candidate appears..."
        emotion_distribution=json.dumps(emotion_dist),              # Full emotion array as JSON
        file_path=file_path,                    # "uploads/1705315530.123456_photo.jpg"
        face_count=len(predictions)
    )
```

**What this does:**
- Creates a new record in the database
- Stores all analysis results for future reference

**Database Model (fer_app/models.py, Lines 1-35):**

```python
class Analysis(models.Model):
    """Store analysis results in database"""
    user = models.ForeignKey(User, ...)                    # Which user ran the analysis
    candidate_name = models.CharField(max_length=100)      # "John Doe"
    analysis_type = models.CharField(...)                  # "image", "video", or "live"
    emotion = models.CharField(...)                        # "happy"
    emotion_probability = models.FloatField()              # 0.85
    confidence_score = models.FloatField()                 # 0.90
    confidence_level = models.CharField(...)               # "High"
    description = models.TextField()                       # Full description
    emotion_distribution = models.TextField()              # JSON string of all probabilities
    file_path = models.CharField(...)                      # Path to uploaded file
    timestamp = models.DateTimeField(default=timezone.now) # When analysis was done
    face_count = models.IntegerField()                     # Number of faces detected
```

---

#### **STEP 10: Send Result Back to Frontend**

**File:** `fer_app/api_views.py` (Lines 241-250+)

```python
    # Return result to browser (as JSON)
    return Response({
        'success': True,
        'emotion': 'happy',
        'emotion_probability': 0.85,
        'confidence_score': 0.90,
        'confidence_level': 'High',
        'description': 'The candidate appears very confident and composed.',
        'face_count': 1,
        'file_path': 'uploads/1705315530.123456_photo.jpg',
        'timestamp': '2024-01-15T10:30:15.123456Z'
    })
```

---

#### **STEP 11: Browser Shows Result**

**File:** `templates/app.html` (JavaScript in the page)

```javascript
fetch('/api/v1/analyze/image/', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(data => {
    // Display result
    document.getElementById('result').innerHTML = `
        <div class="result-card">
            <h2>Emotion: ${data.emotion}</h2>
            <p>Confidence: ${(data.confidence_score * 100).toFixed(1)}%</p>
            <p>Level: ${data.confidence_level}</p>
            <p>${data.description}</p>
        </div>
    `;
});
```

---

## Part 4: Inside the AI Brain

### How Emotion Recognition Works

The AI brain is a special computer program called a **neural network** (DeiT-Base Vision Transformer). Think of it like:

```
A person who studied 10,000 faces to learn what emotions look like.
Now when you show them a new face, they can recognize the emotion instantly.
```

### The Prediction Process (Step-by-Step)

**File:** `fer_app/ml/emotion_inference.py`

```
INPUT: Image file (photo.jpg)
   ↓
STEP 1: Load image
   ↓
STEP 2: Convert image format (BGR → RGB)
   ↓
STEP 3: Detect face in image
   ↓
STEP 4: Extract & resize face
   ↓
STEP 5: Prepare for AI (normalize pixel values)
   ↓
STEP 6: Run through AI model
   ↓
STEP 7: Get emotion probabilities
   ↓
STEP 8: Fix AI bias
   ↓
STEP 9: Choose the emotion
   ↓
OUTPUT: emotion_index, probabilities, face_location
```

### Real Code - Lines 223-330

```python
def predict(self, image_input):
    """
    Predict emotion from an image or file path
    Returns a list of predictions
    """
    try:
        # ───────────────────────────────────────────────────────
        # STEP 1: LOAD IMAGE (if it's a file path)
        # ───────────────────────────────────────────────────────
        
        # Line 226-230: Check if input is a file path (string) or already loaded (numpy array)
        if isinstance(image_input, str):
            bgr = cv2.imread(image_input)  # Read image file from disk
            if bgr is None:
                raise ValueError(f"Failed to load image: {image_input}")
        else:
            bgr = image_input  # Already loaded image
        
        # ───────────────────────────────────────────────────────
        # STEP 2: CONVERT IMAGE COLOR (BGR → RGB)
        # ───────────────────────────────────────────────────────
        
        # Line 235-236: Convert image colors
        # BGR = Blue-Green-Red (OpenCV's format)
        # RGB = Red-Green-Blue (what MTCNN expects)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)  # Convert to PIL Image
        
        # ───────────────────────────────────────────────────────
        # STEP 3: DETECT FACE(S) IN IMAGE
        # ───────────────────────────────────────────────────────
        
        # Line 239-246: Use MTCNN to find faces
        # MTCNN = Multi-task Cascaded Convolutional Networks
        # A specialized AI just for detecting faces
        try:
            boxes, _ = self.mtcnn.detect(pil_img)  # Get face bounding boxes
        except Exception:
            boxes = None
        
        # If no faces found, return empty
        if boxes is None or len(boxes) == 0:
            return []  # No face detected!
        
        # ───────────────────────────────────────────────────────
        # STEP 4: EXTRACT & ALIGN FACE
        # ───────────────────────────────────────────────────────
        
        # Line 249-253: Extract just the face, ignore the background
        face_tensor = self.mtcnn(pil_img)  # Automatically crops and resizes to 224×224
        
        if face_tensor is None:
            return []
        
        # Convert from tensor format back to image format
        face_np = face_tensor.permute(1, 2, 0).cpu().numpy()
        face_np = (face_np * 128 + 127.5).clip(0, 255).astype(np.uint8)
        face_pil = Image.fromarray(face_np)
        
        # ───────────────────────────────────────────────────────
        # STEP 5: PREPARE FOR AI (NORMALIZE)
        # ───────────────────────────────────────────────────────
        
        # Line 256-257: Apply transforms to prepare image for AI
        # self.transform does:
        #   - Resize to 224×224
        #   - Convert pixels to 0-1 range
        #   - Normalize using ImageNet statistics (mean, std)
        face_input = self.transform(face_pil).unsqueeze(0).to(self.device)
        
        # ───────────────────────────────────────────────────────
        # STEP 6-7: RUN THROUGH AI MODEL
        # ───────────────────────────────────────────────────────
        
        # Line 260-261: THE MAIN AI ANALYSIS!
        with torch.no_grad():  # Don't calculate gradients (faster)
            outputs = self.model(face_input)  # Feed to DeiT-Base model
            probs = F.softmax(outputs, dim=1).squeeze(0).cpu().numpy()
        
        # probs = [0.01, 0.05, 0.02, 0.70, 0.15, 0.04, 0.03]
        #          angry, disgust, fear, happy, sad, surprise, neutral
        # "This face has 70% happy, 15% sad, 5% disgust..." etc
        
        # ───────────────────────────────────────────────────────
        # STEP 8: FIX AI BIAS (IMPORTANT!)
        # ───────────────────────────────────────────────────────
        
        # Line 267-303: The AI has a BIAS!
        # During training, some emotions had more examples than others.
        # So the AI learned to over-predict rare emotions.
        #
        # Example: 
        # - "happy" had 8,989 training examples
        # - "disgust" had only 547 training examples
        # This made the AI think disgust is more important!
        #
        # Fix: Multiply probabilities to balance this
        corrected_probs = probs * _SQRT_PRIOR_WEIGHTS  # Adjust for training bias
        corrected_probs = corrected_probs / corrected_probs.sum()  # Re-normalize
        
        # ───────────────────────────────────────────────────────
        # STEP 9: CHOOSE THE WINNER EMOTION
        # ───────────────────────────────────────────────────────
        
        # Line 305: Find emotion with highest probability
        emotion_index = int(np.argmax(corrected_probs))
        # emotion_index = 3 means "happy" (index 0=angry, 1=disgust, 2=fear, 3=happy...)
        
        # ───────────────────────────────────────────────────────
        # RETURN RESULTS
        # ───────────────────────────────────────────────────────
        
        return [{
            'emotion_index': emotion_index,              # 3 (for "happy")
            'emotion_probabilities': corrected_probs.tolist(),  # [0.01, 0.04, 0.02, 0.72, 0.12, 0.05, 0.04]
            'face_location': {                           # Where the face was found
                'x': face_x,
                'y': face_y,
                'w': face_width,
                'h': face_height
            }
        }]
```

### The Confidence Calculator

**File:** `fer_app/ml/confidence_analyzer.py`

**File:** `fer_app/constants.py` (Lines 8-24)

```python
# EMOTION TO CONFIDENCE MAPPING
EMOTION_TO_CONFIDENCE = {
    'happy':    1.00,  # Happy face = 100% confident!
    'surprise': 0.80,  # Surprised face = 80% confident
    'neutral':  0.50,  # Neutral face = 50% confident (uncertain)
    'angry':    0.40,  # Angry face = 40% confident (angry = less confident)
    'disgust':  0.35,  # Disgusted = 35% confident
    'fear':     0.20,  # Fear = 20% confident (very low confidence)
    'sad':      0.10   # Sad = 10% confident (very low confidence)
}

# CONFIDENCE LEVEL THRESHOLDS
CONFIDENCE_THRESHOLDS = {
    'high': 0.70,      # >= 70% = "High confidence"
    'moderate': 0.50,  # >= 50% = "Moderate confidence"
    'low': 0.30,       # >= 30% = "Low confidence"
    'very_low': 0.0    # < 30% = "Very Low confidence"
}
```

**How it calculates confidence:**

```python
def get_confidence_level(emotion_index, probability, emotion_distribution):
    """
    Example: emotion_index=3 (happy), probability=0.85
    """
    # Get emotion name from index
    emotion = EMOTION_LABELS[emotion_index]  # emotion = "happy"
    
    # Calculate confidence score
    # If emotion_distribution provided (full emotion array):
    if emotion_distribution is not None:
        confidence_score = weighted_confidence(emotion_distribution)
        # = (angry*0.40 + disgust*0.35 + fear*0.20 + happy*1.00 + sad*0.10 + surprise*0.80 + neutral*0.50)
        # = (0.02*0.40 + 0.03*0.35 + 0.01*0.20 + 0.85*1.00 + 0.05*0.10 + 0.02*0.80 + 0.02*0.50)
        # = 0.008 + 0.0105 + 0.002 + 0.85 + 0.005 + 0.016 + 0.01
        # = 0.9015 (approximately 0.90)
    
    # Determine confidence level
    if confidence_score >= 0.70:
        level = "High"
    elif confidence_score >= 0.50:
        level = "Moderate"
    elif confidence_score >= 0.30:
        level = "Low"
    else:
        level = "Very Low"
    
    return {
        'emotion': 'happy',
        'emotion_probability': 0.85,
        'confidence_score': 0.90,
        'confidence_level': 'High',
        'description': 'The candidate appears very confident and composed.'
    }
```

---

## Part 5: Video Analysis

### What is Video Analysis?

Instead of analyzing **one image**, we analyze a **moving video** (many images per second).

**Real-world analogy:**
- Image analysis = Taking a photo at one moment
- Video analysis = Recording 30 photos per second, then analyzing each one

### The Complete Video Analysis Journey

```
USER UPLOADS VIDEO (e.g., interview_video.mp4)
       ↓
FRONTEND: Browser shows upload form → User clicks "Analyze Video"
       ↓
SENDS TO BACKEND: Video travels to Django server
       ↓
BACKEND: Validates video, saves to disk
       ↓
BACKEND: Opens video file, reads frame by frame
       ↓
FOR EACH FRAME (every N frames due to sampling):
  ├─ Extract frame (a single image)
  ├─ Run AI on frame (emotion recognition)
  ├─ Store emotion result
       ↓
AFTER ALL FRAMES PROCESSED:
  ├─ Calculate average emotion across all frames
  ├─ Calculate overall confidence
       ↓
BACKEND: Save results to database
       ↓
BACKEND: Send results to frontend
       ↓
FRONTEND: Show "Overall Emotion: Happy, Confidence: 82%"
       ↓
USER SEES: Video analysis complete with detailed breakdown
```

### URL Routing

**File:** `fer_app/api_urls.py` (Line 46)

```python
path('analyze/video/', analyze_video_api, name='analyze_video_api'),
```

### Main Function - Video Analysis

**File:** `fer_app/api_views.py` (Lines 281-411)

```python
@api_view(['POST'])                              # Line 281: Only POST requests
@permission_classes([AllowAny])                  # Line 282
def analyze_video_api(request):                  # Line 283: Function starts
    """
    Analyze an uploaded video (API endpoint)
    
    POST /api/v1/analyze/video
    Form data:
        - file: Video file
        - candidate_name: Optional candidate name
        - sample_rate: Analyze every N frames (default: 30)
    """
    
    # Load AI model
    fer_model = get_fer_model()  # Line 290
    
    # Check if model is loaded
    if fer_model is None or fer_model.model is None:  # Line 292
        return Response({'error': 'Model not initialized'}, status=503)
    
    # Check if video file provided
    if 'file' not in request.FILES:  # Line 295
        return Response({'error': 'No file provided'}, status=400)
    
    # Extract file and other data
    file = request.FILES['file']                    # Line 298: Video file
    candidate_name = request.data.get('candidate_name', 'Unknown')  # Line 299: Person's name
    
    # Validate video file
    try:
        validate_video_file(file)  # Line 303: Check size, format
    except ValidationError as e:
        return Response({'error': str(e)}, status=400)
    
    # Get sample rate (how often to analyze frames)
    sample_rate = validate_sample_rate(request.data.get('sample_rate'))  # Line 307
```

**What is "sample_rate"?**

```
A video has 30 frames per second (FPS)
If sample_rate = 30, we analyze every 30th frame
So we analyze only 1 frame per second (not all 30!)

This saves time & computer power!
```

### Save Video & Open for Analysis

**File:** `fer_app/api_views.py` (Lines 309-330)

```python
    # Save uploaded file
    timestamp = timezone.now().timestamp()          # Line 309: Current time
    filename = f"{timestamp}_{file.name}"           # Line 310: Unique filename
    file_path = os.path.join(settings.MEDIA_ROOT, filename)  # Line 311
    
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True) # Line 313: Create uploads folder
    
    with open(file_path, 'wb+') as destination:     # Line 315: Save to disk
        for chunk in file.chunks():
            destination.write(chunk)
    
    try:
        # Open the video file
        cap = cv2.VideoCapture(file_path)           # Line 320: Open video
        
        # Check if video opened successfully
        if not cap.isOpened():                       # Line 321
            return Response({'error': 'Invalid video file'}, status=400)
        
        try:
            # Counters and storage
            frame_count = 0                          # Line 324: Total frames in video
            analyzed_frames = 0                      # Line 325: How many we analyzed
            all_predictions = []                     # Line 326: Store all emotion results
            frame_emotions = []                      # Line 327: Store emotion names
            frame_confidences = []                   # Line 328: Store confidence scores
```

### Read Frames One by One

**File:** `fer_app/api_views.py` (Lines 330-346)

```python
            # Read video frame by frame
            while True:                              # Line 330: Loop through all frames
                ret, frame = cap.read()              # Line 331: Get one frame
                # ret = True if frame exists, False if video ended
                # frame = the actual image data
                
                if not ret:                          # Line 332: If video ended
                    break                            # Line 333: Exit loop
                
                # SAMPLE FRAMES (don't analyze every frame!)
                if frame_count % sample_rate == 0:   # Line 336: Analyze this frame?
                    # YES! Analyze this frame
                    predictions = fer_model.predict(frame)  # Line 337: Run AI!
                    
                    if len(predictions) > 0:         # Line 338: Did we find a face?
                        # YES! Extract results
                        probs = predictions[0]['emotion_probabilities']  # Line 339
                        all_predictions.append(probs)  # Line 340: Store for later
                        
                        # Get dominant emotion
                        dom_idx = predictions[0]['emotion_index']  # Line 341
                        
                        # Calculate confidence for this frame
                        frame_conf = analyzer.get_confidence_level(dom_idx, probs[dom_idx], probs)
                        frame_emotions.append(frame_conf['emotion'])  # Line 342
                        frame_confidences.append(frame_conf['confidence_score'])  # Line 343
                        
                        analyzed_frames += 1         # Line 344: Increment counter
                
                frame_count += 1                     # Line 346: Move to next frame
```

### Calculate Average Emotion

**File:** `fer_app/api_views.py` (Lines 348-380)

```python
            # Check if any faces were found
            if len(all_predictions) == 0:            # Line 348
                return Response({
                    'success': False,
                    'message': 'No faces detected in the video',
                    'frames_analyzed': analyzed_frames
                })
            
            # Calculate AVERAGE emotion distribution
            avg_probs = np.mean(all_predictions, axis=0)  # Line 354
            
            # Find the dominant emotion (highest probability)
            dominant_emotion_idx = np.argmax(avg_probs)  # Line 355
            
            # Calculate overall confidence
            confidence_result = analyzer.get_confidence_level(
                dominant_emotion_idx,                # Line 357-360
                avg_probs[dominant_emotion_idx],
                avg_probs
            )
            
            # Analyze complete emotion distribution
            overall_analysis = analyzer.analyze_emotion_distribution(avg_probs)  # Line 362
```

### Save to Database

**File:** `fer_app/api_views.py` (Lines 364-380)

```python
            # Save to database
            analysis = Analysis.objects.create(       # Line 364
                user=request.user if request.user.is_authenticated else None,
                candidate_name=candidate_name,
                analysis_type='video',
                file_path=file_path,
                emotion=confidence_result['emotion'],
                emotion_probability=float(confidence_result['emotion_probability']),
                confidence_score=float(confidence_result['confidence_score']),
                confidence_level=confidence_result['confidence_level'],
                description=confidence_result['description'],
                emotion_distribution=json.dumps(overall_analysis['emotion_distribution']),
                face_count=1
            )
```

### Create Frame-by-Frame Breakdown

**File:** `fer_app/api_views.py` (Lines 382-400)

```python
            # Count emotions frame by frame
            from collections import Counter
            emotions_counter = Counter(frame_emotions)  # Line 383: Count each emotion
            
            total_ef = len(frame_emotions)            # Line 384: Total frames analyzed
            
            # Create breakdown
            frame_emotion_breakdown = [
                {
                    'emotion': emo,
                    'count': cnt,
                    'percentage': round(cnt / total_ef * 100, 1)
                }
                for emo, cnt in emotions_counter.most_common()
            ]
            
            # Calculate average confidence across all frames
            overall_avg_confidence = round(
                sum(frame_confidences) / len(frame_confidences), 3  # Line 393
            )
```

### Send Complete Results

**File:** `fer_app/api_views.py` (Lines 397-411)

```python
            return Response({
                'success': True,
                'total_frames': frame_count,
                'analyzed_frames': analyzed_frames,
                'dominant_emotion': confidence_result['emotion'],
                'confidence_analysis': overall_analysis,
                'frame_emotion_breakdown': frame_emotion_breakdown,
                'overall_avg_confidence': overall_avg_confidence,
            })
```

---

## Part 6: Live Feed Analysis

### What is Live Feed Analysis?

Instead of uploading a video file, you use your **webcam** and get **real-time analysis** as you move.

**Real-world analogy:**
- Video upload = Recording a video, then analyzing it later
- Live feed = Analyzing your face in REAL TIME, moment by moment

### The Complete Live Feed Journey

**File:** `templates/live_feed.html` (Lines 90-165)

```javascript
// STEP 1: USER CLICKS "START CAMERA" BUTTON
async function startCamera() {
    try {
        // Request browser permission to access webcam
        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },    // Resolution: 640x480
                height: { ideal: 480 },
                facingMode: 'user'        // Use front-facing camera
            }
        });
        
        // Get video element
        const video = document.getElementById('webcam');
        video.srcObject = stream;  // Feed webcam stream to video element
        video.style.display = 'block';
        video.style.transform = 'scaleX(-1)';  // Mirror for natural look
        
        // Update UI
        document.getElementById('start-btn').classList.add('hidden');
        document.getElementById('stop-btn').classList.remove('hidden');
        document.getElementById('status-dot').classList.add('status-active');
        
        // Wait for video to load
        await new Promise(resolve => {
            video.onloadedmetadata = () => {
                video.play();
                resolve();
            };
        });
        
        // START THE MAIN ANALYSIS LOOP!
        isAnalyzing = true;
        requestAnimationFrame(continuousAnalysis);  // Start looping
        
    } catch (err) {
        showAlert('Could not access camera: ' + err.message, 'error');
    }
}
```

### Continuous Analysis Loop

**File:** `templates/live_feed.html` (Lines 170-215)

```javascript
// This function runs repeatedly (30+ times per second)
async function continuousAnalysis() {
    if (!isAnalyzing || !stream) return;  // If stopped, exit
    
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    
    // Count frames for FPS
    frameCount++;
    updateFPS();
    
    // Frame skipping for performance
    frameSkipCounter++;
    const currentTime = Date.now();
    const timeSinceLastAnalysis = currentTime - lastAnalysisTime;
    
    // FRAME SKIPPING: Don't analyze EVERY frame, only every 3rd frame
    if (frameSkipCounter >= FRAME_SKIP &&
        !analyzing &&
        timeSinceLastAnalysis >= MIN_ANALYSIS_INTERVAL) {
        
        frameSkipCounter = 0;
        lastAnalysisTime = currentTime;
        analyzing = true;
        
        try {
            // SEND FRAME TO BACKEND FOR ANALYSIS
            await analyzeFrame(video, canvas, ctx);
        } catch (err) {
            console.error('Analysis error:', err);
        } finally {
            analyzing = false;
        }
    }
    
    // Draw bounding box and emotion label
    drawOverlay(canvas, ctx, video);
    
    // Keep looping
    requestAnimationFrame(continuousAnalysis);
}
```

**What's happening:**
- `FRAME_SKIP = 2` means we process every 3rd frame
- `MIN_ANALYSIS_INTERVAL = 300ms` means at least 300ms between analyses
- So instead of 30 analyses per second, we do ~3 per second

### Capture Frame & Send to Backend

**File:** `templates/live_feed.html` (Lines 217-260)

```javascript
async function analyzeFrame(video, canvas, ctx) {
    // Set canvas size to match video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    
    // Create temporary canvas (for un-mirroring)
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = canvas.width;
    tempCanvas.height = canvas.height;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Draw frame without mirroring
    tempCtx.save();
    tempCtx.scale(-1, 1);
    tempCtx.drawImage(video, -tempCanvas.width, 0, tempCanvas.width, tempCanvas.height);
    tempCtx.restore();
    
    // Convert image to BASE64 (text format)
    const frameData = tempCanvas.toDataURL('image/jpeg', 0.6);
    
    try {
        // SEND TO BACKEND FOR ANALYSIS
        const startTime = performance.now();
        
        const response = await fetch(`${API_BASE}/api/analyze/frame`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                frame: frameData,
                candidate_name: document.getElementById('candidate-name').value || 'Live Session'
            })
        });
        
        const data = await response.json();
        const processingTime = Math.round(performance.now() - startTime);
        
        // Check if analysis was successful
        if (data.success && data.result) {
            currentEmotionData = data.result;
            currentEmotionData.processingTime = processingTime;
            updateDisplay(data.result);
            maybeAutoSaveFrame(frameData, data.result);
        } else {
            currentEmotionData = null;
            document.getElementById('current-emotion').textContent = 'No Face Detected';
            document.getElementById('confidence-bar').style.width = '0%';
        }
        
    } catch (err) {
        console.error('Analysis error:', err);
        currentEmotionData = null;
    }
}
```

### Draw Bounding Box

**File:** `templates/live_feed.html` (Lines 262-290)

```javascript
function drawOverlay(canvas, ctx, video) {
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Check if we have face data
    if (currentEmotionData && currentEmotionData.face_location) {
        const face = currentEmotionData.face_location;
        
        // Mirror coordinates for display
        const mirroredX = canvas.width - face.x - face.w;
        
        // Draw green bounding box
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 3;
        ctx.strokeRect(mirroredX, face.y, face.w, face.h);
        
        // Prepare emotion label
        const emotion = currentEmotionData.emotion?.toUpperCase() || 'DETECTING';
        const confidence = Math.round(parseFloat(currentEmotionData.confidence_score) * 100);
        
        // Draw emotion label
        ctx.fillStyle = '#00ff00';
        ctx.font = 'bold 18px Inter, sans-serif';
        ctx.fillText(`${emotion} (${confidence}%)`, mirroredX, face.y - 10);
        
        // Draw processing time
        if (currentEmotionData.processingTime) {
            ctx.font = '12px Inter, sans-serif';
            ctx.fillText(`${currentEmotionData.processingTime}ms`, mirroredX, face.y + face.h + 20);
        }
    }
}
```

### Update Statistics Display

**File:** `templates/live_feed.html` (Lines 292-325)

```javascript
function updateDisplay(result) {
    currentEmotionData = result;
    
    // Update emotion label
    document.getElementById('current-emotion').textContent = 
        result.emotion.charAt(0).toUpperCase() + result.emotion.slice(1);
    
    // Update confidence bar
    const confidenceDecimal = parseFloat(result.confidence_score);
    const confidencePercent = Math.round(confidenceDecimal * 100);
    
    document.getElementById('confidence-text').textContent = confidencePercent + '%';
    document.getElementById('confidence-bar').style.width = confidencePercent + '%';
    
    // Change color based on level
    const bar = document.getElementById('confidence-bar');
    if (result.confidence_level === 'High') {
        bar.style.background = 'linear-gradient(90deg, #11998e 0%, #38ef7d 100%)';
    } else if (result.confidence_level === 'Moderate') {
        bar.style.background = 'linear-gradient(90deg, #f093fb 0%, #f5576c 100%)';
    } else if (result.confidence_level === 'Low') {
        bar.style.background = 'linear-gradient(90deg, #fa709a 0%, #fee140 100%)';
    } else {
        bar.style.background = 'linear-gradient(90deg, #4facfe 0%, #00f2fe 100%)';
    }
    
    // Update stats
    document.getElementById('stat-emotion').textContent = 
        result.emotion.charAt(0).toUpperCase() + result.emotion.slice(1);
    document.getElementById('stat-confidence').textContent = confidenceDecimal.toFixed(2);
    document.getElementById('stat-level').textContent = result.confidence_level;
    document.getElementById('stat-frames').textContent = frameCount;
    
    // Update emotion chart
    updateEmotionChart(result.emotion_probabilities);
    
    // Add to history
    addToHistory(result);
}
```

### Update Emotion Distribution Chart

**File:** `templates/live_feed.html` (Lines 327-350)

```javascript
function updateEmotionChart(probabilities) {
    const container = document.getElementById('emotion-bars');
    container.innerHTML = '';
    
    emotionLabels.forEach((emotion, idx) => {
        const percent = Math.round(probabilities[idx] * 100);
        
        const barDiv = document.createElement('div');
        barDiv.className = 'emotion-bar';
        barDiv.innerHTML = `
            <div class="emotion-label">
                <span>${emotion.charAt(0).toUpperCase() + emotion.slice(1)}</span>
                <span>${percent}%</span>
            </div>
            <div class="bar-container">
                <div class="bar-fill" style="width: ${percent}%"></div>
            </div>
        `;
        
        container.appendChild(barDiv);
    });
}
```

---

## Complete Flow Summary

### Image Analysis Flow

```
START
  ↓
USER UPLOADS IMAGE
  ↓
FRONTEND (templates/app.html)
  - Create FormData with file + name
  - Send POST to /api/v1/analyze/image/
  ↓
BACKEND URL ROUTING (fer_app/api_urls.py Line 42)
  - Route to analyze_image_api function
  ↓
BACKEND FUNCTION (fer_app/api_views.py Lines 176-250)
  1. Load AI model (get_fer_model())
  2. Extract file from request
  3. Validate image (validate_image_file)
  4. Save to disk (uploads/timestamp_filename)
  5. Load image with OpenCV
  6. Predict emotion (fer_model.predict)
  ↓
AI BRAIN (fer_app/ml/emotion_inference.py Lines 223-330)
  1. Load image (cv2.imread)
  2. Convert BGR → RGB
  3. Detect face (MTCNN)
  4. Extract face
  5. Normalize (transform)
  6. Run DeiT-Base model
  7. Fix bias (class-prior correction)
  8. Return emotion + probabilities
  ↓
CONFIDENCE CALCULATION (fer_app/ml/confidence_analyzer.py)
  - Convert emotion → confidence score
  - Determine confidence level (High/Moderate/Low/Very Low)
  ↓
SAVE TO DATABASE (fer_app/models.py - Analysis model)
  - Store: emotion, confidence, file_path, timestamp, etc.
  ↓
SEND RESPONSE TO FRONTEND
  - JSON: emotion, confidence_score, confidence_level, etc.
  ↓
DISPLAY RESULT (templates/app.html - JavaScript)
  - Show: "Emotion: Happy, Confidence: 85%"
  ↓
END
```

### Video Analysis Flow

```
START
  ↓
USER UPLOADS VIDEO
  ↓
FRONTEND (templates/app.html)
  - Send POST to /api/v1/analyze/video/
  ↓
BACKEND FUNCTION (fer_app/api_views.py Lines 281-411)
  1. Load AI model
  2. Validate video file
  3. Save to disk
  4. Open with cv2.VideoCapture
  ↓
LOOP: Read Frame by Frame
  for frame in video:
    if frame_index % sample_rate == 0:
      - Run emotion detection (AI brain)
      - Store emotion + confidence
  ↓
AFTER LOOP: Calculate Averages
  - avg_emotion = average of all emotions
  - overall_confidence = average of all confidences
  - frame_breakdown = count of each emotion
  ↓
SAVE TO DATABASE
  - Store: average_emotion, overall_confidence, breakdown
  ↓
SEND RESPONSE TO FRONTEND
  - JSON: total_frames, analyzed_frames, breakdown, etc.
  ↓
DISPLAY RESULTS (templates/app.html)
  - Show: "Happy: 80%, Neutral: 15%, Sad: 5%"
  ↓
END
```

### Live Feed Analysis Flow

```
START
  ↓
USER CLICKS "START CAMERA"
  ↓
BROWSER (templates/live_feed.html)
  - Request camera access (navigator.mediaDevices.getUserMedia)
  - Stream webcam to video element
  ↓
CONTINUOUS LOOP (requestAnimationFrame - 30+ times per second)
  while isAnalyzing:
    if (frame_skip_counter >= 3 AND time_since_last_analysis >= 300ms):
      - Capture frame from webcam
      - Convert to base64 JPEG
      - Send POST to /api/analyze/frame/
      - Wait for response (100-300ms)
      - If emotion detected:
        * Store in currentEmotionData
        * Update display
        * Draw bounding box
        * Update statistics
    - Draw overlay (bounding box + labels)
    - Continue loop
  ↓
USER SEES:
  - Live camera feed
  - Green box around face
  - Emotion label: "HAPPY"
  - Confidence bar (animated)
  - Statistics panel
  - Emotion distribution chart
  - Detection history
  ↓
USER CLICKS "STOP CAMERA"
  - Stop analyzing
  - Stop camera stream
  - Clear display
  ↓
END
```

### Video vs Live Feed vs Image - Quick Comparison

| Aspect | Image | Video | Live Feed |
|--------|-------|-------|-----------|
| **Upload** | Single photo | Video file | Webcam stream |
| **Frames** | 1 frame | Many frames (sampled) | Continuous stream |
| **Processing** | Instant | Batch (all at once) | Real-time (per frame) |
| **Database** | Saves 1 record | Saves 1 record + breakdown | Multiple auto-saves |
| **User sees** | One result | Summary + breakdown | Live updates |
| **Time taken** | < 1 second | 5-30 seconds | Continuous |
| **File location** | `fer_app/api_views.py` L176-250 | `fer_app/api_views.py` L281-411 | `templates/live_feed.html` |

---

## Key Files and Their Purposes

### Frontend Files
- **templates/app.html**: Main UI for image/video upload and results
- **templates/live_feed.html**: Live webcam emotion analysis
- **static/css/app.css**: Styling for main app
- **static/css/live_feed.css**: Styling for live feed

### Backend Core Files
- **fer_app/api_views.py**: Main API functions (analyze_image_api, analyze_video_api)
- **fer_app/views.py**: Web page views
- **fer_app/urls.py**: Web URL routing
- **fer_app/api_urls.py**: API URL routing
- **fer_app/models.py**: Database models (Analysis, OTPVerification)
- **fer_app/serializers.py**: Data serialization for API
- **fer_app/constants.py**: Configuration constants

### AI/ML Files
- **fer_app/ml/emotion_inference.py**: Emotion recognition model (DeiT-Base)
- **fer_app/ml/confidence_analyzer.py**: Confidence score calculation
- **fer_app/checkpoints_finetuned/best_emotion_model.pth**: Trained model weights

### Utility Files
- **fer_app/utils.py**: File validation functions
- **fer_app/auth_views.py**: Authentication and OTP handling
- **fer_project/settings.py**: Django settings
- **manage.py**: Django management command
- **requirements.txt**: Python dependencies

---

## How Data Flows Through the System

### 1. User Request Enters
```
Browser → Frontend (HTML/JavaScript) → HTTP POST Request
```

### 2. Backend Receives Request
```
HTTP Request → Django URL Router → Function (analyze_image_api, etc.)
```

### 3. Validation & Storage
```
Validate File → Save to Disk (uploads/) → Ready for Analysis
```

### 4. AI Analysis
```
Image File → Load Model → Detect Face → Run DeiT-Base → Get Emotions
```

### 5. Confidence Calculation
```
Emotion Probabilities → Apply Confidence Mapping → Calculate Score
```

### 6. Database Storage
```
Results → Create Analysis Record → Save to Database
```

### 7. Response to Frontend
```
JSON Response → HTTP 200 OK → Frontend Receives Data
```

### 8. Display to User
```
JavaScript Updates DOM → User Sees Results on Screen
```

---

## Technical Concepts Explained Simply

### What is Django?
A Python framework that handles web requests, routes URLs, and manages databases.

**Analogy:** Like a restaurant manager - takes orders (requests), routes them to the kitchen (functions), and delivers results (responses).

### What is REST API?
A way for programs to communicate using HTTP requests (GET, POST, PUT, DELETE).

**Analogy:** Like ordering food - you POST your order, the restaurant processes it, and responds with your meal.

### What is JSON?
A text format for sending data (like a letter format for computers).

```json
{
  "emotion": "happy",
  "confidence": 0.85,
  "name": "John"
}
```

### What is a Neural Network?
A computer program that learns patterns from examples (like learning to recognize faces).

**Analogy:** Like a student studying 10,000 face photos to learn what emotions look like.

### What is PyTorch?
A Python library for machine learning and AI models.

**Analogy:** Like a toolbox for building intelligent machines.

### What is OpenCV?
A library for reading and manipulating images and videos.

**Analogy:** Like a photo editor that can read images, find faces, and extract information.

---

This guide covers the complete flow of the Confidence Analyzer project from beginning to end. Use this as a reference to understand how the project works!
