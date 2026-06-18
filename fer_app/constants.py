"""
Constants and shared configuration for FER Confidence Analysis
Single source of truth for emotion labels, confidence mappings, and other constants
"""

# Emotion labels 
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Mapping of emotions to confidence scores (0-1)
EMOTION_TO_CONFIDENCE = {
    'happy': 1.00,      # High confidence — maps emotion probability 1:1 to confidence score
    'surprise': 0.80,   # High-leaning confidence — engaged/alert reaction
    'neutral': 0.50,    # Medium confidence
    'angry': 0.40,      # Low-medium confidence
    'disgust': 0.35,    # Low confidence
    'fear': 0.20,       # Very low confidence
    'sad': 0.10         # Very low confidence 
}

# Confidence level thresholds
CONFIDENCE_THRESHOLDS = {
    'high': 0.70,
    'moderate': 0.50,
    'low': 0.30,
    'very_low': 0.0
}

# Confidence level choices for database
CONFIDENCE_LEVELS = [
    ('Very Low', 'Very Low'),
    ('Low', 'Low'),
    ('Moderate', 'Moderate'),
    ('High', 'High'),
]

# Emotion choices for database
EMOTION_CHOICES = [
    ('angry', 'Angry'),
    ('disgust', 'Disgust'),
    ('fear', 'Fear'),
    ('happy', 'Happy'),
    ('neutral', 'Neutral'),
    ('sad', 'Sad'),
    ('surprise', 'Surprise'),
]

# Analysis type choices
ANALYSIS_TYPES = [
    ('image', 'Image'),
    ('video', 'Video'),
    ('live', 'Live'),
]

# File upload settings
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100MB
ALLOWED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
ALLOWED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']

# Video processing settings
DEFAULT_SAMPLE_RATE = 30
MIN_SAMPLE_RATE = 1
MAX_SAMPLE_RATE = 120

# Confidence level descriptions (with {emotion} placeholder)
CONFIDENCE_DESCRIPTIONS = {
    'High': 'The candidate looks {emotion}, that is why the confidence score is very high.',
    'Moderate': 'The candidate sit hows {emotion} emotion, resulting in moderate confidence levels.',
    'Low': 'The candidate appears {emotion}, indicating lower confidence and some uncertainty.',
    'Very Low': 'The candidate looks {emotion}, showing signs of nervousness or lack of confidence.'
}
