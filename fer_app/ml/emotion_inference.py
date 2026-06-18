"""
Emotion Recognition Inference Module
Uses the trained DeiT-Base model for real-time emotion prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from facenet_pytorch import MTCNN
from PIL import Image
import cv2
import numpy as np
from pathlib import Path
import logging
import timm

logger = logging.getLogger(__name__)

# ── class-prior correction constants ──────────────────────────────────────────
# Two systematic biases need correction:
#
# BIAS 1 — disgust over-prediction (fixed previously):
#   Class-weighted loss (weight ∝ 1/count) gave disgust ~16× the weight of
#   happy during training, expanding the disgust decision region.
#   Fix: multiply softmax by count^0.75 to reverse this scaling.
#
# BIAS 2 — neutral under-prediction on real-world faces (new fix):
#   FER2013 neutral (6198) and sad (6077) have nearly identical counts, so
#   count^0.75 gives a neutral/sad ratio of only 1.015× — effectively no
#   preference.  Real-world neutral portraits (flat expression, slight mouth
#   downturn, eye shadow) produce raw softmax distributions shifted toward
#   sad/angry vs. the low-res FER2013 neutrals the model was trained on.
#   With a 1.015× ratio the correction cannot overcome this domain shift.
#
#   Fix: apply a 1.5× explicit domain-knowledge multiplier to neutral's
#   weight, raising neutral/sad to ~1.52× and neutral/angry to ~1.75×.
#   Derivation: for a real-world neutral face giving raw p(sad)≈35%,
#   neutral needs ≥0.35 × sad_w/neutral_w_new ≈ 23% raw to win — achievable
#   for genuinely neutral expressions.  Strong true-sad/angry predictions
#   (>55% raw) still win after correction.
_FER2013_CLASS_COUNTS = np.array(
    [4953, 547, 5121, 8989, 6077, 4002, 6198], dtype=np.float32
)  # angry, disgust, fear, happy, sad, surprise, neutral
_NEUTRAL_DOMAIN_BOOST = 1.5   # explicit boost for neutral (see BIAS 2 above)
_SQRT_PRIOR_WEIGHTS = _FER2013_CLASS_COUNTS ** 0.75
_SQRT_PRIOR_WEIGHTS[6] *= _NEUTRAL_DOMAIN_BOOST   # index 6 = neutral
_SQRT_PRIOR_WEIGHTS /= _SQRT_PRIOR_WEIGHTS.sum()   # normalise once at import


class EmotionRecognitionModel:
    """Inference wrapper for DeiT-Base emotion recognition model"""

    def __init__(self, checkpoint_path=None, device=None):
        # Default to fer_app/checkpoints_finetuned/best_emotion_model.pth
        if checkpoint_path is None:
            checkpoint_path = Path(__file__).resolve().parent.parent / 'checkpoints_finetuned' / 'best_emotion_model.pth'

        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = Path(checkpoint_path)
        
        # Model configuration
        self.image_size = 224
        self.num_classes = 7
        
        # Load checkpoint
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")
        
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.emotion_map = self.checkpoint.get('emotion_map', {
            'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3,
            'sad': 4, 'surprise': 5, 'neutral': 6
        })
        self.idx_to_emotion = self.checkpoint.get('idx_to_emotion', 
            {v: k for k, v in self.emotion_map.items()})
        
        # Build model
        self.model = self._build_model()
        self.model.load_state_dict(self.checkpoint['model_state_dict'])
        self.model.eval()
        
        # Initialize MTCNN for face detection
        self.mtcnn = MTCNN(
            image_size=self.image_size,
            margin=20,
            keep_all=False,
            post_process=True,
            device=self.device
        )
        
        # Preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info(f"Emotion recognition model loaded from {checkpoint_path}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Emotions: {list(self.emotion_map.keys())}")
    
    def _build_model(self):
        """Build the DeiT-Base model architecture"""
        class EmotionDeiTModel(nn.Module):
            def __init__(self, num_classes=7, dropout=0.3):
                super().__init__()
                self.backbone = timm.create_model(
                    'deit_base_patch16_224',
                    pretrained=False,
                    num_classes=0
                )
                
                with torch.no_grad():
                    dummy_input = torch.randn(1, 3, 224, 224)
                    features = self.backbone(dummy_input)
                    feature_dim = features.shape[1]
                
                self.classifier = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(feature_dim, 512),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(512, num_classes)
                )
            
            def forward(self, x):
                features = self.backbone(x)
                return self.classifier(features)
        
        model = EmotionDeiTModel(num_classes=self.num_classes, dropout=0.3)
        return model.to(self.device)
    
    def _detect_and_align_face(self, image):
        """Detect and align face using MTCNN"""
        try:
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif len(image.shape) == 3 and image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            pil_img = Image.fromarray(image)
            face_tensor = self.mtcnn(pil_img)
            
            if face_tensor is not None:
                face_array = face_tensor.permute(1, 2, 0).cpu().numpy()
                face_array = (face_array * 128 + 127.5).astype(np.uint8)
                return face_array
            else:
                # Fallback: resize to model input size
                return cv2.resize(image, (self.image_size, self.image_size))
        except Exception as e:
            logger.warning(f"Face detection failed: {e}. Using resized image.")
            return cv2.resize(image, (self.image_size, self.image_size))
    
    def predict(self, image_input):
        """
        View-compatible predict — matches the interface expected by analyze_image /
        analyze_video routes.  Returns a list so callers can do:

            predictions = model.predict(frame)
            if len(predictions) > 0:
                probs = predictions[0]['emotion_probabilities']

        Returns
        -------
        list of dicts  [{emotion_index, emotion_probabilities, face_location}]
        Empty list when no face is detected.
        """
        try:
            # Accept both file paths and numpy BGR frames
            if isinstance(image_input, str):
                bgr = cv2.imread(image_input)
                if bgr is None:
                    raise ValueError(f"Failed to load image: {image_input}")
            else:
                bgr = image_input

            # BGR → RGB  (MTCNN and PIL expect RGB)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            # ── face detection: get bounding box ──────────────────────────
            try:
                boxes, _ = self.mtcnn.detect(pil_img)
            except Exception:
                boxes = None

            if boxes is None or len(boxes) == 0:
                return []   # no face found

            # ── aligned face crop for inference ───────────────────────────
            face_tensor = self.mtcnn(pil_img)   # (3, 224, 224) post-processed
            if face_tensor is None:
                return []

            # MTCNN post_process=True gives values in approx [-1, 1];
            # convert back to uint8 so our ImageNet transform can re-normalise.
            face_np = face_tensor.permute(1, 2, 0).cpu().numpy()
            face_np = (face_np * 128 + 127.5).clip(0, 255).astype(np.uint8)
            face_pil = Image.fromarray(face_np)
            face_input = self.transform(face_pil).unsqueeze(0).to(self.device)

            # ── inference ─────────────────────────────────────────────────
            with torch.no_grad():
                outputs = self.model(face_input)
                probs = F.softmax(outputs, dim=1).squeeze(0).cpu().numpy()  # (7,)

            # ── debug: log raw probabilities and top-3 predictions ────────
            emotion_names = [
                self.idx_to_emotion.get(i, str(i)) for i in range(len(probs))
            ]
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Raw softmax probabilities (pre-correction):")
                for i, (name, p) in enumerate(zip(emotion_names, probs)):
                    logger.debug("  [%d] %-10s %.4f", i, name, p)
                top3 = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:3]
                logger.debug(
                    "Top-3 raw: %s",
                    ", ".join(f"{emotion_names[i]}={p:.4f}" for i, p in top3),
                )

            # ── class-prior correction ────────────────────────────────────
            # Root cause of happy→disgust misclassification:
            #   Training used class-weighted loss (weight ∝ 1/class_count).
            #   disgust is the rarest class (547 samples) so it received
            #   weight ≈16× higher than happy (8989 samples).  This biases the
            #   learned decision boundary toward over-predicting disgust on any
            #   image that looks unfamiliar (e.g. real-world color photos vs
            #   the low-res FER2013 training images).
            #
            # Fix: multiply p(class) by √(class_count) then renormalise.
            #   • Reduces disgust probability by ≈2.8×
            #   • Increases happy probability by ≈1.4×
            #   • Leaves angry/fear/neutral/sad/surprise nearly unchanged
            #   • A clear disgust prediction (p>0.60) still wins after correction.
            corrected_probs = probs * _SQRT_PRIOR_WEIGHTS
            corrected_probs = corrected_probs / corrected_probs.sum()

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Corrected probabilities (post-prior):")
                for i, (name, p) in enumerate(zip(emotion_names, corrected_probs)):
                    logger.debug("  [%d] %-10s %.4f", i, name, p)
                top3c = sorted(
                    enumerate(corrected_probs), key=lambda x: x[1], reverse=True
                )[:3]
                logger.debug(
                    "Top-3 corrected: %s",
                    ", ".join(f"{emotion_names[i]}={p:.4f}" for i, p in top3c),
                )

            emotion_index = int(np.argmax(corrected_probs))

            # ── bounding box (clamp to valid pixel coords) ────────────────
            x1, y1, x2, y2 = [max(0, int(v)) for v in boxes[0]]
            face_location = {
                'x': x1, 'y': y1,
                'w': max(1, x2 - x1),
                'h': max(1, y2 - y1),
            }

            return [{
                'emotion_index':         emotion_index,
                'emotion_probabilities': corrected_probs.tolist(),
                'face_location':         face_location,
            }]

        except Exception as e:
            logger.warning(f"DeiT predict() failed: {e}")
            return []

    def predict_single(self, image_input, return_probabilities=False):
        """
        Single-face prediction returning a result dict.
        Used internally by predict_batch().

        Returns
        -------
        dict  {emotion, confidence, emotion_idx, probabilities (optional)}
        """
        results = self.predict(image_input)
        if not results:
            raise ValueError("No face detected in the image.")

        r = results[0]
        emotion_idx = r['emotion_index']
        probs_list  = r['emotion_probabilities']

        result = {
            'emotion':    self.idx_to_emotion[emotion_idx],
            'confidence': float(probs_list[emotion_idx]),
            'emotion_idx': emotion_idx,
        }

        if return_probabilities:
            result['probabilities'] = {
                self.idx_to_emotion[i]: float(p)
                for i, p in enumerate(probs_list)
            }

        return result
    
    def predict_batch(self, image_list, return_probabilities=False):
        """
        Predict emotions for a batch of images
        
        Args:
            image_list: List of image paths or numpy arrays
            return_probabilities: If True, return all emotion probabilities
        
        Returns:
            List of prediction results
        """
        results = []
        for image_input in image_list:
            try:
                result = self.predict_single(image_input, return_probabilities)
                results.append(result)
            except Exception as e:
                logger.error(f"Prediction failed for {image_input}: {e}")
                results.append({'error': str(e)})
        
        return results


# Singleton instance for app-wide use
_model_instance = None

def get_emotion_model():
    """Get or create the emotion recognition model instance"""
    global _model_instance
    if _model_instance is None:
        _model_instance = EmotionRecognitionModel()
    return _model_instance
