from django.apps import AppConfig


class FerAppConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'fer_app'
    verbose_name = 'FER Confidence Analysis'
    fer_model = None
    emotion_model = None

    def ready(self):
        """App ready - models will be loaded on first use (lazy loading)"""
        pass

    def get_fer_model(self):
        """Lazy load the fine-tuned DeiT emotion model (used for all image/video analysis)"""
        if self.fer_model is None:
            from .ml.emotion_inference import EmotionRecognitionModel
            print("⏳ Loading fine-tuned DeiT emotion model (checkpoints_finetuned/best_emotion_model.pth)...")
            try:
                self.fer_model = EmotionRecognitionModel()
                print("✓ Fine-tuned DeiT emotion model loaded successfully")
            except Exception as e:
                print(f"✗ DeiT model load failed: {e}")
                self.fer_model = None
        return self.fer_model

    def get_emotion_model(self):
        """Lazy load the fine-tuned DeiT emotion model only when needed"""
        if self.emotion_model is None:
            from .ml.emotion_inference import EmotionRecognitionModel
            print("⏳ Loading fine-tuned DeiT emotion model (checkpoints_finetuned/best_emotion_model.pth)...")
            try:
                self.emotion_model = EmotionRecognitionModel()
                print("✓ Fine-tuned DeiT emotion model loaded successfully")
            except FileNotFoundError as e:
                print(f"✗ Fine-tuned model not found: {e}")
                self.emotion_model = None
            except Exception as e:
                print(f"⚠ DeiT model initialization warning: {e}")
                self.emotion_model = None
        return self.emotion_model
