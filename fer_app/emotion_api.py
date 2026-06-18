"""
Emotion Recognition API Views
Endpoints for the trained DeiT-Base emotion recognition model
"""

from rest_framework.decorators import api_view, permission_classes
from rest_framework.response import Response
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework import status
from django.core.files.storage import default_storage
from django.conf import settings
from django.apps import apps
import cv2
import numpy as np
import os
import json
import logging

logger = logging.getLogger(__name__)


def get_emotion_model():
    """Get the fine-tuned DeiT model from app config (singleton, lazy loaded)"""
    return apps.get_app_config('fer_app').get_emotion_model()


@api_view(['POST'])
@permission_classes([AllowAny])
def recognize_emotion_from_image(request):
    """
    Recognize emotion from an uploaded image
    
    POST /api/v1/emotion/recognize
    
    Form data:
        - file: Image file (JPEG, PNG)
    
    Returns:
        {
            "emotion": "happy",
            "confidence": 0.95,
            "probabilities": {
                "angry": 0.01,
                "disgust": 0.02,
                "fear": 0.01,
                "happy": 0.95,
                "sad": 0.01,
                "surprise": 0.00,
                "neutral": 0.00
            }
        }
    """
    try:
        # Check if file is provided
        if 'file' not in request.FILES:
            return Response(
                {'error': 'No image file provided'},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        file = request.FILES['file']
        
        # Validate file extension
        valid_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        file_ext = os.path.splitext(file.name)[1]
        if file_ext not in valid_extensions:
            return Response(
                {'error': 'Invalid file format. Supported: JPG, PNG'},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Read image file
        image_data = file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return Response(
                {'error': 'Failed to load image'},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Get emotion model and predict
        model = get_emotion_model()
        result = model.predict(image, return_probabilities=True)
        
        return Response({
            'success': True,
            'emotion': result['emotion'],
            'confidence': round(result['confidence'], 4),
            'probabilities': {k: round(v, 4) for k, v in result['probabilities'].items()}
        })
        
    except Exception as e:
        logger.error(f"Emotion recognition error: {str(e)}")
        return Response(
            {'error': f'Processing failed: {str(e)}'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['POST'])
@permission_classes([AllowAny])
def recognize_emotion_from_base64(request):
    """
    Recognize emotion from base64 encoded image
    
    POST /api/v1/emotion/recognize-base64
    
    JSON body:
        {
            "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
        }
    
    Returns:
        {
            "emotion": "happy",
            "confidence": 0.95,
            "probabilities": {...}
        }
    """
    try:
        import base64
        
        # Get base64 image from request
        image_base64 = request.data.get('image', '')
        
        if not image_base64:
            return Response(
                {'error': 'No image data provided'},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Handle data URL format
        if ',' in image_base64:
            image_base64 = image_base64.split(',')[1]
        
        # Decode base64 to image
        image_data = base64.b64decode(image_base64)
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return Response(
                {'error': 'Failed to decode image'},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Get emotion model and predict
        model = get_emotion_model()
        result = model.predict(image, return_probabilities=True)
        
        return Response({
            'success': True,
            'emotion': result['emotion'],
            'confidence': round(result['confidence'], 4),
            'probabilities': {k: round(v, 4) for k, v in result['probabilities'].items()}
        })
        
    except Exception as e:
        logger.error(f"Emotion recognition error: {str(e)}")
        return Response(
            {'error': f'Processing failed: {str(e)}'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
@permission_classes([AllowAny])
def emotion_classes(request):
    """
    Get list of supported emotion classes
    
    GET /api/v1/emotion/classes
    
    Returns:
        {
            "emotions": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        }
    """
    try:
        model = get_emotion_model()
        emotions = list(model.emotion_map.keys())
        
        return Response({
            'emotions': emotions,
            'count': len(emotions)
        })
        
    except Exception as e:
        logger.error(f"Error getting emotion classes: {str(e)}")
        return Response(
            {'error': 'Failed to get emotion classes'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
@permission_classes([AllowAny])
def model_info(request):
    """
    Get information about the emotion recognition model
    
    GET /api/v1/emotion/model-info
    
    Returns:
        {
            "model_name": "DeiT-Base",
            "accuracy": 70.58,
            "emotions": ["angry", "disgust", ...],
            "device": "cuda"
        }
    """
    try:
        model = get_emotion_model()
        
        return Response({
            'model_name': 'DeiT-Base',
            'architecture': 'Vision Transformer',
            'parameters': '86.20M',
            'input_size': 224,
            'emotions': list(model.emotion_map.keys()),
            'device': str(model.device),
            'training_accuracy': 87.34,
            'test_accuracy': 70.58,
            'dataset': 'FER2013'
        })
        
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        return Response(
            {'error': 'Failed to get model info'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
