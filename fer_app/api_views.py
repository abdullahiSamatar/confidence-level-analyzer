"""
API Views for FER Confidence Analysis using Django REST Framework
"""
from rest_framework import viewsets, status, permissions
from rest_framework.decorators import action, api_view, permission_classes
from rest_framework.response import Response
from rest_framework.permissions import AllowAny, IsAuthenticated
from django.contrib.auth.models import User
from django.db.models import Q, Count
from django.core.exceptions import ValidationError
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from django.utils import timezone
import cv2
import numpy as np
import os
import json
from datetime import datetime
import logging
from django.conf import settings
from django.apps import apps

from .models import Analysis
from .serializers import (
    UserSerializer, 
    AnalysisSerializer, 
    AnalysisCreateSerializer,
    AnalysisListSerializer
)
from .ml.confidence_analyzer import ConfidenceAnalyzer
from .utils import validate_image_file, validate_video_file, validate_sample_rate

logger = logging.getLogger(__name__)


def get_fer_model():
    """Get the FER model from app config (lazy loaded)"""
    fer_config = apps.get_app_config('fer_app')
    return fer_config.get_fer_model()


analyzer = ConfidenceAnalyzer()


def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    import numpy as np
    if isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class UserViewSet(viewsets.ModelViewSet):
    """
    API endpoint for user management
    
    list: Get all users (admin only)
    retrieve: Get a specific user
    create: Register a new user (public)
    update: Update user details
    destroy: Delete user
    """
    queryset = User.objects.all()
    serializer_class = UserSerializer
    
    def get_permissions(self):
        """Allow registration without authentication"""
        if self.action == 'create':
            return [AllowAny()]
        return [IsAuthenticated()]


class AnalysisViewSet(viewsets.ModelViewSet):
    """
    API endpoint for analysis CRUD operations
    
    list: Get all analyses (paginated)
    retrieve: Get a specific analysis
    create: Create a new analysis
    update: Update an analysis
    partial_update: Partially update an analysis
    destroy: Delete an analysis
    """
    queryset = Analysis.objects.all()
    serializer_class = AnalysisSerializer
    permission_classes = [AllowAny]
    
    def get_serializer_class(self):
        """Use different serializers for different actions"""
        if self.action == 'list':
            return AnalysisListSerializer
        elif self.action == 'create':
            return AnalysisCreateSerializer
        return AnalysisSerializer
    
    def get_queryset(self):
        """Filter queryset based on query parameters"""
        # Get all analyses ordered by timestamp (most recent first)
        queryset = Analysis.objects.all().order_by('-timestamp')
        
        # Filter by candidate name
        candidate = self.request.query_params.get('candidate', None)
        if candidate:
            queryset = queryset.filter(candidate_name__icontains=candidate)
        
        # Filter by analysis type
        analysis_type = self.request.query_params.get('type', None)
        if analysis_type:
            queryset = queryset.filter(analysis_type=analysis_type)
        
        # Filter by confidence level
        confidence = self.request.query_params.get('confidence', None)
        if confidence:
            queryset = queryset.filter(confidence_level=confidence)
        
        # Filter by emotion
        emotion = self.request.query_params.get('emotion', None)
        if emotion:
            queryset = queryset.filter(emotion=emotion)
        
        # Search across multiple fields
        search = self.request.query_params.get('search', None)
        if search:
            queryset = queryset.filter(
                Q(candidate_name__icontains=search) |
                Q(emotion__icontains=search) |
                Q(description__icontains=search)
            )
        
        return queryset
    
    @action(detail=False, methods=['get'])
    def statistics(self, request):
        """Get statistics about analyses"""
        total = Analysis.objects.count()
        by_type = Analysis.objects.values('analysis_type').annotate(
            count=Count('id')
        )
        by_emotion = Analysis.objects.values('emotion').annotate(
            count=Count('id')
        )
        by_confidence = Analysis.objects.values('confidence_level').annotate(
            count=Count('id')
        )
        
        return Response({
            'total_analyses': total,
            'by_type': list(by_type),
            'by_emotion': list(by_emotion),
            'by_confidence': list(by_confidence)
        })
    
    @action(detail=False, methods=['get'])
    def candidate_history(self, request):
        """Get analysis history for a specific candidate"""
        candidate_name = request.query_params.get('name', None)
        if not candidate_name:
            return Response(
                {'error': 'Candidate name is required'},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        analyses = Analysis.objects.filter(
            candidate_name__iexact=candidate_name
        ).order_by('-timestamp')
        
        serializer = AnalysisListSerializer(analyses, many=True)
        return Response({
            'candidate_name': candidate_name,
            'count': analyses.count(),
            'analyses': serializer.data
        })


@api_view(['POST'])
@permission_classes([AllowAny])
def analyze_image_api(request):
    """
    Analyze an uploaded image (API endpoint)
    
    POST /api/v1/analyze/image
    Form data:
        - file: Image file
        - candidate_name: Optional candidate name
    """
    fer_model = get_fer_model()

    if fer_model is None or fer_model.model is None:
        return Response({
            'error': 'Emotion model not initialized. Please check server logs.'
        }, status=status.HTTP_503_SERVICE_UNAVAILABLE)

    if 'file' not in request.FILES:
        return Response({'error': 'No file provided'}, status=status.HTTP_400_BAD_REQUEST)

    file = request.FILES['file']
    candidate_name = request.data.get('candidate_name', 'Unknown')

    try:
        validate_image_file(file)
    except ValidationError as e:
        return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)

    # Save uploaded file
    timestamp = timezone.now().timestamp()
    filename = f"{timestamp}_{file.name}"
    file_path = os.path.join(settings.MEDIA_ROOT, filename)
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    with open(file_path, 'wb+') as destination:
        for chunk in file.chunks():
            destination.write(chunk)

    try:
        # Read and analyze image
        image = cv2.imread(file_path)
        if image is None:
            return Response({'error': 'Invalid image file'}, status=status.HTTP_400_BAD_REQUEST)
        
        predictions = fer_model.predict(image)
        
        if len(predictions) == 0:
            return Response({
                'success': False,
                'message': 'No faces detected in the image',
                'face_count': 0
            })
        
        # Analyze confidence for each face
        results = []
        for pred in predictions:
            confidence_result = analyzer.get_confidence_level(
                pred['emotion_index'],
                pred['emotion_probabilities'][pred['emotion_index']],
                pred['emotion_probabilities']
            )
            confidence_result['face_location'] = pred['face_location']
            results.append(confidence_result)
        
        # Use first face as primary result
        primary_result = results[0]
        
        # Build emotion distribution with emotion names and percentages
        from .constants import EMOTION_LABELS
        emotion_probs = predictions[0]['emotion_probabilities']
        emotion_dist = {}
        for idx, prob in enumerate(emotion_probs):
            emotion = EMOTION_LABELS[idx]
            percentage = float(prob) * 100 if isinstance(prob, (int, float)) else 0
            emotion_dist[emotion] = {
                'count': int(percentage),
                'percentage': round(percentage, 1)
            }
        
        # Save to database (convert numpy types to Python native types)
        analysis = Analysis.objects.create(
            user=request.user if request.user.is_authenticated else None,
            candidate_name=candidate_name,
            analysis_type='image',
            file_path=file_path,
            emotion=primary_result['emotion'],
            emotion_probability=float(primary_result['emotion_probability']),
            confidence_score=float(primary_result['confidence_score']),
            confidence_level=primary_result['confidence_level'],
            description=primary_result['description'],
            emotion_distribution=json.dumps(convert_to_serializable(emotion_dist)),
            face_count=len(predictions)
        )
        
        serializer = AnalysisSerializer(analysis)
        
        return Response({
            'success': True,
            'analysis': serializer.data,
            'face_count': len(predictions),
            'primary_result': convert_to_serializable(primary_result),
            'all_faces': convert_to_serializable(results) if len(results) > 1 else None,
        })
        
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['POST'])
@permission_classes([AllowAny])
def analyze_video_api(request):
    """
    Analyze an uploaded video (API endpoint)
    
    POST /api/v1/analyze/video
    Form data:
        - file: Video file
        - candidate_name: Optional candidate name
        - sample_rate: Analyze every N frames (default: 30)
    """
    fer_model = get_fer_model()

    if fer_model is None or fer_model.model is None:
        return Response({
            'error': 'Emotion model not initialized. Please check server logs.'
        }, status=status.HTTP_503_SERVICE_UNAVAILABLE)

    if 'file' not in request.FILES:
        return Response({'error': 'No file provided'}, status=status.HTTP_400_BAD_REQUEST)

    file = request.FILES['file']
    candidate_name = request.data.get('candidate_name', 'Unknown')

    try:
        validate_video_file(file)
    except ValidationError as e:
        return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)

    # Validate sample rate
    sample_rate = validate_sample_rate(request.data.get('sample_rate'))

    # Save uploaded file
    timestamp = timezone.now().timestamp()
    filename = f"{timestamp}_{file.name}"
    file_path = os.path.join(settings.MEDIA_ROOT, filename)
    
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    
    with open(file_path, 'wb+') as destination:
        for chunk in file.chunks():
            destination.write(chunk)
    
    try:
        # Open video
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return Response({'error': 'Invalid video file'}, status=status.HTTP_400_BAD_REQUEST)
        
        try:
            frame_count = 0
            analyzed_frames = 0
            all_predictions  = []
            frame_emotions   = []   # dominant emotion label per sampled frame
            frame_confidences = []  # per-frame confidence score
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Sample frames
                if frame_count % sample_rate == 0:
                    predictions = fer_model.predict(frame)
                    if len(predictions) > 0:
                        probs = predictions[0]['emotion_probabilities']
                        all_predictions.append(probs)
                        dom_idx    = predictions[0]['emotion_index']
                        frame_conf = analyzer.get_confidence_level(dom_idx, probs[dom_idx], probs)
                        frame_emotions.append(frame_conf['emotion'])
                        frame_confidences.append(frame_conf['confidence_score'])
                        analyzed_frames += 1
                
                frame_count += 1
            
            if len(all_predictions) == 0:
                return Response({
                    'success': False,
                    'message': 'No faces detected in the video',
                    'frames_analyzed': analyzed_frames
                })
            
            # Calculate average emotion distribution
            avg_probs = np.mean(all_predictions, axis=0)
            dominant_emotion_idx = np.argmax(avg_probs)
            
            # Analyze overall confidence
            confidence_result = analyzer.get_confidence_level(
                dominant_emotion_idx,
                avg_probs[dominant_emotion_idx],
                avg_probs
            )
            
            overall_analysis = analyzer.analyze_emotion_distribution(avg_probs)
            
            # Build emotion distribution with counts and percentages (matching live session format)
            from .constants import EMOTION_LABELS
            emotion_dist = {}
            for idx, prob in enumerate(avg_probs):
                emotion = EMOTION_LABELS[idx]
                percentage = float(prob) * 100 if isinstance(prob, (int, float)) else 0
                emotion_dist[emotion] = {
                    'count': int(percentage),
                    'percentage': round(percentage, 1)
                }
            
            # Save to database (convert numpy types to Python native types)
            analysis = Analysis.objects.create(
                user=request.user if request.user.is_authenticated else None,
                candidate_name=candidate_name,
                analysis_type='video',
                file_path=file_path,
                emotion=confidence_result['emotion'],
                emotion_probability=float(confidence_result['emotion_probability']),
                confidence_score=float(confidence_result['confidence_score']),
                confidence_level=confidence_result['confidence_level'],
                description=confidence_result['description'],
                emotion_distribution=json.dumps(convert_to_serializable(emotion_dist)),
                face_count=1
            )
            
            serializer = AnalysisSerializer(analysis)
            
            # Per-frame emotion breakdown
            from collections import Counter
            emotions_counter = Counter(frame_emotions)
            total_ef = len(frame_emotions)
            frame_emotion_breakdown = [
                {
                    'emotion': emo,
                    'count': cnt,
                    'percentage': round(cnt / total_ef * 100, 1)
                }
                for emo, cnt in emotions_counter.most_common()
            ] if total_ef > 0 else []
            overall_avg_confidence = round(
                sum(frame_confidences) / len(frame_confidences), 3
            ) if frame_confidences else 0.0

            return Response({
                'success': True,
                'analysis': serializer.data,
                'total_frames': frame_count,
                'analyzed_frames': analyzed_frames,
                'dominant_emotion': confidence_result['emotion'],
                'confidence_analysis': convert_to_serializable(overall_analysis),
                'detailed_result': convert_to_serializable(confidence_result),
                'frame_emotion_breakdown': frame_emotion_breakdown,
                'overall_avg_confidence': overall_avg_confidence,
            })
        finally:
            cap.release()
        
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['POST'])
@permission_classes([AllowAny])
def save_live_session(request):
    """
    Save a complete live analysis session
    
    POST /api/v1/analyze/live-session
    Body:
    {
      'candidate_name': 'John Doe',
      'session_duration': 120,
      'total_frames': 40,
      'frames': [
        {'emotion': 'happy', 'confidence_score': 0.85},
        {'emotion': 'happy', 'confidence_score': 0.82},
        ...
      ],
      'emotion_breakdown': {
        'happy': {'count': 30, 'percentage': 75.0},
        ...
      },
      'avg_confidence': 0.82
    }
    """
    try:
        candidate_name = request.data.get('candidate_name', 'Unknown')
        frames_data = request.data.get('frames', [])
        session_duration = request.data.get('session_duration', 0)
        total_frames_sent = request.data.get('total_frames', len(frames_data))
        emotion_breakdown_sent = request.data.get('emotion_breakdown', None)
        avg_confidence_sent = request.data.get('avg_confidence', None)
        
        logger.info(f"[Live Session Save] Received: total_frames={total_frames_sent}, frames_count={len(frames_data)}, breakdown={bool(emotion_breakdown_sent)}")
        
        if not frames_data and total_frames_sent == 0:
            return Response({
                'success': False,
                'message': 'No frame data provided'
            }, status=status.HTTP_400_BAD_REQUEST)
        
        # Calculate statistics
        from collections import Counter
        emotions_list = [f['emotion'] for f in frames_data]
        emotions_counter = Counter(emotions_list)
        
        # Average confidence
        confidences = [f['confidence_score'] for f in frames_data]
        if avg_confidence_sent is not None:
            avg_confidence = float(avg_confidence_sent)
        else:
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        # Dominant emotion
        dominant_emotion = emotions_counter.most_common(1)[0][0] if emotions_counter else 'unknown'
        
        # Emotion distribution - use sent breakdown if available, otherwise calculate
        if emotion_breakdown_sent:
            emotion_dist = emotion_breakdown_sent
        else:
            total_frames = len(frames_data) if len(frames_data) > 0 else total_frames_sent
            emotion_dist = {}
            if total_frames > 0:
                for emotion, count in emotions_counter.items():
                    emotion_dist[emotion] = {
                        'count': count,
                        'percentage': round((count / total_frames) * 100, 1)
                    }
        
        # Get confidence level
        confidence_level = analyzer._get_level(avg_confidence)
        
        # Generate description
        from .constants import CONFIDENCE_DESCRIPTIONS
        description = CONFIDENCE_DESCRIPTIONS[confidence_level].format(emotion=dominant_emotion)
        total_frames_display = total_frames_sent if total_frames_sent > 0 else len(frames_data)
        description = f'Live session: {total_frames_display} frames analyzed. Duration: {session_duration}s. {description}'
        
        # Save to database
        analysis = Analysis.objects.create(
            user=request.user if request.user.is_authenticated else None,
            candidate_name=candidate_name,
            analysis_type='live',
            emotion=dominant_emotion,
            emotion_probability=float(max([f['confidence_score'] for f in frames_data]) if frames_data else avg_confidence),
            confidence_score=float(round(avg_confidence, 4)),
            confidence_level=confidence_level,
            description=description,
            emotion_distribution=json.dumps(emotion_dist),
            file_path=None,
            face_count=total_frames_sent if total_frames_sent > 0 else len(frames_data)
        )
        
        logger.info(f"[Live Session Save] Saved analysis with ID={analysis.id}, face_count={analysis.face_count}, emotion_dist keys={list(emotion_dist.keys())}")
        
        serializer = AnalysisSerializer(analysis)
        
        return Response({
            'success': True,
            'session_id': analysis.id,
            'analysis': serializer.data,
            'statistics': {
                'session_duration': session_duration,
                'total_frames': total_frames_sent if total_frames_sent > 0 else len(frames_data),
                'average_confidence': round(avg_confidence, 4),
                'confidence_level': confidence_level,
                'dominant_emotion': dominant_emotion,
                'emotion_distribution': emotion_dist
            }
        })
        
    except Exception as e:
        logger.error(f"Error saving live session: {str(e)}", exc_info=True)
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
