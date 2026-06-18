"""
API URL configuration for FER app
"""
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView, TokenVerifyView
from .api_views import UserViewSet, AnalysisViewSet, analyze_image_api, analyze_video_api, save_live_session
from .emotion_api import (
    recognize_emotion_from_image,
    recognize_emotion_from_base64,
    emotion_classes,
    model_info
)
from .auth_views import (
    register_init,
    register_verify,
    resend_otp,
    login_view,
    logout_view,
    current_user,
)

# Create router for viewsets
router = DefaultRouter()
router.register(r'users', UserViewSet, basename='user')
router.register(r'analyses', AnalysisViewSet, basename='analysis')

urlpatterns = [
    # ── Authentication ──────────────────────────────────────
    path('auth/register/', register_init, name='register_init'),
    path('auth/verify-otp/', register_verify, name='register_verify'),
    path('auth/resend-otp/', resend_otp, name='resend_otp'),
    path('auth/login/', login_view, name='login'),
    path('auth/logout/', logout_view, name='logout'),
    path('auth/me/', current_user, name='current_user'),

    # JWT token refresh / verify (still available for mobile clients)
    path('auth/token/refresh/', TokenRefreshView.as_view(), name='token_refresh'),
    path('auth/token/verify/', TokenVerifyView.as_view(), name='token_verify'),

    # ── Analysis endpoints ───────────────────────────────────
    path('analyze/image/', analyze_image_api, name='analyze_image_api'),
    path('analyze/video/', analyze_video_api, name='analyze_video_api'),
    path('analyze/live-session/', save_live_session, name='save_live_session'),

    # ── Emotion Recognition endpoints ────────────────────────
    path('emotion/recognize/', recognize_emotion_from_image, name='recognize_emotion_from_image'),
    path('emotion/recognize-base64/', recognize_emotion_from_base64, name='recognize_emotion_from_base64'),
    path('emotion/classes/', emotion_classes, name='emotion_classes'),
    path('emotion/model-info/', model_info, name='model_info'),

    # Router URLs (CRUD)
    path('', include(router.urls)),
]

