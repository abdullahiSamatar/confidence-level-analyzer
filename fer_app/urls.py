"""
URL configuration for fer_app
"""
from django.urls import path
from . import views

urlpatterns = [
    # Main interfaces
    path('', views.index, name='index'),
    path('app/', views.app_view, name='app'),
    path('live/', views.live_feed_view, name='live_feed'),
    
    # Health check
    path('health', views.health_check, name='health'),
    
    # Analysis endpoints
    path('api/analyze/image', views.analyze_image, name='analyze_image'),
    path('api/analyze/video', views.analyze_video, name='analyze_video'),
    path('api/analyze/frame', views.analyze_frame, name='analyze_frame'),
    
    # Live feed endpoints
    path('api/live/save', views.save_live_session, name='save_live_session'),
    
    # Retrieve analyses
    path('api/analysis/<int:analysis_id>', views.get_analysis, name='get_analysis'),
    path('api/analyses', views.list_analyses, name='list_analyses'),
    path('api/candidate/<str:candidate_name>', views.get_candidate_analyses, name='get_candidate_analyses'),
]
