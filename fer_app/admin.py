from django.contrib import admin
from .models import Analysis


class AnalysisAdmin(admin.ModelAdmin):
    """Admin interface for Analysis model"""
    list_display = ['id', 'candidate_name', 'analysis_type', 'emotion', 
                    'confidence_level', 'confidence_score', 'timestamp']
    list_filter = ['analysis_type', 'emotion', 'confidence_level', 'timestamp']
    search_fields = ['candidate_name', 'emotion']
    readonly_fields = ['timestamp']
    ordering = ['-timestamp']


admin.site.register(Analysis, AnalysisAdmin)
