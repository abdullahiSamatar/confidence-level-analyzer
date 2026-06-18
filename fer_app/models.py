"""
Django models for FER Confidence Analysis
"""
from django.db import models
from django.utils import timezone
from django.contrib.auth.models import User
from .constants import ANALYSIS_TYPES, CONFIDENCE_LEVELS, EMOTION_CHOICES
import random
import string


class Analysis(models.Model):
    """Store analysis results"""
    
    # User who created this analysis
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='analyses', null=True, blank=True)
    
    # Basic information
    candidate_name = models.CharField(max_length=100, db_index=True)
    analysis_type = models.CharField(max_length=20, choices=ANALYSIS_TYPES, db_index=True)
    file_path = models.CharField(max_length=255, null=True, blank=True)
    timestamp = models.DateTimeField(default=timezone.now, db_index=True)
    
    # Results
    emotion = models.CharField(max_length=20, choices=EMOTION_CHOICES, db_index=True)
    emotion_probability = models.FloatField()
    confidence_score = models.FloatField()
    confidence_level = models.CharField(max_length=20, choices=CONFIDENCE_LEVELS, db_index=True)
    description = models.TextField()
    
    # Additional data
    emotion_distribution = models.TextField(null=True, blank=True)  # JSON string
    face_count = models.IntegerField(default=1)
    
    class Meta:
        db_table = 'analyses'
        ordering = ['-timestamp']
        verbose_name = 'Analysis'
        verbose_name_plural = 'Analyses'

    def __str__(self):
        return f"{self.candidate_name} - {self.analysis_type} - {self.timestamp}"


class OTPVerification(models.Model):
    """Stores OTP codes for email/phone verification during registration"""

    OTP_TYPE_EMAIL = 'email'
    OTP_TYPE_PHONE = 'phone'
    OTP_TYPE_CHOICES = [
        (OTP_TYPE_EMAIL, 'Email'),
        (OTP_TYPE_PHONE, 'Phone'),
    ]

    identifier = models.CharField(max_length=255, db_index=True)   # email or phone
    otp_type = models.CharField(max_length=10, choices=OTP_TYPE_CHOICES)
    otp_code = models.CharField(max_length=6)
    username = models.CharField(max_length=150)
    password_hash = models.CharField(max_length=255)               # hashed password stored temporarily
    first_name = models.CharField(max_length=50, blank=True)
    last_name = models.CharField(max_length=50, blank=True)
    is_verified = models.BooleanField(default=False)
    attempts = models.IntegerField(default=0)                      # wrong OTP attempt counter
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()                            # OTP expires after 10 minutes

    class Meta:
        db_table = 'otp_verifications'
        ordering = ['-created_at']

    def is_expired(self):
        return timezone.now() > self.expires_at

    def generate_otp(self):
        self.otp_code = ''.join(random.choices(string.digits, k=6))
        return self.otp_code

    def __str__(self):
        return f"{self.otp_type}:{self.identifier} - {self.otp_code}"
