"""
Serializers for FER Confidence Analysis
"""
from rest_framework import serializers
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.validators import validate_email
from django.core.exceptions import ValidationError
import re
from .models import Analysis, OTPVerification


def validate_strong_password(password):
    """Enforce strong password rules"""
    errors = []
    if len(password) < 8:
        errors.append("At least 8 characters required.")
    if not re.search(r'[A-Z]', password):
        errors.append("At least one uppercase letter required.")
    if not re.search(r'[a-z]', password):
        errors.append("At least one lowercase letter required.")
    if not re.search(r'\d', password):
        errors.append("At least one number required.")
    if not re.search(r'[@#$%^&*!()_+\-=\[\]{};\'\\:"|,.<>/?]', password):
        errors.append("At least one special character (@#$%^&* etc.) required.")
    if errors:
        raise serializers.ValidationError(errors)
    return password


class RegisterInitSerializer(serializers.Serializer):
    """Step 1 of registration — collect details and send OTP"""
    username = serializers.CharField(max_length=150)
    identifier = serializers.CharField(max_length=255, help_text="Email address or phone number")
    password = serializers.CharField(write_only=True)
    confirm_password = serializers.CharField(write_only=True)
    first_name = serializers.CharField(max_length=50, required=False, allow_blank=True)
    last_name = serializers.CharField(max_length=50, required=False, allow_blank=True)

    def validate_username(self, value):
        if User.objects.filter(username=value).exists():
            raise serializers.ValidationError("This username is already taken.")
        if len(value) < 3:
            raise serializers.ValidationError("Username must be at least 3 characters.")
        if not re.match(r'^[\w.@+-]+$', value):
            raise serializers.ValidationError("Username may only contain letters, numbers, and @/./+/-/_ characters.")
        return value

    def validate_identifier(self, value):
        # Detect if it's email or phone
        if '@' in value:
            try:
                validate_email(value)
            except ValidationError:
                raise serializers.ValidationError("Enter a valid email address.")
            if User.objects.filter(email=value).exists():
                raise serializers.ValidationError("An account with this email already exists.")
        else:
            phone = re.sub(r'\s+', '', value)
            if not re.match(r'^\+?[0-9]{7,15}$', phone):
                raise serializers.ValidationError("Enter a valid phone number (7-15 digits, optionally starting with +).")
        return value

    def validate_password(self, value):
        return validate_strong_password(value)

    def validate(self, data):
        if data['password'] != data['confirm_password']:
            raise serializers.ValidationError({"confirm_password": "Passwords do not match."})
        return data


class OTPVerifySerializer(serializers.Serializer):
    """Step 2 of registration — verify OTP and create account"""
    identifier = serializers.CharField(max_length=255)
    otp_code = serializers.CharField(max_length=6, min_length=6)


class LoginSerializer(serializers.Serializer):
    """Login with username/email + password"""
    username = serializers.CharField(max_length=255, help_text="Username or email address")
    password = serializers.CharField(write_only=True)


class UserSerializer(serializers.ModelSerializer):
    """Serializer for User model"""
    password = serializers.CharField(write_only=True, required=True, style={'input_type': 'password'})

    class Meta:
        model = User
        fields = ['id', 'username', 'email', 'password', 'first_name', 'last_name']
        extra_kwargs = {'password': {'write_only': True}}

    def create(self, validated_data):
        user = User.objects.create_user(
            username=validated_data['username'],
            email=validated_data.get('email', ''),
            password=validated_data['password'],
            first_name=validated_data.get('first_name', ''),
            last_name=validated_data.get('last_name', '')
        )
        return user



class AnalysisSerializer(serializers.ModelSerializer):
    """Serializer for Analysis model"""
    
    class Meta:
        model = Analysis
        fields = [
            'id',
            'candidate_name',
            'analysis_type',
            'file_path',
            'timestamp',
            'emotion',
            'emotion_probability',
            'confidence_score',
            'confidence_level',
            'description',
            'emotion_distribution',
            'face_count'
        ]
        read_only_fields = ['id', 'timestamp']


class AnalysisCreateSerializer(serializers.ModelSerializer):
    """Serializer for creating Analysis"""
    
    class Meta:
        model = Analysis
        fields = [
            'candidate_name',
            'analysis_type',
            'file_path',
            'emotion',
            'emotion_probability',
            'confidence_score',
            'confidence_level',
            'description',
            'emotion_distribution',
            'face_count'
        ]


class AnalysisListSerializer(serializers.ModelSerializer):
    """Lightweight serializer for listing analyses"""
    
    class Meta:
        model = Analysis
        fields = [
            'id',
            'candidate_name',
            'analysis_type',
            'timestamp',
            'emotion',
            'confidence_level',
            'confidence_score',
            'emotion_distribution',
            'face_count'
        ]
