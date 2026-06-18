"""
Utility functions for FER Confidence Analysis
"""
import os
from django.core.exceptions import ValidationError
from .constants import (
    MAX_IMAGE_SIZE, 
    MAX_VIDEO_SIZE,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS
)


def validate_image_file(file):
    """
    Validate uploaded image file
    
    Args:
        file: Django UploadedFile object
        
    Raises:
        ValidationError: If file is invalid
    """
    # Check file size
    if file.size > MAX_IMAGE_SIZE:
        raise ValidationError(
            f'Image file too large. Maximum size is {MAX_IMAGE_SIZE / (1024 * 1024):.0f}MB. '
            f'Your file is {file.size / (1024 * 1024):.2f}MB.'
        )
    
    # Check file extension
    ext = os.path.splitext(file.name)[1].lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationError(
            f'Invalid image format. Allowed formats: {", ".join(ALLOWED_IMAGE_EXTENSIONS)}'
        )
    
    return True


def validate_video_file(file):
    """
    Validate uploaded video file
    
    Args:
        file: Django UploadedFile object
        
    Raises:
        ValidationError: If file is invalid
    """
    # Check file size
    if file.size > MAX_VIDEO_SIZE:
        raise ValidationError(
            f'Video file too large. Maximum size is {MAX_VIDEO_SIZE / (1024 * 1024):.0f}MB. '
            f'Your file is {file.size / (1024 * 1024):.2f}MB.'
        )
    
    # Check file extension
    ext = os.path.splitext(file.name)[1].lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValidationError(
            f'Invalid video format. Allowed formats: {", ".join(ALLOWED_VIDEO_EXTENSIONS)}'
        )
    
    return True


def validate_sample_rate(sample_rate_str, default=30):
    """
    Validate and convert sample rate parameter
    
    Args:
        sample_rate_str: String value of sample rate
        default: Default value if conversion fails
        
    Returns:
        int: Validated sample rate
    """
    from .constants import MIN_SAMPLE_RATE, MAX_SAMPLE_RATE
    
    try:
        sample_rate = int(sample_rate_str)
        if sample_rate < MIN_SAMPLE_RATE:
            return MIN_SAMPLE_RATE
        if sample_rate > MAX_SAMPLE_RATE:
            return MAX_SAMPLE_RATE
        return sample_rate
    except (ValueError, TypeError):
        return default


def get_file_extension(filename):
    """Get lowercase file extension"""
    return os.path.splitext(filename)[1].lower()


def is_image_file(filename):
    """Check if filename has an image extension"""
    return get_file_extension(filename) in ALLOWED_IMAGE_EXTENSIONS


def is_video_file(filename):
    """Check if filename has a video extension"""
    return get_file_extension(filename) in ALLOWED_VIDEO_EXTENSIONS
