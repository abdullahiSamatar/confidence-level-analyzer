"""
Authentication Views - Register (OTP via email), Login, Logout
"""
import logging
from datetime import timedelta

from django.contrib.auth.models import User
from django.contrib.auth import authenticate
from django.contrib.auth.hashers import make_password
from django.utils import timezone
from django.core.mail import send_mail
from django.conf import settings

from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework import status
from rest_framework_simplejwt.tokens import RefreshToken

from .models import OTPVerification
from .serializers import RegisterInitSerializer, OTPVerifySerializer, LoginSerializer

logger = logging.getLogger(__name__)

OTP_EXPIRY_MINUTES = 10
MAX_OTP_ATTEMPTS   = 5


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _get_otp_type(identifier):
    return 'email' if '@' in identifier else 'phone'


def _mask_identifier(identifier, otp_type):
    if otp_type == 'email':
        name, domain = identifier.split('@', 1)
        masked = name[:2] + '*' * max(len(name) - 2, 1)
        return f"{masked}@{domain}"
    return identifier[:3] + '*' * max(len(identifier) - 5, 1) + identifier[-2:]


def _send_otp_email(email, otp_code):
    """
    Send OTP via Gmail SMTP.
    Falls back to printing in the server terminal when not configured.
    Returns True = delivered to inbox, False = printed to terminal.
    """
    smtp_ready = bool(getattr(settings, 'EMAIL_HOST_USER', '').strip())
    if smtp_ready:
        try:
            send_mail(
                subject='Your Verification Code - FER Analysis',
                message=(
                    f"Your verification code is: {otp_code}\n\n"
                    f"This code expires in {OTP_EXPIRY_MINUTES} minutes.\n"
                    f"Do not share this code with anyone."
                ),
                from_email=settings.DEFAULT_FROM_EMAIL,
                recipient_list=[email],
                fail_silently=False,
            )
            logger.info(f"OTP email delivered to {email}")
            return True
        except Exception as exc:
            logger.error(f"SMTP error for {email}: {exc}")

    # Terminal fallback
    print("\n" + "=" * 60)
    print("  OTP CODE  (email not configured - development only)")
    print(f"  Recipient : {email}")
    print(f"  Code      : {otp_code}")
    print("=" * 60 + "\n")
    return False


# ------------------------------------------------------------------
# STEP 1 - Collect details, generate and send OTP
# ------------------------------------------------------------------

@api_view(['POST'])
@permission_classes([AllowAny])
def register_init(request):
    """
    POST /api/v1/auth/register/
    Body: { username, identifier, password, confirm_password, first_name, last_name }
    identifier = email address OR phone number
    """
    serializer = RegisterInitSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {'success': False, 'errors': serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )

    data       = serializer.validated_data
    identifier = data['identifier']
    otp_type   = _get_otp_type(identifier)

    OTPVerification.objects.filter(identifier=identifier, is_verified=False).delete()

    otp_record = OTPVerification(
        identifier=identifier,
        otp_type=otp_type,
        username=data['username'],
        password_hash=make_password(data['password']),
        first_name=data.get('first_name', ''),
        last_name=data.get('last_name', ''),
        expires_at=timezone.now() + timedelta(minutes=OTP_EXPIRY_MINUTES),
    )
    otp_record.generate_otp()
    otp_record.save()

    if otp_type == 'email':
        via_real = _send_otp_email(identifier, otp_record.otp_code)
        masked   = _mask_identifier(identifier, otp_type)
        if via_real:
            msg = (
                f"A 6-digit code has been sent to {masked}. "
                f"Check your inbox (and spam folder). "
                f"It expires in {OTP_EXPIRY_MINUTES} minutes."
            )
        else:
            msg = (
                "Email not configured - OTP printed in server terminal. "
                "Enter it below to continue."
            )
    else:
        print("\n" + "=" * 60)
        print("  OTP CODE  (phone OTP not configured - dev only)")
        print(f"  Recipient : {identifier}")
        print(f"  Code      : {otp_record.otp_code}")
        print("=" * 60 + "\n")
        msg = (
            "Phone OTP not configured - OTP printed in server terminal. "
            "Enter it below to continue."
        )

    return Response(
        {'success': True, 'message': msg, 'identifier': identifier, 'otp_type': otp_type},
        status=status.HTTP_200_OK,
    )


# ------------------------------------------------------------------
# STEP 2 - Verify OTP, create account, issue JWT
# ------------------------------------------------------------------

@api_view(['POST'])
@permission_classes([AllowAny])
def register_verify(request):
    """POST /api/v1/auth/verify-otp/   Body: { identifier, otp_code }"""
    serializer = OTPVerifySerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {'success': False, 'errors': serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )

    identifier = serializer.validated_data['identifier']
    otp_code   = serializer.validated_data['otp_code']

    try:
        otp_record = OTPVerification.objects.filter(
            identifier=identifier, is_verified=False
        ).latest('created_at')
    except OTPVerification.DoesNotExist:
        return Response(
            {'success': False, 'error': 'No pending verification found. Please register again.'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    if otp_record.is_expired():
        otp_record.delete()
        return Response(
            {'success': False, 'error': 'Verification code expired. Please register again.'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    if otp_record.attempts >= MAX_OTP_ATTEMPTS:
        otp_record.delete()
        return Response(
            {'success': False, 'error': 'Too many incorrect attempts. Please register again.'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    if otp_record.otp_code != otp_code:
        otp_record.attempts += 1
        otp_record.save()
        remaining = MAX_OTP_ATTEMPTS - otp_record.attempts
        return Response(
            {'success': False, 'error': f'Incorrect code. {remaining} attempt(s) remaining.'},
            status=status.HTTP_400_BAD_REQUEST,
        )    # Correct OTP - create the user
    try:
        email = identifier if otp_record.otp_type == 'email' else ''
        user  = User.objects.create(
            username=otp_record.username,
            email=email,
            password=otp_record.password_hash,
            first_name=otp_record.first_name,
            last_name=otp_record.last_name,
            is_active=True,
        )
        otp_record.is_verified = True
        otp_record.save()

        # Do NOT issue JWT here — user must log in manually
        return Response(
            {
                'success': True,
                'message': f"Account created! Please log in with your credentials.",
                'username': user.username,
            },
            status=status.HTTP_201_CREATED,
        )
    except Exception as exc:
        logger.error(f"User creation failed: {exc}")
        return Response(
            {'success': False, 'error': 'Account creation failed. Please try again.'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


# ------------------------------------------------------------------
# STEP 2b - Resend OTP
# ------------------------------------------------------------------

@api_view(['POST'])
@permission_classes([AllowAny])
def resend_otp(request):
    """POST /api/v1/auth/resend-otp/   Body: { identifier }"""
    identifier = request.data.get('identifier', '').strip()
    if not identifier:
        return Response(
            {'success': False, 'error': 'Identifier is required.'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    try:
        otp_record = OTPVerification.objects.filter(
            identifier=identifier, is_verified=False
        ).latest('created_at')
    except OTPVerification.DoesNotExist:
        return Response(
            {'success': False, 'error': 'No pending registration found. Please register again.'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    otp_record.generate_otp()
    otp_record.attempts   = 0
    otp_record.expires_at = timezone.now() + timedelta(minutes=OTP_EXPIRY_MINUTES)
    otp_record.save()

    if otp_record.otp_type == 'email':
        via_real = _send_otp_email(identifier, otp_record.otp_code)
        masked   = _mask_identifier(identifier, 'email')
        msg = (
            f"New code sent to {masked}." if via_real
            else "New code printed to server terminal (email not configured)."
        )
    else:
        print("\n" + "=" * 60)
        print(f"  RESENT OTP : {identifier}   Code: {otp_record.otp_code}")
        print("=" * 60 + "\n")
        msg = "New code printed to server terminal (phone OTP not configured)."

    return Response({'success': True, 'message': msg})


# ------------------------------------------------------------------
# LOGIN - only registered users with valid credentials
# ------------------------------------------------------------------

@api_view(['POST'])
@permission_classes([AllowAny])
def login_view(request):
    """
    POST /api/v1/auth/login/
    Body: { username, password }  -- username can also be an email address
    """
    serializer = LoginSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(
            {'success': False, 'errors': serializer.errors},
            status=status.HTTP_400_BAD_REQUEST,
        )

    username_or_email = serializer.validated_data['username'].strip()
    password          = serializer.validated_data['password']

    user = None
    if '@' in username_or_email:
        try:
            user_obj = User.objects.get(email=username_or_email)
            user = authenticate(request, username=user_obj.username, password=password)
        except User.DoesNotExist:
            pass
    else:
        user = authenticate(request, username=username_or_email, password=password)

    if user is None:
        return Response(
            {'success': False, 'error': 'Invalid username/email or password.'},
            status=status.HTTP_401_UNAUTHORIZED,
        )

    if not user.is_active:
        return Response(
            {'success': False, 'error': 'This account has been disabled.'},
            status=status.HTTP_403_FORBIDDEN,
        )

    refresh = RefreshToken.for_user(user)
    return Response({
        'success': True,
        'message': f"Welcome back, {user.first_name or user.username}!",
        'user': {
            'id': user.id, 'username': user.username, 'email': user.email,
            'first_name': user.first_name, 'last_name': user.last_name,
        },
        'tokens': {'access': str(refresh.access_token), 'refresh': str(refresh)},
    })


# ------------------------------------------------------------------
# LOGOUT
# ------------------------------------------------------------------

@api_view(['POST'])
@permission_classes([IsAuthenticated])
def logout_view(request):
    """POST /api/v1/auth/logout/  -- blacklists the refresh token"""
    try:
        token = request.data.get('refresh')
        if token:
            RefreshToken(token).blacklist()
        return Response({'success': True, 'message': 'Logged out successfully.'})
    except Exception:
        return Response({'success': True, 'message': 'Logged out.'})


# ------------------------------------------------------------------
# CURRENT USER
# ------------------------------------------------------------------

@api_view(['GET'])
@permission_classes([IsAuthenticated])
def current_user(request):
    """GET /api/v1/auth/me/"""
    u = request.user
    return Response({
        'id': u.id, 'username': u.username, 'email': u.email,
        'first_name': u.first_name, 'last_name': u.last_name,
    })
