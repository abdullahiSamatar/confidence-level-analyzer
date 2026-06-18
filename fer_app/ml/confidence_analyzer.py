"""
Confidence Analyzer Module
Maps facial expressions to confidence levels
"""
from ..constants import (
    EMOTION_LABELS,
    EMOTION_TO_CONFIDENCE,
    CONFIDENCE_THRESHOLDS,
    CONFIDENCE_DESCRIPTIONS
)


class ConfidenceAnalyzer:
    """Analyzes confidence levels based on facial expressions"""
    
    @staticmethod
    def _get_level(confidence_score):
        """Convert confidence score to categorical level."""
        if confidence_score >= CONFIDENCE_THRESHOLDS['high']:
            return "High"
        if confidence_score >= CONFIDENCE_THRESHOLDS['moderate']:
            return "Moderate"
        if confidence_score >= CONFIDENCE_THRESHOLDS['low']:
            return "Low"
        return "Very Low"

    @staticmethod
    def _weighted_confidence(predictions):
        """
        Compute probability-weighted confidence score from a full emotion distribution.
        """
        weighted_confidence = 0.0
        total_probability = 0.0

        for idx, prob in enumerate(predictions):
            prob = float(prob)
            emotion = EMOTION_LABELS[idx]
            weighted_confidence += EMOTION_TO_CONFIDENCE[emotion] * prob
            total_probability += prob

        if total_probability <= 0:
            return 0.0

        return weighted_confidence / total_probability

    @staticmethod
    def get_confidence_level(emotion_index, probability, emotion_distribution=None):
        """
        Calculate confidence level based on emotion and its probability
        
        Args:
            emotion_index: Index of the predicted emotion (0-6)
            probability: Probability of the prediction (0-1)
            emotion_distribution: Optional full emotion probability distribution [7 values]
             
        Returns:
            dict: Confidence analysis with score, level, and description
        """
        emotion = EMOTION_LABELS[emotion_index]

        if emotion_distribution is not None:
            confidence_score = ConfidenceAnalyzer._weighted_confidence(emotion_distribution)
        else:
            confidence_score = EMOTION_TO_CONFIDENCE[emotion] * float(probability)

        level = ConfidenceAnalyzer._get_level(confidence_score)
        # Generate dynamic description by inserting emotion name
        description = CONFIDENCE_DESCRIPTIONS[level].format(emotion=emotion)
        
        return {
            'emotion': emotion,
            'emotion_probability': float(probability),
            'confidence_score': round(confidence_score, 4),
            'confidence_level': level,
            'description': description
        }
    
    @staticmethod
    def analyze_emotion_distribution(predictions):
        """
        Analyze overall confidence from emotion distribution
        
        Args:
            predictions: Array of emotion probabilities [7 values]
            
        Returns:
            dict: Overall confidence analysis
        """
        emotion_breakdown = {}
        
        for idx, prob in enumerate(predictions):
            emotion = EMOTION_LABELS[idx]
            emotion_breakdown[emotion] = float(prob)
        weighted_confidence = ConfidenceAnalyzer._weighted_confidence(predictions)
        level = ConfidenceAnalyzer._get_level(weighted_confidence)
        
        return {
            'overall_confidence_score': round(weighted_confidence, 4),
            'confidence_level': level,
            'emotion_distribution': emotion_breakdown
        }
