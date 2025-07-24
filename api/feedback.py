""
Feedback System for Land Value and Crop Yield Predictions

This module handles collection and storage of user feedback on predictions
for continuous model improvement.
"""

import os
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union

# Define feedback storage directory
FEEDBACK_DIR = Path(__file__).parent.parent / 'data' / 'feedback'
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

# Feedback file paths
LAND_VALUE_FEEDBACK = FEEDBACK_DIR / 'land_value_feedback.csv'
YIELD_FEEDBACK = FEEDBACK_DIR / 'yield_feedback.csv'

# Initialize feedback files if they don't exist
for file_path in [LAND_VALUE_FEEDBACK, YIELD_FEEDBACK]:
    if not file_path.exists():
        with open(file_path, 'w') as f:
            f.write('timestamp,feedback_type,actual_value,user_notes,model_input,model_output\n')

class FeedbackSystem:
    """System for collecting and managing user feedback on predictions."""
    
    @staticmethod
    def save_land_value_feedback(
        actual_value: float,
        feedback_type: str,
        model_input: Dict[str, Any],
        model_output: Dict[str, Any],
        user_notes: str = ''
    ) -> bool:
        """Save feedback for a land value prediction.
        
        Args:
            actual_value: The actual land value (if known)
            feedback_type: Type of feedback ('accurate', 'inaccurate', 'other')
            model_input: The input features sent to the model
            model_output: The model's prediction output
            user_notes: Any additional notes from the user
            
        Returns:
            bool: True if feedback was saved successfully
        """
        try:
            feedback = {
                'timestamp': datetime.now().isoformat(),
                'feedback_type': feedback_type,
                'actual_value': actual_value,
                'user_notes': user_notes,
                'model_input': json.dumps(model_input),
                'model_output': json.dumps(model_output)
            }
            
            # Append to feedback file
            df = pd.DataFrame([feedback])
            df.to_csv(LAND_VALUE_FEEDBACK, mode='a', header=False, index=False)
            
            return True
            
        except Exception as e:
            print(f"Error saving land value feedback: {e}")
            return False
    
    @staticmethod
    def save_yield_feedback(
        actual_yield: float,
        feedback_type: str,
        model_input: Dict[str, Any],
        model_output: Dict[str, Any],
        user_notes: str = ''
    ) -> bool:
        """Save feedback for a crop yield prediction.
        
        Args:
            actual_yield: The actual crop yield (if known)
            feedback_type: Type of feedback ('accurate', 'inaccurate', 'other')
            model_input: The input features sent to the model
            model_output: The model's prediction output
            user_notes: Any additional notes from the user
            
        Returns:
            bool: True if feedback was saved successfully
        """
        try:
            feedback = {
                'timestamp': datetime.now().isoformat(),
                'feedback_type': feedback_type,
                'actual_yield': actual_yield,
                'user_notes': user_notes,
                'model_input': json.dumps(model_input),
                'model_output': json.dumps(model_output)
            }
            
            # Append to feedback file
            df = pd.DataFrame([feedback])
            df.to_csv(YIELD_FEEDBACK, mode='a', header=False, index=False)
            
            return True
            
        except Exception as e:
            print(f"Error saving yield feedback: {e}")
            return False
    
    @staticmethod
    def get_feedback_stats() -> Dict[str, Dict[str, int]]:
        """Get statistics about the feedback received.
        
        Returns:
            Dict containing feedback statistics
        """
        stats = {
            'land_value': {'total': 0, 'accurate': 0, 'inaccurate': 0, 'other': 0},
            'yield': {'total': 0, 'accurate': 0, 'inaccurate': 0, 'other': 0}
        }
        
        try:
            # Process land value feedback
            if LAND_VALUE_FEEDBACK.exists():
                df = pd.read_csv(LAND_VALUE_FEEDBACK)
                stats['land_value']['total'] = len(df)
                if 'feedback_type' in df.columns:
                    feedback_counts = df['feedback_type'].value_counts()
                    stats['land_value'].update({
                        'accurate': int(feedback_counts.get('accurate', 0)),
                        'inaccurate': int(feedback_counts.get('inaccurate', 0)),
                        'other': int(feedback_counts.get('other', 0))
                    })
            
            # Process yield feedback
            if YIELD_FEEDBACK.exists():
                df = pd.read_csv(YIELD_FEEDBACK)
                stats['yield']['total'] = len(df)
                if 'feedback_type' in df.columns:
                    feedback_counts = df['feedback_type'].value_counts()
                    stats['yield'].update({
                        'accurate': int(feedback_counts.get('accurate', 0)),
                        'inaccurate': int(feedback_counts.get('inaccurate', 0)),
                        'other': int(feedback_counts.get('other', 0))
                    })
                    
        except Exception as e:
            print(f"Error getting feedback stats: {e}")
        
        return stats

    @classmethod
    def retrain_models(cls):
        ""
        Trigger model retraining using all available data, including feedback.
        This would be called periodically or when enough new feedback is available.
        """
        # This is a placeholder for the retraining logic
        # In a production system, this would:
        # 1. Load the latest training data
        # 2. Load the feedback data
        # 3. Combine and preprocess the data
        # 4. Retrain the models
        # 5. Deploy the new models
        
        # For now, we'll just log that retraining was triggered
        print("Model retraining triggered. This is a placeholder.")
        
        # In a real implementation, you might want to:
        # - Check if enough new feedback is available
        # - Schedule retraining during off-peak hours
        # - A/B test new models before full deployment
        # - Roll back if model performance degrades
        
        return True
