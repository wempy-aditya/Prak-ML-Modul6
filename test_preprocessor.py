"""
Test script to verify preprocessor loading with compatibility fix
"""
import sys
from pathlib import Path

# Add compatibility fix for _RemainderColsList
try:
    from sklearn.compose._column_transformer import _RemainderColsList
except (ImportError, AttributeError):
    import sklearn.compose._column_transformer as ct
    
    class _RemainderColsList(list):
        """Dummy class for compatibility"""
        pass
    
    ct._RemainderColsList = _RemainderColsList

# Now try to load preprocessor
import joblib
import warnings

warnings.filterwarnings('ignore')

preprocessor_path = Path('src/demo/models/tabular/saved/tabular_preprocessor.pkl')

try:
    preprocessor = joblib.load(preprocessor_path)
    print('[SUCCESS] Preprocessor loaded successfully!')
    print(f'Type: {type(preprocessor)}')
    print(f'Transformers: {preprocessor.transformers}')
except Exception as e:
    print(f'[ERROR] {e}')
