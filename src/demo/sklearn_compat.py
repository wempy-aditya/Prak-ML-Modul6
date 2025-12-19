"""
Sklearn compatibility fixes
This module must be imported before any sklearn usage
"""

import sys

# Fix for _RemainderColsList compatibility issue
class _RemainderColsList(list):
    """Dummy class for compatibility with older sklearn versions"""
    pass

# Apply the patch
try:
    import sklearn.compose._column_transformer as ct
    ct._RemainderColsList = _RemainderColsList
    sys.modules['sklearn.compose._column_transformer']._RemainderColsList = _RemainderColsList
    print("[INFO] Applied sklearn compatibility patch for _RemainderColsList")
except Exception as e:
    print(f"[WARNING] Could not apply sklearn compatibility patch: {e}")
