import pytest
from security.feature_extractor import extract_features
def test_feature_keys(): assert set(extract_features(.2,"trusted",.1,.2,.1))=={"I","G","S","T","C"}
def test_range():
    with pytest.raises(ValueError): extract_features(1.2,"trusted",.1,.2,.1)
