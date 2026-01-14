#!/usr/bin/env python3


import cv2
import numpy as np
import sys

def test_imports():

    print("Testing imports...")
    
    try:
        import cv2
        print("✓ OpenCV installed:", cv2.__version__)
    except ImportError:
        print("✗ OpenCV NOT installed")
        return False
    
    try:
        import numpy as np
        print("✓ NumPy installed:", np.__version__)
    except ImportError:
        print("✗ NumPy NOT installed")
        return False
    
    try:
        from sklearn.ensemble import RandomForestClassifier
        import sklearn
        print("✓ scikit-learn installed:", sklearn.__version__)
    except ImportError:
        print("✗ scikit-learn NOT installed")
        return False
    
    # PyTorch is optional
    try:
        import torch
        print("✓ PyTorch installed:", torch.__version__)
    except ImportError:
        print("⚠ PyTorch NOT installed (optional - only needed for CNN)")
    
    print("\n✓ All required packages are installed!")
    return True


def test_opencv_features():

    print("\nTesting OpenCV features...")
    
    # Create dummy image
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    # Test HOG
    try:
        win_size = (48, 48)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, win_size)
        hog_features = hog.compute(resized)
        
        print(f"✓ HOG extraction works: {len(hog_features)} features")
    except Exception as e:
        print(f"✗ HOG extraction failed: {e}")
        return False
    
    # Test other features
    try:
        edges = cv2.Canny(gray, 50, 150)
        print("✓ Edge detection works")
    except Exception as e:
        print(f"✗ Edge detection failed: {e}")
        return False
    
    print("✓ All OpenCV features working!")
    return True


def test_random_forest():

    print("\nTesting Random Forest...")
    
    try:
        from sklearn.ensemble import RandomForestClassifier
        
        # Create dummy data
        X = np.random.rand(100, 50)
        y = np.random.randint(0, 2, 100)
        
        # Train model
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(X, y)
        
        # Predict
        pred = clf.predict(X[:5])
        
        print(f"✓ Random Forest works! Sample predictions: {pred}")
    except Exception as e:
        print(f"✗ Random Forest failed: {e}")
        return False
    
    return True


def main():
    print("=" * 50)
    print("PARKING DETECTION SYSTEM - ENVIRONMENT TEST")
    print("=" * 50)
    print()
    
    success = True
    
    # Test imports
    if not test_imports():
        success = False
        print("\n❌ Some packages are missing!")
        print("Run: pip install opencv-python numpy scikit-learn")
        return
    
    # Test OpenCV features
    if not test_opencv_features():
        success = False
    
    # Test Random Forest
    if not test_random_forest():
        success = False
    
    print("\n" + "=" * 50)
    if success:
        print("✓ ALL TESTS PASSED!")
        print("=" * 50)
        print("\nYou're ready to go! Next steps:")
        print("1. python prepare_data.py --interactive train/<image>.jpg")
        print("2. python ml_detector.py --train prepared_data --model rf")
        print("3. Start detecting parking spots!")
    else:
        print("❌ SOME TESTS FAILED")
        print("=" * 50)
        print("\nPlease fix the errors above before continuing.")


if __name__ == '__main__':
    main()