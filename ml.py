#!/usr/bin/env python3
"""
CNN-Based Parking Spot Classifier
Train a deep learning model on PKLot dataset
"""

import cv2
import numpy as np
import os
import glob
from pathlib import Path
import json

# Try importing deep learning libraries
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    USE_PYTORCH = True
    print("Using PyTorch backend")
except ImportError:
    USE_PYTORCH = False
    print("PyTorch not found, will use classical ML")

# Alternative: scikit-learn for simpler approach
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import pickle as pkl

class ParkingSpotCNN(nn.Module):
    """
    Lightweight CNN for parking spot classification
    Input: 48x48 RGB image of parking spot
    Output: Binary classification (occupied/free)
    """
    def __init__(self):
        super(ParkingSpotCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 2)  # 2 classes: occupied, free
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Conv blocks
        x = self.pool(self.relu(self.conv1(x)))  # 48x48 -> 24x24
        x = self.pool(self.relu(self.conv2(x)))  # 24x24 -> 12x12
        x = self.pool(self.relu(self.conv3(x)))  # 12x12 -> 6x6
        
        # Flatten
        x = x.view(-1, 128 * 6 * 6)
        
        # FC layers
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x


class ParkingDataset(Dataset):
    """Dataset class for parking spot images"""
    
    def __init__(self, data_dir, transform=None, limit=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        
        # Load from organized structure
        # Expecting: data_dir/occupied/*.jpg and data_dir/free/*.jpg
        occupied_dir = os.path.join(data_dir, 'occupied')
        free_dir = os.path.join(data_dir, 'free')
        
        if os.path.exists(occupied_dir):
            occupied_imgs = glob.glob(os.path.join(occupied_dir, '*.jpg'))
            occupied_imgs += glob.glob(os.path.join(occupied_dir, '*.png'))
            for img_path in occupied_imgs[:limit]:
                self.samples.append((img_path, 1))  # 1 = occupied
        
        if os.path.exists(free_dir):
            free_imgs = glob.glob(os.path.join(free_dir, '*.jpg'))
            free_imgs += glob.glob(os.path.join(free_dir, '*.png'))
            for img_path in free_imgs[:limit]:
                self.samples.append((img_path, 0))  # 0 = free
        
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class ParkingClassifier:
    """Main classifier class - supports both CNN and classical ML"""
    
    def __init__(self, model_type='cnn', input_size=(48, 48)):
        self.model_type = model_type
        self.input_size = input_size
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_type == 'cnn' and USE_PYTORCH:
            self.model = ParkingSpotCNN().to(self.device)
            print(f"Using CNN model on {self.device}")
        else:
            print("Using Random Forest classifier")
    
    def extract_features(self, image):
        """Extract features for classical ML"""
        # Resize
        resized = cv2.resize(image, self.input_size)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        features = []
        
        # 1. HOG features using OpenCV
        win_size = (48, 48)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        hog_features = hog.compute(cv2.resize(gray, win_size))
        features.extend(hog_features.flatten())
        
        # 2. Color histogram
        hist_b = cv2.calcHist([resized], [0], None, [32], [0, 256])
        hist_g = cv2.calcHist([resized], [1], None, [32], [0, 256])
        hist_r = cv2.calcHist([resized], [2], None, [32], [0, 256])
        features.extend(hist_b.flatten())
        features.extend(hist_g.flatten())
        features.extend(hist_r.flatten())
        
        # 3. Texture features
        features.append(np.var(gray))
        features.append(np.mean(gray))
        features.append(np.std(gray))
        
        # 4. Edge density
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.count_nonzero(edges) / edges.size)
        
        # 5. LBP-like features (simple texture)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features.append(np.var(laplacian))
        
        return np.array(features)
    
    def train_classical(self, data_dir, test_size=0.2):
        """Train Random Forest or SVM"""
        print("Training classical ML model...")
        
        X = []
        y = []
        
        # Load occupied images
        occupied_dir = os.path.join(data_dir, 'occupied')
        if os.path.exists(occupied_dir):
            occupied_imgs = glob.glob(os.path.join(occupied_dir, '*.jpg'))[:500]
            for img_path in occupied_imgs:
                img = cv2.imread(img_path)
                if img is not None:
                    features = self.extract_features(img)
                    X.append(features)
                    y.append(1)
            print(f"Loaded {len(occupied_imgs)} occupied samples")
        
        # Load free images
        free_dir = os.path.join(data_dir, 'free')
        if os.path.exists(free_dir):
            free_imgs = glob.glob(os.path.join(free_dir, '*.jpg'))[:500]
            for img_path in free_imgs:
                img = cv2.imread(img_path)
                if img is not None:
                    features = self.extract_features(img)
                    X.append(features)
                    y.append(0)
            print(f"Loaded {len(free_imgs)} free samples")
        
        X = np.array(X)
        y = np.array(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Train model
        print("Training Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=100, 
            max_depth=20,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        
        # Evaluate
        train_acc = self.model.score(X_train, y_train)
        test_acc = self.model.score(X_test, y_test)
        
        print(f"Training Accuracy: {train_acc*100:.2f}%")
        print(f"Testing Accuracy: {test_acc*100:.2f}%")
        
        return test_acc
    
    def train_cnn(self, train_dir, val_dir=None, epochs=20, batch_size=32):
        """Train CNN model"""
        if not USE_PYTORCH:
            print("PyTorch not available. Install with: pip install torch torchvision")
            return
        
        print("Training CNN model...")
        
        # Data transforms
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.input_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Create datasets
        train_dataset = ParkingDataset(train_dir, transform=transform, limit=2000)
        
        if val_dir:
            val_dataset = ParkingDataset(val_dir, transform=transform, limit=500)
        else:
            # Split train into train/val
            train_size = int(0.8 * len(train_dataset))
            val_size = len(train_dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                train_dataset, [train_size, val_size]
            )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                 shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                               shuffle=False, num_workers=2)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Training loop
        best_acc = 0.0
        
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            
            train_acc = 100. * correct / total
            
            # Validation
            self.model.eval()
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = self.model(inputs)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
            
            val_acc = 100. * val_correct / val_total
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Loss: {running_loss/len(train_loader):.4f} - "
                  f"Train Acc: {train_acc:.2f}% - "
                  f"Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                self.save_model('best_parking_model.pth')
        
        print(f"\nBest Validation Accuracy: {best_acc:.2f}%")
        return best_acc
    
    def predict(self, image):
        """Predict if parking spot is occupied"""
        if self.model_type == 'cnn' and USE_PYTORCH:
            return self.predict_cnn(image)
        else:
            return self.predict_classical(image)
    
    def predict_classical(self, image):
        """Predict using classical ML"""
        features = self.extract_features(image)
        prediction = self.model.predict([features])[0]
        probability = self.model.predict_proba([features])[0]
        
        return prediction, max(probability)
    
    def predict_cnn(self, image):
        """Predict using CNN"""
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Prepare image
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image
        
        input_tensor = transform(rgb_image).unsqueeze(0).to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            prediction = output.argmax(1).item()
            confidence = probabilities[0][prediction].item()
        
        return prediction, confidence
    
    def save_model(self, path):
        """Save trained model"""
        if self.model_type == 'cnn' and USE_PYTORCH:
            torch.save(self.model.state_dict(), path)
        else:
            with open(path, 'wb') as f:
                pkl.dump(self.model, f)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load trained model"""
        if self.model_type == 'cnn' and USE_PYTORCH:
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            self.model.eval()
        else:
            with open(path, 'rb') as f:
                self.model = pkl.load(f)
        print(f"Model loaded from {path}")


def prepare_dataset(dataset_dir, output_dir='prepared_data'):
    """
    Prepare dataset by cropping individual parking spots
    Requires manual annotation or existing spot coordinates
    """
    print("Dataset preparation:")
    print("1. Use parking_detector.py to manually define spots")
    print("2. Save spots coordinates")
    print("3. Crop individual spots and organize into occupied/free folders")
    print("\nOr use PKLot dataset which already has annotations!")


def main():
    import sys
    
    print("=== CNN Parking Classifier ===\n")
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Train:   python ml_detector.py --train <data_dir> [--model cnn|rf]")
        print("  Predict: python ml_detector.py --predict <model_path> <image_path>")
        print("\nData directory structure:")
        print("  data_dir/")
        print("    ├── occupied/  (images of occupied spots)")
        print("    └── free/      (images of free spots)")
        print("\nExample:")
        print("  python ml_detector.py --train prepared_data --model rf")
        print("  python ml_detector.py --predict model.pth test_spot.jpg")
        return
    
    if sys.argv[1] == '--train':
        data_dir = sys.argv[2]
        model_type = 'rf'  # Default to random forest (no GPU needed)
        
        if '--model' in sys.argv:
            model_idx = sys.argv.index('--model')
            model_type = sys.argv[model_idx + 1]
        
        classifier = ParkingClassifier(model_type=model_type)
        
        if model_type == 'cnn':
            classifier.train_cnn(data_dir, epochs=20)
        else:
            classifier.train_classical(data_dir)
        
        classifier.save_model(f'parking_{model_type}_model.pth')
    
    elif sys.argv[1] == '--predict':
        model_path = sys.argv[2]
        image_path = sys.argv[3]
        
        # Detect model type from extension
        model_type = 'cnn' if USE_PYTORCH else 'rf'
        
        classifier = ParkingClassifier(model_type=model_type)
        classifier.load_model(model_path)
        
        image = cv2.imread(image_path)
        prediction, confidence = classifier.predict(image)
        
        label = "OCCUPIED" if prediction == 1 else "FREE"
        print(f"Prediction: {label} (confidence: {confidence:.2%})")


if __name__ == '__main__':
    main()