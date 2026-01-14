#!/usr/bin/env python3


import cv2
import numpy as np
import pickle
import os
import sys

# Import our ML classifier
sys.path.append('.')
from ml_detector import ParkingClassifier

class MLParkingDetector:
    def __init__(self, video_or_image_path, model_path='parking_rf_model.pth', model_type='rf'):
        self.video_or_image_path = video_or_image_path
        self.model_path = model_path
        self.parking_spots = []
        self.drawing = False
        self.current_rect = []
        
        # Load trained ML model
        print(f"Loading {model_type.upper()} model from {model_path}...")
        self.classifier = ParkingClassifier(model_type=model_type)
        self.classifier.load_model(model_path)
        print("Model loaded successfully!")
        
    def load_spots(self, spots_file='parking_spots.pkl'):
        """Load parking spot coordinates from file"""
        if os.path.exists(spots_file):
            with open(spots_file, 'rb') as f:
                self.parking_spots = pickle.load(f)
            print(f"Loaded {len(self.parking_spots)} parking spots")
            return True
        return False
    
    def save_spots(self, spots_file='parking_spots.pkl'):
        """Save parking spot coordinates to file"""
        with open(spots_file, 'wb') as f:
            pickle.dump(self.parking_spots, f)
        print(f"Saved {len(self.parking_spots)} parking spots")
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for drawing parking spots"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.current_rect = [(x, y)]
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            if len(self.current_rect) == 1:
                self.current_rect.append((x, y))
                self.parking_spots.append(self.current_rect[:])
                self.current_rect = []
    
    def define_spots(self, frame):
        """Interactive spot definition mode"""
        clone = frame.copy()
        cv2.namedWindow('Define Parking Spots')
        cv2.setMouseCallback('Define Parking Spots', self.mouse_callback)
        
        print("\n=== DEFINE PARKING SPOTS ===")
        print("Instructions:")
        print("- Click and drag to draw rectangles around parking spots")
        print("- Press 's' to save spots")
        print("- Press 'r' to reset all spots")
        print("- Press 'u' to undo last spot")
        print("- Press ENTER to save and continue to detection")
        
        while True:
            frame_display = clone.copy()
            
            # Draw all saved spots
            for spot in self.parking_spots:
                cv2.rectangle(frame_display, spot[0], spot[1], (0, 255, 0), 2)
            
            # Display count
            cv2.putText(frame_display, f"Spots: {len(self.parking_spots)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Define Parking Spots', frame_display)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s'):
                self.save_spots()
            elif key == ord('r'):
                self.parking_spots = []
                print("Reset all spots")
            elif key == ord('u') and self.parking_spots:
                self.parking_spots.pop()
                print(f"Undone. Spots: {len(self.parking_spots)}")
            elif key == 13:  # Enter
                self.save_spots()
                break
        
        cv2.destroyAllWindows()
    
    def detect_parking(self, frame):
        """Run ML-based parking detection on frame"""
        if not self.parking_spots:
            print("No parking spots defined!")
            return frame, 0, 0
        
        display_frame = frame.copy()
        occupied_count = 0
        free_count = 0
        
        # Check each parking spot using ML model
        for spot in self.parking_spots:
            x1, y1 = spot[0]
            x2, y2 = spot[1]
            
            # Extract ROI
            roi = frame[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)]
            
            if roi.size == 0:
                continue
            
            # Use ML model to predict
            prediction, confidence = self.classifier.predict(roi)
            
            # prediction: 1 = occupied, 0 = free
            if prediction == 1:
                color = (0, 0, 255)  # Red for occupied
                occupied_count += 1
            else:
                color = (0, 255, 0)  # Green for free
                free_count += 1
            
            # Draw rectangle
            cv2.rectangle(display_frame, spot[0], spot[1], color, 2)
            
            # Show confidence
            conf_text = f"{confidence:.0%}"
            cv2.putText(display_frame, conf_text, 
                       (spot[0][0], spot[0][1]-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return display_frame, occupied_count, free_count
    
    def run_on_image(self):
        """Process a single image"""
        frame = cv2.imread(self.video_or_image_path)
        if frame is None:
            print(f"Cannot read image: {self.video_or_image_path}")
            return
        
        # Try to load existing spots
        if not self.load_spots():
            print("No saved spots found. Starting spot definition mode...")
            self.define_spots(frame)
        else:
            print("Loaded spots. Press 'd' to redefine or ENTER to continue...")
            response = input().strip().lower()
            if response == 'd':
                self.define_spots(frame)
        
        # Run detection
        if self.parking_spots:
            result, occupied, free = self.detect_parking(frame)
            
            # Add statistics
            total = occupied + free
            occupancy = (occupied / total * 100) if total > 0 else 0
            
            cv2.putText(result, f"Free: {free}", 
                       (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(result, f"Occupied: {occupied}", 
                       (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.putText(result, f"Total: {total}", 
                       (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(result, f"Occupancy: {occupancy:.1f}%", 
                       (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
            
            # Display
            cv2.imshow('ML Parking Detection', result)
            print("\nPress any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            # Save result
            output_path = 'ml_detection_result.jpg'
            cv2.imwrite(output_path, result)
            print(f"Result saved to: {output_path}")
    
    def run_on_video(self):
        """Process video file or webcam"""
        cap = cv2.VideoCapture(self.video_or_image_path)
        
        # Get first frame for spot definition
        ret, first_frame = cap.read()
        if not ret:
            print("Cannot read video")
            return
        
        # Try to load existing spots
        if not self.load_spots():
            print("No saved spots found. Starting spot definition mode...")
            self.define_spots(first_frame)
        else:
            print("Loaded spots. Press 'd' to redefine or ENTER to continue...")
            response = input().strip().lower()
            if response == 'd':
                self.define_spots(first_frame)
        
        # Reset video to beginning
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        print("\n=== PARKING DETECTION MODE ===")
        print("Press 'q' to quit")
        print("Press 'p' to pause")
        
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
                    continue
            
            result, occupied, free = self.detect_parking(frame)
            total = occupied + free
            occupancy = (occupied / total * 100) if total > 0 else 0
            
            # Add statistics
            cv2.putText(result, f"Free: {free}", 
                       (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(result, f"Occupied: {occupied}", 
                       (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.putText(result, f"Total: {total}", 
                       (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(result, f"Occupancy: {occupancy:.1f}%", 
                       (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
            
            cv2.imshow('ML Parking Detection', result)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
        
        cap.release()
        cv2.destroyAllWindows()
    
    def run(self):
        """Main execution flow"""
        # Check if file exists
        if not os.path.exists(self.video_or_image_path):
            print(f"Error: File not found: {self.video_or_image_path}")
            return
        
        # Determine if image or video
        ext = os.path.splitext(self.video_or_image_path)[1].lower()
        
        if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            print("Processing image...")
            self.run_on_image()
        elif ext in ['.mp4', '.avi', '.mov', '.mkv']:
            print("Processing video...")
            self.run_on_video()
        else:
            print(f"Unsupported file type: {ext}")


def main():
    import sys
    
    print("=== ML-Based Parking Detection System ===\n")
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python integrated_detector.py <image_or_video_path> [model_path] [model_type]")
        print("\nExamples:")
        print("  python integrated_detector.py train/parking_lot.jpg")
        print("  python integrated_detector.py test/parking_video.mp4")
        print("  python integrated_detector.py test/image.jpg best_parking_model.pth cnn")
        print("  python integrated_detector.py test/image.jpg parking_rf_model.pth rf")
        return
    
    video_or_image = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'parking_rf_model.pth'
    model_type = sys.argv[3] if len(sys.argv) > 3 else 'rf'
    
    # Auto-detect model type from filename if not specified
    if len(sys.argv) <= 3:
        if 'cnn' in model_path.lower():
            model_type = 'cnn'
        else:
            model_type = 'rf'
    
    detector = MLParkingDetector(video_or_image, model_path, model_type)
    detector.run()


if __name__ == '__main__':
    main()