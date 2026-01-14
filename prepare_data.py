#!/usr/bin/env python3
"""
Data Preparation for ML Training
Extracts individual parking spots from full parking lot images
"""

import cv2
import numpy as np
import os
import glob
import json
from pathlib import Path

class DataPreparator:
    def __init__(self):
        self.spots_data = []
    
    def interactive_spot_selection(self, image_path, output_dir='prepared_data'):
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot read: {image_path}")
            return
        
        clone = image.copy()
        spots = []
        current_rect = []
        drawing = False
        
        os.makedirs(os.path.join(output_dir, 'occupied'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'free'), exist_ok=True)
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal drawing, current_rect
            
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                current_rect = [(x, y)]
            elif event == cv2.EVENT_LBUTTONUP:
                drawing = False
                if len(current_rect) == 1:
                    current_rect.append((x, y))
                    spots.append(current_rect[:])
                    current_rect = []
        
        cv2.namedWindow('Select Spots')
        cv2.setMouseCallback('Select Spots', mouse_callback)
        
        print("\n=== INTERACTIVE SPOT SELECTION ===")
        print("Instructions:")
        print("1. Click and drag to select parking spots")
        print("2. Press 'o' to mark last spot as OCCUPIED and save")
        print("3. Press 'f' to mark last spot as FREE and save")
        print("4. Press 'u' to undo last spot")
        print("5. Press 's' to skip to next image")
        print("6. Press 'q' to quit")
        
        spot_counter = {'occupied': 0, 'free': 0}
        
        while True:
            display = clone.copy()
            
            # Draw all spots
            for i, spot in enumerate(spots):
                cv2.rectangle(display, spot[0], spot[1], (0, 255, 0), 2)
                cv2.putText(display, str(i+1), spot[0], 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
            cv2.putText(display, f"Occupied: {spot_counter['occupied']} | Free: {spot_counter['free']}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(display, f"Current spots: {len(spots)}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            cv2.imshow('Select Spots', display)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('o') and spots:
                # Mark as occupied
                spot = spots[-1]
                x1, y1 = spot[0]
                x2, y2 = spot[1]
                
                crop = image[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)]
                if crop.size > 0:
                    filename = f"occupied_{spot_counter['occupied']:04d}.jpg"
                    cv2.imwrite(os.path.join(output_dir, 'occupied', filename), crop)
                    spot_counter['occupied'] += 1
                    print(f"Saved as OCCUPIED: {filename}")
                spots.pop()
            
            elif key == ord('f') and spots:
                # Mark as free
                spot = spots[-1]
                x1, y1 = spot[0]
                x2, y2 = spot[1]
                
                crop = image[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)]
                if crop.size > 0:
                    filename = f"free_{spot_counter['free']:04d}.jpg"
                    cv2.imwrite(os.path.join(output_dir, 'free', filename), crop)
                    spot_counter['free'] += 1
                    print(f"Saved as FREE: {filename}")
                spots.pop()
            
            elif key == ord('u') and spots:
                spots.pop()
                print("Undone")
            
            elif key == ord('s'):
                print("Skipping to next image...")
                break
            
            elif key == ord('q'):
                print("Quitting...")
                cv2.destroyAllWindows()
                return spot_counter
        
        cv2.destroyAllWindows()
        return spot_counter
    
    def auto_extract_grid(self, image_path, rows, cols, output_dir='prepared_data'):
     
        image = cv2.imread(image_path)
        if image is None:
            return
        
        h, w = image.shape[:2]
        
        # Create output directory
        os.makedirs(os.path.join(output_dir, 'unsorted'), exist_ok=True)
        
        # Calculate spot dimensions
        spot_w = w // cols
        spot_h = h // rows
        
        counter = 0
        
        for row in range(rows):
            for col in range(cols):
                x1 = col * spot_w
                y1 = row * spot_h
                x2 = x1 + spot_w
                y2 = y1 + spot_h
                
                crop = image[y1:y2, x1:x2]
                
                if crop.size > 0:
                    filename = f"spot_{counter:04d}_r{row}_c{col}.jpg"
                    filepath = os.path.join(output_dir, 'unsorted', filename)
                    cv2.imwrite(filepath, crop)
                    counter += 1
        
        print(f"Extracted {counter} spots to {output_dir}/unsorted/")
        print("Now manually sort them into 'occupied' and 'free' folders")
    
    def batch_process_interactive(self, dataset_dir, output_dir='prepared_data', limit=10):
       
        # Find all images
        image_patterns = [
            os.path.join(dataset_dir, '**/*.jpg'),
            os.path.join(dataset_dir, '**/*.png'),
        ]
        
        all_images = []
        for pattern in image_patterns:
            all_images.extend(glob.glob(pattern, recursive=True))
        
        all_images = all_images[:limit]
        print(f"Found {len(all_images)} images")
        
        total_occupied = 0
        total_free = 0
        
        for i, img_path in enumerate(all_images):
            print(f"\n=== Processing {i+1}/{len(all_images)}: {os.path.basename(img_path)} ===")
            counts = self.interactive_spot_selection(img_path, output_dir)
            if counts:
                total_occupied += counts['occupied']
                total_free += counts['free']
        
        print(f"\n=== SUMMARY ===")
        print(f"Total occupied spots: {total_occupied}")
        print(f"Total free spots: {total_free}")
        print(f"Total spots: {total_occupied + total_free}")
        print(f"Data saved to: {output_dir}/")
    
    def augment_data(self, input_dir, output_dir='augmented_data'):
        
        os.makedirs(os.path.join(output_dir, 'occupied'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'free'), exist_ok=True)
        
        for label in ['occupied', 'free']:
            label_dir = os.path.join(input_dir, label)
            if not os.path.exists(label_dir):
                continue
            
            images = glob.glob(os.path.join(label_dir, '*.jpg'))
            
            for img_path in images:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                basename = os.path.splitext(os.path.basename(img_path))[0]
                
                # Original
                cv2.imwrite(os.path.join(output_dir, label, f"{basename}_orig.jpg"), img)
                
                # Horizontal flip
                flipped = cv2.flip(img, 1)
                cv2.imwrite(os.path.join(output_dir, label, f"{basename}_flip.jpg"), flipped)
                
                # Rotation
                (h, w) = img.shape[:2]
                center = (w // 2, h // 2)
                for angle in [-10, 10]:
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    rotated = cv2.warpAffine(img, M, (w, h))
                    cv2.imwrite(os.path.join(output_dir, label, 
                                           f"{basename}_rot{angle}.jpg"), rotated)
                
                # Brightness
                for delta in [-30, 30]:
                    bright = cv2.convertScaleAbs(img, alpha=1, beta=delta)
                    cv2.imwrite(os.path.join(output_dir, label, 
                                           f"{basename}_bright{delta}.jpg"), bright)
            
            print(f"Augmented {label}: {len(images)} -> {len(images) * 6} images")


def main():
    import sys
    
    print("=== Data Preparation Tool ===\n")
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Interactive: python prepare_data.py --interactive <image_or_dir> [output_dir]")
        print("  Auto-grid:   python prepare_data.py --grid <image> <rows> <cols> [output_dir]")
        print("  Augment:     python prepare_data.py --augment <input_dir> [output_dir]")
        print("\nExamples:")
        print("  python prepare_data.py --interactive train/image1.jpg")
        print("  python prepare_data.py --interactive train/ prepared_data")
        print("  python prepare_data.py --grid train/image1.jpg 5 10")
        print("  python prepare_data.py --augment prepared_data augmented_data")
        return
    
    preparator = DataPreparator()
    
    if sys.argv[1] == '--interactive':
        path = sys.argv[2]
        output_dir = sys.argv[3] if len(sys.argv) > 3 else 'prepared_data'
        
        if os.path.isfile(path):
            # Single image
            preparator.interactive_spot_selection(path, output_dir)
        else:
            # Directory of images
            preparator.batch_process_interactive(path, output_dir, limit=20)
    
    elif sys.argv[1] == '--grid':
        image_path = sys.argv[2]
        rows = int(sys.argv[3])
        cols = int(sys.argv[4])
        output_dir = sys.argv[5] if len(sys.argv) > 5 else 'prepared_data'
        
        preparator.auto_extract_grid(image_path, rows, cols, output_dir)
    
    elif sys.argv[1] == '--augment':
        input_dir = sys.argv[2]
        output_dir = sys.argv[3] if len(sys.argv) > 3 else 'augmented_data'
        
        preparator.augment_data(input_dir, output_dir)


if __name__ == '__main__':
    main()