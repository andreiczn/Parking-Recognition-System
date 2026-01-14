#!/usr/bin/env python3


import cv2
import numpy as np
import os
import json
from pathlib import Path
from tqdm import tqdm

class COCOParkingExtractor:
    def __init__(self):
        self.output_dir = 'coco_extracted_data'
        
    def extract_from_coco(self, images_dir, coco_json_path, limit=None):
        
        
        print(f"\nLoading COCO annotations from: {coco_json_path}")
        
        # Load COCO JSON
        with open(coco_json_path, 'r') as f:
            coco_data = json.load(f)
        
        print(f"Found {len(coco_data['images'])} images")
        print(f"Found {len(coco_data['annotations'])} annotations")
        
        # Create output directories
        os.makedirs(os.path.join(self.output_dir, 'occupied'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'free'), exist_ok=True)
        
        # Create image_id to annotations mapping
        annotations_by_image = {}
        for ann in coco_data['annotations']:
            image_id = ann['image_id']
            if image_id not in annotations_by_image:
                annotations_by_image[image_id] = []
            annotations_by_image[image_id].append(ann)
        
        # Process each image
        images = coco_data['images'][:limit] if limit else coco_data['images']
        
        occupied_count = 0
        free_count = 0
        
        print(f"\nProcessing {len(images)} images...")
        
        for img_info in tqdm(images):
            image_id = img_info['id']
            filename = img_info['file_name']
            image_path = os.path.join(images_dir, filename)
            
            # Check if image exists
            if not os.path.exists(image_path):
                continue
            
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                continue
            
            # Get annotations for this image
            if image_id not in annotations_by_image:
                continue
            
            annotations = annotations_by_image[image_id]
            
            # Extract each parking spot
            for ann in annotations:
                category_id = ann['category_id']
                bbox = ann['bbox']  # [x, y, width, height]
                
                # Extract coordinates
                x, y, w, h = bbox
                x, y, w, h = int(x), int(y), int(w), int(h)
                
                # Extract ROI
                roi = image[y:y+h, x:x+w]
                
                if roi.size == 0:
                    continue
                
                # Resize to standard size
                roi = cv2.resize(roi, (48, 48))
                
                # Determine label based on category_id
                # category_id: 1 = space-empty (free), 2 = space-occupied
                if category_id == 2:  # Occupied
                    label = 'occupied'
                    occupied_count += 1
                elif category_id == 1:  # Free
                    label = 'free'
                    free_count += 1
                else:
                    continue  # Skip other categories
                
                # Save extracted spot
                spot_filename = f"{label}_{Path(filename).stem}_{ann['id']}.jpg"
                output_path = os.path.join(self.output_dir, label, spot_filename)
                cv2.imwrite(output_path, roi)
        
        return occupied_count, free_count
    
    def process_all_folders(self, root_dir='.', folders=['train', 'test', 'valid'], 
                           limit_per_folder=None):
        """
        Process train, test, and valid folders
        """
        print("=" * 70)
        print("COCO Format Parking Spot Extractor")
        print("=" * 70)
        
        total_occupied = 0
        total_free = 0
        
        for folder in folders:
            folder_path = os.path.join(root_dir, folder)
            coco_json = os.path.join(folder_path, '_annotations.coco.json')
            
            if not os.path.exists(folder_path):
                print(f"\nSkipping {folder}/ (folder not found)")
                continue
            
            if not os.path.exists(coco_json):
                print(f"\nSkipping {folder}/ (no _annotations.coco.json found)")
                continue
            
            print(f"\n{'='*70}")
            print(f"Processing {folder.upper()} folder")
            print('='*70)
            
            occupied, free = self.extract_from_coco(
                folder_path, 
                coco_json, 
                limit=limit_per_folder
            )
            
            total_occupied += occupied
            total_free += free
            
            print(f"\n{folder.upper()} Results:")
            print(f"  Occupied: {occupied}")
            print(f"  Free: {free}")
            print(f"  Total: {occupied + free}")
        
        print("\n" + "=" * 70)
        print("EXTRACTION COMPLETE!")
        print("=" * 70)
        print(f"\nTotal Extracted Spots:")
        print(f"  Occupied: {total_occupied}")
        print(f"  Free: {total_free}")
        print(f"  Total: {total_occupied + total_free}")
        print(f"\nData saved to: {self.output_dir}/")
        print(f"  - {self.output_dir}/occupied/")
        print(f"  - {self.output_dir}/free/")
        
        return total_occupied, total_free


def main():
    import sys
    
    print("\n" + "=" * 70)
    print("COCO JSON Parking Spot Extractor")
    print("Extracts parking spots from Roboflow COCO format annotations")
    print("=" * 70 + "\n")
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python extract_coco.py <images_per_folder>")
        print("\nExamples:")
        print("  python extract_coco.py 500   # Extract from 500 images per folder")
        print("  python extract_coco.py 1000  # Extract from 1000 images per folder")
        print("  python extract_coco.py all   # Extract from ALL images")
        print("\nThis will:")
        print("  1. Look for train/, test/, valid/ folders")
        print("  2. Read _annotations.coco.json in each")
        print("  3. Extract all parking spots with ground truth labels")
        print("  4. Save to coco_extracted_data/occupied/ and .../free/")
        return
    
    # Parse limit
    if sys.argv[1].lower() == 'all':
        limit = None
        print("Processing ALL images from each folder\n")
    else:
        limit = int(sys.argv[1])
        print(f"Processing up to {limit} images from each folder\n")
    
    extractor = COCOParkingExtractor()
    occupied, free = extractor.process_all_folders(
        root_dir='.',
        folders=['train', 'test', 'valid'],
        limit_per_folder=limit
    )
    
    if occupied + free > 0:
        print("\n" + "=" * 70)
        print("NEXT STEPS:")
        print("=" * 70)
        print("\n1. Augment the extracted data:")
        print("   python prepare_data.py --augment coco_extracted_data coco_augmented\n")
        print("2. Train CNN model:")
        print("   python ml_detector.py --train coco_augmented --model cnn\n")
        print("3. Use in your app:")
        print("   python main.py\n")
        print("Your model will now work on diverse images! 🎉")
    else:
        print("\n⚠️  No spots extracted. Check if:")
        print("  - _annotations.coco.json files exist in train/test/valid/")
        print("  - Image files exist in those folders")
        print("  - File paths are correct")


if __name__ == '__main__':
    main()