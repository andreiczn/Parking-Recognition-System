#!/usr/bin/env python3


import cv2
import numpy as np
import os
import glob
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm

class PKLotDatasetProcessor:
    def __init__(self, pklot_root_dir):
        self.pklot_root = pklot_root_dir
        self.output_dir = 'pklot_extracted_data'
        
    def parse_pklot_xml(self, xml_path):
      
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            spots = []
            spaces = root.findall('.//space')
            
            for space in spaces:
                # Get coordinates
                x = int(space.get('x', 0))
                y = int(space.get('y', 0))
                w = int(space.get('w', 100))
                h = int(space.get('h', 100))
                
                # Get occupancy label (1=occupied, 0=free)
                occupied = int(space.get('occupied', '0'))
                
                # Store as ((x, y, w, h), label)
                spots.append(((x, y, w, h), occupied))
            
            return spots
        except Exception as e:
            print(f"Error parsing {xml_path}: {e}")
            return []
    
    def extract_spots_from_image(self, image_path, xml_path, output_dir):
        
        # Parse XML
        spots = self.parse_pklot_xml(xml_path)
        if not spots:
            return 0, 0
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot read image: {image_path}")
            return 0, 0
        
        occupied_count = 0
        free_count = 0
        
        # Create output directories
        os.makedirs(os.path.join(output_dir, 'occupied'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'free'), exist_ok=True)
        
        # Extract each spot
        for (x, y, w, h), label in spots:
            # Extract ROI
            roi = image[y:y+h, x:x+w]
            
            if roi.size == 0:
                continue
            
            # Resize to standard size (optional but recommended)
            roi = cv2.resize(roi, (48, 48))
            
            # Save to appropriate folder
            if label == 1:  # Occupied
                filename = f"occupied_{Path(image_path).stem}_{x}_{y}.jpg"
                filepath = os.path.join(output_dir, 'occupied', filename)
                cv2.imwrite(filepath, roi)
                occupied_count += 1
            else:  # Free
                filename = f"free_{Path(image_path).stem}_{x}_{y}.jpg"
                filepath = os.path.join(output_dir, 'free', filename)
                cv2.imwrite(filepath, roi)
                free_count += 1
        
        return occupied_count, free_count
    
    def process_entire_dataset(self, limit_per_folder=None):
        
        print("=" * 60)
        print("PKLot Dataset Auto-Processor")
        print("=" * 60)
        
        # Find all images with XML annotations
        print(f"\nSearching for images in: {self.pklot_root}")
        
        # PKLot structure: PKLot/LOCATION/WEATHER/DATE/*.jpg + *.xml
        image_patterns = [
            os.path.join(self.pklot_root, '**/*.jpg'),
            os.path.join(self.pklot_root, '**/*.png'),
        ]
        
        all_images = []
        for pattern in image_patterns:
            all_images.extend(glob.glob(pattern, recursive=True))
        
        print(f"Found {len(all_images)} total images")
        
        # Filter images that have XML annotations
        images_with_xml = []
        for img_path in all_images:
            xml_path = img_path.rsplit('.', 1)[0] + '.xml'
            if os.path.exists(xml_path):
                images_with_xml.append((img_path, xml_path))
        
        print(f"Found {len(images_with_xml)} images with XML annotations")
        
        # Apply limit if specified
        if limit_per_folder:
            print(f"Limiting to {limit_per_folder} images")
            images_with_xml = images_with_xml[:limit_per_folder]
        
        # Process all images
        total_occupied = 0
        total_free = 0
        
        print(f"\nProcessing {len(images_with_xml)} images...")
        print("This may take a few minutes...\n")
        
        for img_path, xml_path in tqdm(images_with_xml):
            occupied, free = self.extract_spots_from_image(
                img_path, xml_path, self.output_dir
            )
            total_occupied += occupied
            total_free += free
        
        print("\n" + "=" * 60)
        print("PROCESSING COMPLETE!")
        print("=" * 60)
        print(f"\nExtracted Spots:")
        print(f"  Occupied: {total_occupied}")
        print(f"  Free: {total_free}")
        print(f"  Total: {total_occupied + total_free}")
        print(f"\nData saved to: {self.output_dir}/")
        print(f"  - {self.output_dir}/occupied/")
        print(f"  - {self.output_dir}/free/")
        
        return total_occupied, total_free


def main():
    import sys
    
    print("\n" + "=" * 60)
    print("PKLot Dataset Auto-Processor")
    print("Automatically extracts parking spots from PKLot dataset")
    print("=" * 60 + "\n")
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python auto_extract_pklot.py <pklot_root_directory> [limit]")
        print("\nExamples:")
        print("  python auto_extract_pklot.py PKLot")
        print("  python auto_extract_pklot.py PKLot 100")
        print("  python auto_extract_pklot.py train 500")
        print("\nThis will:")
        print("  1. Find all images with XML annotations")
        print("  2. Extract all parking spots automatically")
        print("  3. Organize into occupied/ and free/ folders")
        print("  4. Ready for training!")
        return
    
    pklot_root = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    if not os.path.exists(pklot_root):
        print(f"Error: Directory not found: {pklot_root}")
        return
    
    processor = PKLotDatasetProcessor(pklot_root)
    occupied, free = processor.process_entire_dataset(limit_per_folder=limit)
    
    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("=" * 60)
    print("\n1. Augment the data:")
    print("   python prepare_data.py --augment pklot_extracted_data pklot_augmented\n")
    print("2. Train CNN model:")
    print("   python ml_detector.py --train pklot_augmented --model cnn\n")
    print("3. Use in app!")
    print("   python main.py\n")


if __name__ == '__main__':
    main()