#!/usr/bin/env python3


import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageDraw
import cv2
import numpy as np
import os
import sys

# Import ML classifier
from ml_detector import ParkingClassifier

class ParkingDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Parking Detection System")
        self.root.geometry("1200x800")
        
        # Variables
        self.image_path = None
        self.original_image = None
        self.display_image = None
        self.cv_image = None
        self.parking_spots = []
        self.current_rect_start = None
        self.drawing = False
        self.classifier = None
        self.model_loaded = False
        
        # Canvas scale factor
        self.scale = 1.0
        
        # Setup UI
        self.setup_ui()
        
        # Load model automatically
        self.load_model()
    
    def setup_ui(self):

        
        # Top frame - Controls
        top_frame = tk.Frame(self.root, bg="#2c3e50", height=80)
        top_frame.pack(side=tk.TOP, fill=tk.X)
        top_frame.pack_propagate(False)
        
        # Title
        title_label = tk.Label(
            top_frame, 
            text="🚗 Parking Detection System",
            font=("Arial", 20, "bold"),
            bg="#2c3e50",
            fg="white"
        )
        title_label.pack(pady=20)
        
        # Button frame
        button_frame = tk.Frame(self.root, bg="#34495e", height=100)
        button_frame.pack(side=tk.TOP, fill=tk.X)
        button_frame.pack_propagate(False)
        
        # Buttons
        btn_style = {
            'font': ('Arial', 11, 'bold'),
            'width': 15,
            'height': 2,
            'cursor': 'hand2'
        }
        
        self.load_btn = tk.Button(
            button_frame,
            text="📁 Load Image",
            command=self.load_image,
            bg="#3498db",
            fg="white",
            **btn_style
        )
        self.load_btn.pack(side=tk.LEFT, padx=10, pady=20)
        
        self.clear_btn = tk.Button(
            button_frame,
            text="🗑️ Clear Spots",
            command=self.clear_spots,
            bg="#e74c3c",
            fg="white",
            state=tk.DISABLED,
            **btn_style
        )
        self.clear_btn.pack(side=tk.LEFT, padx=10, pady=20)
        
        self.detect_btn = tk.Button(
            button_frame,
            text="🔍 Detect Parking",
            command=self.detect_parking,
            bg="#27ae60",
            fg="white",
            state=tk.DISABLED,
            **btn_style
        )
        self.detect_btn.pack(side=tk.LEFT, padx=10, pady=20)
        
        self.save_btn = tk.Button(
            button_frame,
            text="💾 Save Result",
            command=self.save_result,
            bg="#16a085",
            fg="white",
            state=tk.DISABLED,
            **btn_style
        )
        self.save_btn.pack(side=tk.LEFT, padx=10, pady=20)
        
        # Status label
        self.status_label = tk.Label(
            button_frame,
            text="Ready. Load an image to start.",
            font=("Arial", 10),
            bg="#34495e",
            fg="white"
        )
        self.status_label.pack(side=tk.RIGHT, padx=20)
        
        # Main content area
        content_frame = tk.Frame(self.root, bg="#ecf0f1")
        content_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Left panel - Canvas
        left_panel = tk.Frame(content_frame, bg="#ecf0f1")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        canvas_label = tk.Label(
            left_panel,
            text="Image Canvas - Draw rectangles around parking spots",
            font=("Arial", 12, "bold"),
            bg="#ecf0f1"
        )
        canvas_label.pack(pady=5)
        
        # Canvas with scrollbars
        canvas_frame = tk.Frame(left_panel, bg="white", relief=tk.SUNKEN, bd=2)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(
            canvas_frame,
            bg="white",
            cursor="cross"
        )
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Bind mouse events
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        
        # Right panel - Info
        right_panel = tk.Frame(content_frame, bg="#ecf0f1", width=300)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        right_panel.pack_propagate(False)
        
        info_label = tk.Label(
            right_panel,
            text="Instructions & Statistics",
            font=("Arial", 14, "bold"),
            bg="#ecf0f1"
        )
        info_label.pack(pady=10)
        
        # Instructions
        instructions = tk.Text(
            right_panel,
            height=12,
            width=35,
            font=("Arial", 10),
            bg="white",
            relief=tk.SOLID,
            bd=1,
            padx=10,
            pady=10
        )
        instructions.pack(pady=10)
        
        instructions_text = """HOW TO USE:

1. Click 'Load Image' to select a parking lot image

2. Draw rectangles around parking spots:
   • Click and drag to draw
   • Each rectangle = one spot

3. Click 'Detect Parking' to run ML detection

4. Results shown:
   🟢 Green = Free spot
   🔴 Red = Occupied spot

5. Save your result!"""
        
        instructions.insert("1.0", instructions_text)
        instructions.config(state=tk.DISABLED)
        
        # Statistics panel
        stats_frame = tk.LabelFrame(
            right_panel,
            text="Statistics",
            font=("Arial", 12, "bold"),
            bg="#ecf0f1",
            padx=10,
            pady=10
        )
        stats_frame.pack(pady=20, fill=tk.X)
        
        self.spots_label = tk.Label(
            stats_frame,
            text="Spots Defined: 0",
            font=("Arial", 11),
            bg="#ecf0f1",
            anchor="w"
        )
        self.spots_label.pack(fill=tk.X, pady=2)
        
        self.free_label = tk.Label(
            stats_frame,
            text="Free: -",
            font=("Arial", 11),
            bg="#ecf0f1",
            fg="#27ae60",
            anchor="w"
        )
        self.free_label.pack(fill=tk.X, pady=2)
        
        self.occupied_label = tk.Label(
            stats_frame,
            text="Occupied: -",
            font=("Arial", 11),
            bg="#ecf0f1",
            fg="#e74c3c",
            anchor="w"
        )
        self.occupied_label.pack(fill=tk.X, pady=2)
        
        self.occupancy_label = tk.Label(
            stats_frame,
            text="Occupancy: -",
            font=("Arial", 11, "bold"),
            bg="#ecf0f1",
            anchor="w"
        )
        self.occupancy_label.pack(fill=tk.X, pady=2)
        
        # Model info
        model_frame = tk.LabelFrame(
            right_panel,
            text="Model Info",
            font=("Arial", 12, "bold"),
            bg="#ecf0f1",
            padx=10,
            pady=10
        )
        model_frame.pack(pady=10, fill=tk.X)
        
        self.model_label = tk.Label(
            model_frame,
            text="Model: Loading...",
            font=("Arial", 10),
            bg="#ecf0f1",
            anchor="w"
        )
        self.model_label.pack(fill=tk.X)
    
    def load_model(self):
        
        try:
            self.status_label.config(text="Loading CNN model...")
            self.classifier = ParkingClassifier(model_type='cnn')
            
            # Try to load best model
            if os.path.exists('best_parking_model.pth'):
                self.classifier.load_model('best_parking_model.pth')
                model_name = "CNN (best_parking_model.pth)"
            elif os.path.exists('parking_cnn_model.pth'):
                self.classifier.load_model('parking_cnn_model.pth')
                model_name = "CNN (parking_cnn_model.pth)"
            else:
                # Fall back to RF
                self.classifier = ParkingClassifier(model_type='rf')
                self.classifier.load_model('parking_rf_model.pth')
                model_name = "Random Forest (parking_rf_model.pth)"
            
            self.model_loaded = True
            self.model_label.config(text=f"Model: {model_name}")
            self.status_label.config(text="Model loaded. Ready to use.")
            
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to load model:\n{str(e)}")
            self.status_label.config(text="Error loading model!")
            self.model_label.config(text="Model: Failed to load")
    
    def load_image(self):
        """Load an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Parking Lot Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            self.image_path = file_path
            
            # Load with OpenCV
            self.cv_image = cv2.imread(file_path)
            self.original_image = self.cv_image.copy()
            
            # Convert to PIL for display
            rgb_image = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            
            # Resize to fit canvas
            canvas_width = 800
            canvas_height = 600
            
            img_width, img_height = pil_image.size
            self.scale = min(canvas_width / img_width, canvas_height / img_height)
            
            new_width = int(img_width * self.scale)
            new_height = int(img_height * self.scale)
            
            pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            self.display_image = ImageTk.PhotoImage(pil_image)
            
            # Update canvas
            self.canvas.config(width=new_width, height=new_height)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.display_image)
            
            # Reset spots
            self.parking_spots = []
            self.update_stats()
            
            # Enable buttons
            self.clear_btn.config(state=tk.NORMAL)
            
            self.status_label.config(text="Image loaded. Draw parking spots.")
            
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed to load image:\n{str(e)}")
    
    def on_mouse_down(self, event):
       
        if self.cv_image is None:
            return
        
        self.drawing = True
        self.current_rect_start = (event.x, event.y)
    
    def on_mouse_drag(self, event):
        
        if not self.drawing or self.current_rect_start is None:
            return
        
        # Remove previous temp rectangle
        self.canvas.delete("temp_rect")
        
        # Draw new temp rectangle
        self.canvas.create_rectangle(
            self.current_rect_start[0],
            self.current_rect_start[1],
            event.x,
            event.y,
            outline="yellow",
            width=2,
            tags="temp_rect"
        )
    
    def on_mouse_up(self, event):
       
        if not self.drawing or self.current_rect_start is None:
            return
        
        self.drawing = False
        
        # Remove temp rectangle
        self.canvas.delete("temp_rect")
        
        # Save spot (convert to original image coordinates)
        x1 = int(self.current_rect_start[0] / self.scale)
        y1 = int(self.current_rect_start[1] / self.scale)
        x2 = int(event.x / self.scale)
        y2 = int(event.y / self.scale)
        
        # Ensure x1,y1 is top-left
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        
        self.parking_spots.append([(x1, y1), (x2, y2)])
        
        # Draw permanent rectangle
        self.canvas.create_rectangle(
            self.current_rect_start[0],
            self.current_rect_start[1],
            event.x,
            event.y,
            outline="lime",
            width=2,
            tags="spot_rect"
        )
        
        # Update stats
        self.update_stats()
        
        # Enable detect button if we have spots
        if len(self.parking_spots) > 0:
            self.detect_btn.config(state=tk.NORMAL)
        
        self.status_label.config(text=f"Spot {len(self.parking_spots)} added. Continue drawing or click Detect.")
    
    def clear_spots(self):
        
        self.parking_spots = []
        self.canvas.delete("spot_rect")
        self.canvas.delete("detection_rect")
        self.canvas.delete("confidence_text")
        self.update_stats()
        self.detect_btn.config(state=tk.DISABLED)
        self.save_btn.config(state=tk.DISABLED)
        self.status_label.config(text="Spots cleared. Draw new spots.")
    
    def detect_parking(self):
     
        if not self.model_loaded:
            messagebox.showerror("Error", "Model not loaded!")
            return
        
        if len(self.parking_spots) == 0:
            messagebox.showwarning("Warning", "No parking spots defined!")
            return
        
        try:
            self.status_label.config(text="Detecting... Please wait.")
            self.root.update()
            
            # Clear previous detection rectangles
            self.canvas.delete("detection_rect")
            self.canvas.delete("confidence_text")
            
            occupied_count = 0
            free_count = 0
            
            # Detect each spot
            for spot in self.parking_spots:
                x1, y1 = spot[0]
                x2, y2 = spot[1]
                
                # Extract ROI
                roi = self.original_image[y1:y2, x1:x2]
                
                if roi.size == 0:
                    continue
                
                # Predict
                prediction, confidence = self.classifier.predict(roi)
                
                # Draw on canvas (scaled coordinates)
                canvas_x1 = int(x1 * self.scale)
                canvas_y1 = int(y1 * self.scale)
                canvas_x2 = int(x2 * self.scale)
                canvas_y2 = int(y2 * self.scale)
                
                if prediction == 1:  # Occupied
                    color = "red"
                    occupied_count += 1
                else:  # Free
                    color = "green"
                    free_count += 1
                
                # Draw rectangle
                self.canvas.create_rectangle(
                    canvas_x1, canvas_y1,
                    canvas_x2, canvas_y2,
                    outline=color,
                    width=3,
                    tags="detection_rect"
                )
                
                # Draw confidence
                conf_text = f"{confidence:.0%}"
                self.canvas.create_text(
                    canvas_x1 + 5,
                    canvas_y1 + 5,
                    text=conf_text,
                    fill=color,
                    font=("Arial", 10, "bold"),
                    anchor=tk.NW,
                    tags="confidence_text"
                )
            
            # Update stats
            total = free_count + occupied_count
            occupancy = (occupied_count / total * 100) if total > 0 else 0
            
            self.free_label.config(text=f"Free: {free_count}")
            self.occupied_label.config(text=f"Occupied: {occupied_count}")
            self.occupancy_label.config(text=f"Occupancy: {occupancy:.1f}%")
            
            # Enable save button
            self.save_btn.config(state=tk.NORMAL)
            
            self.status_label.config(text=f"Detection complete! {occupancy:.1f}% occupied")
            
            messagebox.showinfo(
                "Detection Complete",
                f"Results:\n\n"
                f"Free Spots: {free_count}\n"
                f"Occupied Spots: {occupied_count}\n"
                f"Total: {total}\n"
                f"Occupancy: {occupancy:.1f}%"
            )
            
        except Exception as e:
            messagebox.showerror("Detection Error", f"Failed to detect:\n{str(e)}")
            self.status_label.config(text="Detection failed!")
    
    def save_result(self):
        """Save the result image"""
        if self.original_image is None:
            return
        
        # Create result image
        result = self.original_image.copy()
        
        # Draw all detections on original image
        for spot in self.parking_spots:
            x1, y1 = spot[0]
            x2, y2 = spot[1]
            
            roi = self.original_image[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            
            prediction, confidence = self.classifier.predict(roi)
            
            if prediction == 1:
                color = (0, 0, 255)  # Red BGR
            else:
                color = (0, 255, 0)  # Green BGR
            
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 3)
            
            # Add confidence text
            conf_text = f"{confidence:.0%}"
            cv2.putText(result, conf_text, (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Add statistics
        free = int(self.free_label.cget("text").split(": ")[1])
        occupied = int(self.occupied_label.cget("text").split(": ")[1])
        total = free + occupied
        occupancy_text = self.occupancy_label.cget("text")
        
        cv2.putText(result, f"Free: {free}", (20, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.putText(result, f"Occupied: {occupied}", (20, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.putText(result, f"Total: {total}", (20, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        cv2.putText(result, occupancy_text, (20, 200),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        
        # Ask for save location
        save_path = filedialog.asksaveasfilename(
            title="Save Result",
            defaultextension=".jpg",
            filetypes=[
                ("JPEG", "*.jpg"),
                ("PNG", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if save_path:
            cv2.imwrite(save_path, result)
            messagebox.showinfo("Success", f"Result saved to:\n{save_path}")
            self.status_label.config(text=f"Result saved successfully!")
    
    def update_stats(self):
        """Update statistics display"""
        self.spots_label.config(text=f"Spots Defined: {len(self.parking_spots)}")


def main():
    root = tk.Tk()
    app = ParkingDetectionApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()