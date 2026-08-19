"""
Complete QR Code and Barcode Scanner
Multiple approaches for maximum compatibility
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import time
import os

class CompleteScanner:
    """
    Complete scanner with multiple detection methods
    """
    
    def __init__(self):
        """Initialize the scanner."""
        self.camera = None
        self.qr_detector = cv2.QRCodeDetector()
        self.last_scanned_data = ""
        self.last_scan_time = 0
        self.scan_cooldown = 2.0
        
    def initialize_camera(self, camera_index: int = 0) -> bool:
        """Initialize the camera."""
        try:
            self.camera = cv2.VideoCapture(camera_index)
            
            if not self.camera.isOpened():
                print("Error: Could not open camera.")
                return False
                
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            print(f"Camera initialized successfully (Index: {camera_index})")
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def detect_qr_codes(self, frame: cv2.Mat) -> List[Tuple]:
        """Detect QR codes using OpenCV."""
        try:
            data, points, _ = self.qr_detector.detectAndDecode(frame)
            results = []
            
            if data and points is not None:
                results.append(('QR Code', data, points))
            
            return results
            
        except Exception as e:
            print(f"Error detecting QR codes: {e}")
            return []
    
    def detect_barcodes_advanced(self, frame: cv2.Mat) -> List[Tuple]:
        """Advanced barcode detection using multiple techniques."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            results = []
            
            # Method 1: Edge detection + contour analysis
            results.extend(self.detect_barcodes_edge(gray))
            
            # Method 2: Morphological operations
            results.extend(self.detect_barcodes_morphological(gray))
            
            # Method 3: Template matching (for common barcode patterns)
            results.extend(self.detect_barcodes_template(gray))
            
            return results
            
        except Exception as e:
            print(f"Error detecting barcodes: {e}")
            return []
    
    def detect_barcodes_edge(self, gray: cv2.Mat) -> List[Tuple]:
        """Detect barcodes using edge detection."""
        results = []
        
        try:
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Apply Canny edge detection
            edges = cv2.Canny(blurred, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 1000:
                    continue
                
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                # Check barcode-like aspect ratio
                if 2.0 <= aspect_ratio <= 6.0:
                    # Extract region
                    region = gray[y:y+h, x:x+w]
                    
                    # Check for barcode pattern
                    if self.is_barcode_pattern(region):
                        points = np.array([(x, y), (x+w, y), (x+w, y+h), (x, y+h)], dtype=np.int32)
                        results.append(('Barcode', f'Barcode_{area}', points))
            
            return results
            
        except Exception as e:
            print(f"Edge detection error: {e}")
            return []
    
    def detect_barcodes_morphological(self, gray: cv2.Mat) -> List[Tuple]:
        """Detect barcodes using morphological operations."""
        results = []
        
        try:
            # Apply threshold
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Morphological operations to enhance barcode patterns
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
            morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 500:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                if 1.5 <= aspect_ratio <= 8.0:
                    points = np.array([(x, y), (x+w, y), (x+w, y+h), (x, y+h)], dtype=np.int32)
                    results.append(('Barcode', f'Barcode_{area}', points))
            
            return results
            
        except Exception as e:
            print(f"Morphological detection error: {e}")
            return []
    
    def detect_barcodes_template(self, gray: cv2.Mat) -> List[Tuple]:
        """Simple template-based barcode detection."""
        results = []
        
        try:
            # Create simple barcode-like template
            template = np.zeros((50, 200), dtype=np.uint8)
            for i in range(0, 200, 20):
                template[:, i:i+10] = 255
            
            # Template matching
            res = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            threshold = 0.6
            locations = np.where(res >= threshold)
            
            for pt in zip(*locations[::-1]):
                x, y = pt
                w, h = 200, 50
                points = np.array([(x, y), (x+w, y), (x+w, y+h), (x, y+h)], dtype=np.int32)
                results.append(('Barcode', 'Template_Match', points))
            
            return results
            
        except Exception as e:
            print(f"Template matching error: {e}")
            return []
    
    def is_barcode_pattern(self, region: np.ndarray) -> bool:
        """Check if region contains barcode-like pattern."""
        try:
            if region.size == 0:
                return False
            
            # Calculate horizontal profile
            h_profile = np.sum(region, axis=1)
            
            # Look for alternating patterns
            mean_val = np.mean(h_profile)
            transitions = 0
            
            for i in range(1, len(h_profile)):
                if (h_profile[i] > mean_val) != (h_profile[i-1] > mean_val):
                    transitions += 1
            
            # Barcodes have many transitions
            return transitions > len(h_profile) * 0.2
            
        except:
            return False
    
    def detect_all_codes(self, frame: cv2.Mat) -> List[Tuple]:
        """Detect all types of codes."""
        all_results = []
        
        # Detect QR codes
        qr_results = self.detect_qr_codes(frame)
        all_results.extend(qr_results)
        
        # Detect barcodes
        barcode_results = self.detect_barcodes_advanced(frame)
        all_results.extend(barcode_results)
        
        return all_results
    
    def draw_detection_box(self, frame: cv2.Mat, code_type: str, data: str, points, color: Tuple = (0, 255, 0)) -> None:
        """Draw detection box around code."""
        if points is not None:
            # Convert points to proper format
            if isinstance(points, np.ndarray):
                points = points.reshape(-1, 1, 2)
            
            # Draw polygon
            cv2.polylines(frame, [points], True, color, 2)
            
            # Add corner markers
            for point in points.reshape(-1, 2):
                cv2.circle(frame, tuple(point), 5, color, -1)
            
            # Add text
            text = f"[{code_type}] {data}"
            
            # Get position for text
            top_point = tuple(points.reshape(-1, 2)[0])
            text_x, text_y = top_point[0], top_point[1] - 10
            
            # Add background
            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (text_x - 5, text_y - text_height - 5), 
                         (text_x + text_width + 5, text_y + 5), (0, 0, 0), -1)
            
            # Add text
            cv2.putText(frame, text, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def should_process_code(self, code_data: str) -> bool:
        """Check if code should be processed."""
        current_time = time.time()
        
        if (code_data == self.last_scanned_data and 
            current_time - self.last_scan_time < self.scan_cooldown):
            return False
        
        return True
    
    def process_detected_code(self, code_type: str, code_data: str) -> str:
        """Process detected code."""
        self.last_scanned_data = code_data
        self.last_scan_time = time.time()
        
        return f"[{code_type}] {code_data}"
    
    def cleanup(self) -> None:
        """Clean up resources."""
        if self.camera:
            self.camera.release()
            print("Camera released.")
    
    def read_frame(self) -> Optional[cv2.Mat]:
        """Read frame from camera."""
        if self.camera and self.camera.isOpened():
            ret, frame = self.camera.read()
            if ret:
                return frame
        return None


def main():
    """Main function for complete scanner."""
    print("=" * 60)
    print("Complete QR Code & Barcode Scanner")
    print("=" * 60)
    print("Features:")
    print("- QR Code Detection (OpenCV)")
    print("- Barcode Detection (Advanced Algorithms)")
    print("- No External Dependencies")
    print("\nInitializing scanner...")
    
    scanner = CompleteScanner()
    
    if not scanner.initialize_camera():
        print("Failed to initialize camera. Exiting...")
        return
    
    print("Scanner started successfully!")
    print("Press 'q' to quit the application")
    print("-" * 60)
    
    frame_counter = 0
    
    try:
        while True:
            frame = scanner.read_frame()
            
            if frame is None:
                print("Error: Could not read from camera. Retrying...")
                continue
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect all codes
            detected_codes = scanner.detect_all_codes(frame)
            
            if detected_codes:
                for code_type, code_data, points in detected_codes:
                    if scanner.should_process_code(code_data):
                        result = scanner.process_detected_code(code_type, code_data)
                        print(f"Detected: {result}")
                        scanner.draw_detection_box(frame, code_type, code_data, points, (0, 255, 0))
                    else:
                        scanner.draw_detection_box(frame, code_type, code_data, points, (255, 255, 0))
            else:
                # Show no code detected message
                height, width = frame.shape[:2]
                message = "No code detected - Keep scanning..."
                (text_width, text_height), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                text_x = (width - text_width) // 2
                text_y = height - 30
                
                cv2.rectangle(frame, (text_x - 10, text_y - text_height - 10), 
                             (text_x + text_width + 10, text_y + 10), (0, 0, 0), -1)
                cv2.putText(frame, message, (text_x, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            # Add instructions
            instructions = [
                "Complete QR & Barcode Scanner",
                "Point camera at QR codes or barcodes",
                "Press 'q' to quit"
            ]
            
            y_position = 30
            for instruction in instructions:
                cv2.putText(frame, instruction, (15, y_position), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_position += 25
            
            # Frame counter
            frame_counter += 1
            cv2.putText(frame, f"Frame: {frame_counter}", (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Complete QR & Barcode Scanner", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nExiting scanner...")
                break
    
    except KeyboardInterrupt:
        print("\nScanner interrupted by user.")
    
    except Exception as e:
        print(f"Error during scanning: {e}")
    
    finally:
        scanner.cleanup()
        cv2.destroyAllWindows()
        print("Scanner closed. Goodbye!")


if __name__ == "__main__":
    main()
