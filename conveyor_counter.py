import cv2
import numpy as np
import torch
from ultralytics import YOLO
from collections import defaultdict

CALIB_FILE = "calibration.npz"
VIDEO_SOURCE = "conveyor.mp4"
MODEL_PATH = "yolov8n.pt"
LINE_Y = 400
LINE_COLOR = (0, 0, 255)
LINE_THICKNESS = 3

COLOR_BOUNDS = {
    "red": ([0, 100, 100], [10, 255, 255]),
    "blue": ([100, 100, 100], [130, 255, 255]),
    "green": ([40, 100, 100], [80, 255, 255]),
    "yellow": ([20, 100, 100], [30, 255, 255])
}

def load_calibration(filepath):
    data = np.load(filepath)
    camera_matrix = data["camera_matrix"]
    dist_coeffs = data["dist_coeffs"]
    h, w = data["image_size"]
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, camera_matrix, (w, h), cv2.CV_32FC1
    )
    return map1, map2

def undistort_frame(frame, map1, map2):
    return cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)

def get_dominant_color(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return "unknown"
    
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    
    best_color = "unknown"
    max_ratio = 0.0
    
    for color, (lower, upper) in COLOR_BOUNDS.items():
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        ratio = cv2.countNonZero(mask) / mask.size
        if ratio > max_ratio:
            max_ratio = ratio
            best_color = color
            
    return best_color if max_ratio > 0.15 else "unknown"

def process_crossing(track_id, centroid, line_y, prev_positions, counts):
    if track_id in prev_positions:
        prev_y = prev_positions[track_id][1]
        if prev_y < line_y <= centroid[1]:
            return True
    prev_positions[track_id] = centroid
    return False

def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(MODEL_PATH)
    map1, map2 = load_calibration(CALIB_FILE)
    
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise ValueError("Cannot open video source")
        
    prev_positions = {}
    counts = defaultdict(int)
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    line_pts = np.array([[0, LINE_Y], [frame_width, LINE_Y]], np.int32)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = undistort_frame(frame, map1, map2)
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", device=device, verbose=False)
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy()
            
            for box, track_id in zip(boxes, track_ids):
                centroid = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                color = get_dominant_color(frame, box)
                
                crossed = process_crossing(int(track_id), centroid, LINE_Y, prev_positions, counts)
                if crossed:
                    counts[color] += 1
                    
                cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{int(track_id)} {color}", (int(box[0]), int(box[1]) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.polylines(frame, [line_pts], isClosed=False, color=LINE_COLOR, thickness=LINE_THICKNESS)
        
        y_offset = 30
        for color, count in counts.items():
            cv2.putText(frame, f"{color}: {count}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_offset += 30
            
        cv2.imshow("Conveyor Counter", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
