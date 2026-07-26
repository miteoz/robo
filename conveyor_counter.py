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
