import cv2, numpy as np

from appstate import state
from resource_manager import is_shutting_down

def create_idle_frame(frame):
    """Create dimmed idle display for camera feed"""
    idle_frame = frame.copy()
    overlay = np.zeros_like(idle_frame)
    idle_frame = cv2.addWeighted(idle_frame, 0.3, overlay, 0.7, 0)
    
    # Add status text
    h, w = idle_frame.shape[:2]
    text = "IDLE MODE - Press 'm' to start"
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(text, font, 1, 15)[0]
    text_x = (w - text_size[0]) // 2
    text_y = (h + text_size[1]) // 2
    
    cv2.putText(idle_frame, text, (text_x, text_y), font, 1, (255, 0, 100), 2)
    
    return idle_frame

def generate_processing_frame(cap):
    """This is just a staic frame with the text "Processing command" over it"""
    ret, frame = cap.read()

    for _ in range(3):
        cap.grab()

    if ret:
        processing_frame = frame.copy()
        h, w = processing_frame.shape[:2]
        cv2.putText(processing_frame, "Processing command...", 
                    (w//2 - 200, h//2), cv2.FONT_HERSHEY_SIMPLEX, 
                    1.0, (255, 0, 100), 2)
        cv2.imshow("Detection", processing_frame)
        cv2.waitKey(1)

    return frame

def idle_mode(cap):    
    while not state.m_press.is_set() and not state.cancel_mode.is_set() and not is_shutting_down():
        ret, frame = cap.read()
        if not ret:
            print("Camera error during idle")
            break

        cv2.waitKey(1)

        # skip 3 frames
        for _ in range(3):
            cap.grab()
        
        idle_frame = create_idle_frame(frame)
        cv2.imshow("Detection", idle_frame)

    return