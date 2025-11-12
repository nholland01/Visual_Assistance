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

def generate_processing_frame(cap, ret, frame):
    """This is just a staic frame with the text "Processing command" over it"""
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
