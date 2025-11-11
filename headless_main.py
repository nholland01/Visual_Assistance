import time
import cv2
import numpy as np

start_time = time.time()
from objectify import mode_select
from vision import setup_yolo, setup_midas
from speechrecog import get_voice_input
from googleTTS import speak_text
from mode1 import object_location
from mode2 import reading_mode
from mode2p5 import describe_scene
from mode3 import screenshot
from mode3p5 import screen_record
from resource_manager import cleanup, register_camera, register_cleanup_handlers
from appstate import reset_mode_state, state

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

def main():
    # Setup exit handler first
    register_cleanup_handlers(exit_key='esc')
    
    # Load AI models
    print("Loading models...")
    yolo_model, _ = setup_yolo("yolo11n.pt")
    midas, transform = setup_midas("MiDaS_small")
    print(f"Setup complete: {time.time() - start_time:.2f}s\n")
    
    # Open camera once and keep it open
    print("Initializing camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    register_camera(cap)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Camera ready\n")
    
    try:
        first_loop = True
        
        while True:
            from resource_manager import is_shutting_down
            
            # Reset state for new cycle
            state.m_press.clear()
            state.mic_active = False
            time.sleep(0.5)
            state.m_press.clear()
            
            # Idle mode - wait for frame to load first
            frame_loaded = False
            while not state.m_press.is_set():
                if is_shutting_down():
                    print("Shutdown during idle mode")
                    return
                
                ret, frame = cap.read()
                if not ret:
                    if is_shutting_down():
                        return
                    print("Camera error during idle")
                    return
                
                # Flush buffer
                for _ in range(3):
                    cap.grab()
                
                idle_frame = create_idle_frame(frame)
                cv2.imshow("Detection", idle_frame)
                
                if cv2.getWindowProperty("Detection", cv2.WND_PROP_VISIBLE) < 1:
                    print("\nWindow closed - Exiting...")
                    return
                
                cv2.waitKey(1)
                
                # Only give initial prompt after first frame is displayed
                if first_loop and not frame_loaded:
                    frame_loaded = True
                    time.sleep(0.1)  # Small delay to ensure frame is rendered
                    print("\nPress 'm' to make a request, 'c' to clear back to idle, or 'escape' to exit the program.")
                    speak_text("Press 'm' to make a request, 'c' to clear back to idle, or 'escape' to exit the program.")
                    first_loop = False
                
                time.sleep(0.033)  # ~30fps
            
            state.m_press.clear()
            state.mic_active = True
            
            if is_shutting_down():
                return
            
            command = get_voice_input(duration=5)
            
            if is_shutting_down():
                return
            
            ret, frame = cap.read()

            # Flush buffer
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
            
            mode = mode_select(command)
            
            if is_shutting_down():
                return
            
            if mode == "1":
                object_location(cap, yolo_model, midas, transform, command)
                
            elif mode == "2":
                reading_mode(cap, command)

            elif mode == "2.5":
                describe_scene(cap)
                
            elif mode == "3":
                screenshot(cap)
                
            elif mode == "3.5":
                screen_record(cap)
                
            elif mode == "null":
                print("Unclear mode selection, try again")
                speak_text("Unclear mode selection, try again")
            else:
                print("Mode selection error")
            
            reset_mode_state()
    
    finally:
        # Clean up resources - will be called from main thread
        print("Main loop ended, cleaning up...")
        cleanup()
        total_time = time.time() - start_time
        print(f"Total runtime: {total_time:.2f}s")


if __name__ == "__main__":
    main()