import time
import cv2
import numpy as np

from objectify import mode_select
from speechrecog import get_voice_input
from googleTTS import speak_text_threaded
from mode1 import object_location
from mode2 import reading_mode
from mode2p5 import describe_scene
from mode3 import screenshot
from mode3p5 import screen_record
from resource_manager import cleanup, register_camera, register_cleanup_handlers, is_shutting_down
from appstate import reset_mode_state, state
from intermediary_frames import create_idle_frame, generate_processing_frame

def main():
    # Setup exit handler first
    register_cleanup_handlers(exit_key='esc')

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
        
        while not is_shutting_down():
            
            # Reset state for new cycle
            state.m_press.clear()
            state.mic_active = False
            
            # Idle mode - wait for frame to load first
            frame_loaded = False
            while not state.m_press.is_set():   # when m hasn't been pressed
                if is_shutting_down():
                    print("Shutdown during idle mode")
                    break
                
                ret, frame = cap.read()
                if not ret:
                    if is_shutting_down():
                        break
                    print("Camera error during idle")
                    break
                
                cv2.waitKey(1)

                # skip 3 frames
                for _ in range(3):
                    cap.grab()
                
                idle_frame = create_idle_frame(frame)
                cv2.imshow("Detection", idle_frame)
                
                if cv2.getWindowProperty("Detection", cv2.WND_PROP_VISIBLE) < 1:    # returns 1 if window is visible, 0 if hidden or minimized, -1 if window is closed
                    print("\nWindow closed - Exiting...")
                    break
                
                # Only give initial prompt after first frame is displayed
                if first_loop and not frame_loaded:
                    generate_processing_frame(cap, ret, frame)
                    frame_loaded = True
                    time.sleep(0.1)  # Small delay to ensure frame is rendered
                    print("\nPress 'm' to make a request, 'c' to clear back to idle, or 'escape' to exit the program.")
                    speak_text_threaded("Press 'm' to make a request, 'c' to clear back to idle, or 'escape' to exit the program.")
                    first_loop = False
                
                time.sleep(0.033)  # about 30fps
            
            # check for shutdown again in the case that esc is pressed during idle mode (while loop directly above this)
            if is_shutting_down():
                break

            # capture a new frame and display 'Processing' on the cv2 window
            ret, frame = cap.read()
            generate_processing_frame(cap, ret, frame)
            
            command = get_voice_input(duration=5)
            mode = mode_select(command)
            
            if mode == "1":
                object_location(cap, command)
                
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
                speak_text_threaded("Unclear mode selection, try again")
            else:
                print("Mode selection error")
            
            reset_mode_state()
    
    finally:
        # Clean up resources - will be called from main thread
        print("Main loop ended, cleaning up...")
        cleanup()

if __name__ == "__main__":
    main()