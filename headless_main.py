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
from intermediary_frames import create_idle_frame, generate_processing_frame, idle_mode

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
            
            if is_shutting_down():
                print("Shutdown during idle mode")
                break
            
            time.sleep(0.1)  # Small delay to ensure frame is rendered
            print("\nPress 'm' to make a request, 'c' to clear back to idle, or 'escape' to exit the program.")
            speak_text_threaded("Press 'm' to make a request, 'c' to clear back to idle, or 'escape' to exit the program.")

            idle_mode(cap)
            
            # check for shutdown again in the case that esc is pressed during idle mode (while loop directly above this)
            if is_shutting_down():
                break

            # capture a new frame and display 'Processing' on the cv2 window
            generate_processing_frame(cap)
            
            command = get_voice_input(duration=5)
            command = "Find my bottle."
            mode = mode_select(command)
            print(f"Mode: {mode}")
            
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