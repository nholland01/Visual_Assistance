import cv2, os, re

from speechrecog import listen_for_command
from googleTTS import speak_text
from appstate import wait_for_m_with_live_feed, state, reset_mode_state
from datetime import datetime

folder_path = r"Saved_Images"

def screenshot(cap):
    """Screenshot mode: capture and save images"""
    
    from resource_manager import is_shutting_down
    
    print("\nEntered picture mode.")
    speak_text("Entered picture mode.")
    
    while not state.cancel_mode.is_set():
        if is_shutting_down():
            return
        
        # Wait for 'm' press with live camera feed
        prompt = "Press 'm' to take a picture, or 'c' to exit mode"
        continue_mode = wait_for_m_with_live_feed(cap, "3", prompt)
        
        if not continue_mode or is_shutting_down():
            break
        
        # Capture frame
        ret, frame = cap.read()
        
        for _ in range(3):
            cap.grab()
            ret, frame = cap.read()
        
        if not ret:
            print("Capture Error: Could not capture the frame from the camera.")
            speak_text("Capture Error: Could not capture the frame from the camera.")
            continue

        now = datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{timestamp_str}.jpg"

        # Save image
        full_path = os.path.join(folder_path, filename)
        os.makedirs(folder_path, exist_ok=True)
        
        success = cv2.imwrite(full_path, frame)
        if success:
            print(f"Image Saved")
            speak_text(f"Image Saved")
        else:
            print(f"Failed to save image to {folder_path}")
            speak_text("Failed to save image")
        
        print("Picture captured.")
        speak_text("Picture captured.")
    
    reset_mode_state()
    if not is_shutting_down():
        print("Exited Picture mode")
        speak_text("Exited picture mode")

def get_unique_filename(directory, base_name, ext=".jpg"):
    """Return a unique filename by appending a number if needed"""
    path = os.path.join(directory, base_name + ext)
    count = 1
    while os.path.exists(path):
        path = os.path.join(directory, f"{base_name}_{count}{ext}")
        count += 1
    return path