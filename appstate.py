import threading, time, keyboard, cv2
import numpy as np

from googleTTS import speak_text, stop_speech
from resource_manager import register_keyboard_hook

# Global state management
class AppState:
    def __init__(self):
        self.m_press = threading.Event()
        self.y_or_n_press = threading.Event()
        self.y_pressed = threading.Event()
        self.n_pressed = threading.Event()
        self.stop_requested = threading.Event()
        self.cancel_mode = threading.Event()  
        self.in_detection = False
        self.last_press_time = 0
        self.lock = threading.Lock()
        self.mic_active = False

state = AppState()

def on_key_or_n_press(event):
    """Handle keyboard input: 'm' for mic, 'c' to cancel mode, 'y'/'n' to confirm"""
    current_time = time.time()
    with state.lock:
        if current_time - state.last_press_time < 0.3:
            return
        state.last_press_time = current_time

        # STOP TTS IMMEDIATELY ON ANY KEY PRESS
        stop_speech()

        if event.name == 'm':
            if state.in_detection:
                state.stop_requested.set()
                print("Stopping detection")
            state.m_press.set()
                
        elif event.name == 'c':
            if state.in_detection:
                state.stop_requested.set()
            state.cancel_mode.set()
            print("Exiting mode, returning to main menu")
            
        elif event.name == 'y':
            state.y_or_n_press.set()
            state.y_pressed.set()
            
        elif event.name == 'n':
            state.y_or_n_press.set()
            state.n_pressed.set()

keyboard.on_press(on_key_or_n_press)
register_keyboard_hook()

def cleanup():
    """Release resources - now handled by resource_manager"""
    from resource_manager import cleanup as rm_cleanup
    rm_cleanup()

def wait_for_mic():
    """Wait for initial 'm' press to start"""
    print("\nPress 'm' to start (Ctrl+C to exit)")
    speak_text("Press 'm' to start")
    state.m_press.clear()
    state.mic_active = False  

    while not state.m_press.is_set():
        state.m_press.wait(timeout=0.5)
    
    state.m_press.clear()
    state.mic_active = True

def wait_for_m_in_mode(mode):
    """Wait for 'm' press"""
    if state.m_press.is_set():
        state.m_press.clear()
        return True
    
    if mode == "1":
        print("\nPress 'm' for new command, 'c' to exit mode")
        speak_text("Press 'm' for new command, or 'c' to exit mode")
    elif mode == "2":
        print("\nPress 'm' to read text from camera, 'c' to exit mode")
        speak_text("Press 'm' to read text from camera, or 'c' to exit mode")
    elif mode == "2.5":
        print("\nPress 'm' to describe scene, 'c' to exit mode")
        speak_text("Press 'm' to describe scene, or 'c' to exit mode")
    elif mode == "3":
        print("Press 'm' to take a screenshot")
        speak_text("Press 'm' to take a screenshot")
    elif mode == "3.5":
        # Don't print/speak here - handled in mode3_5.py
        pass
    
    while not state.m_press.is_set() and not state.cancel_mode.is_set():
        state.m_press.wait(timeout=0.5)
    
    state.m_press.clear()
    return not state.cancel_mode.is_set()

def wait_for_m_with_live_feed(cap, mode, prompt_text=None):
    """Wait for 'm' press while showing live camera feed"""
    from resource_manager import is_shutting_down
    
    if state.m_press.is_set():
        state.m_press.clear()
        return True
    
    # Show prompt if provided
    if prompt_text:
        print(prompt_text)
        speak_text(prompt_text)
    
    # Live feed loop
    while not state.m_press.is_set() and not state.cancel_mode.is_set():
        if is_shutting_down():
            return False
        
        ret, frame = cap.read()
        if not ret:
            if is_shutting_down():
                return False
            print("Camera error during wait")
            return False
        
        # Flush buffer for fresh frames
        for _ in range(3):
            cap.grab()
        
        # Add overlay text
        display_frame = frame.copy()
        h, w = display_frame.shape[:2]
        
        # Semi-transparent overlay at top
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, display_frame, 0.5, 0, display_frame)
        
        # Mode-specific text
        if mode == "2":
            text = "READING MODE - Press 'M' to capture"
        elif mode == "2.5":
            text = "SCENE DESCRIPTION - Press 'M' to capture"
        elif mode == "3":
            text = "SCREENSHOT MODE - Press 'M' to capture"
        else:
            text = "Press 'M' to capture"
        
        cv2.putText(display_frame, text, (20, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        cv2.imshow("Detection", display_frame)
        
        if cv2.getWindowProperty("Detection", cv2.WND_PROP_VISIBLE) < 1:
            print("\nWindow closed - Exiting...")
            return False
        
        cv2.waitKey(1)
        time.sleep(0.033)  # ~30fps
    
    state.m_press.clear()
    return not state.cancel_mode.is_set()

def reset_state():
    """Reset between detections"""
    state.in_detection = False
    state.stop_requested.clear()

def reset_mode_state():
    """Reset when exiting mode"""
    state.in_detection = False
    state.stop_requested.clear()
    state.cancel_mode.clear()
    state.m_press.clear()
    state.y_or_n_press.clear()
    state.y_pressed.clear()
    state.n_pressed.clear()
    
def y_or_n():
    """Wait for y/n key press and return response"""
    state.y_or_n_press.clear()
    state.y_pressed.clear()
    state.n_pressed.clear()
    
    # Wait for either y or n press
    state.y_or_n_press.wait()
    
    # Determine which was pressed
    if state.y_pressed.is_set():
        response = 'y'
    elif state.n_pressed.is_set():
        response = 'n'
    else:
        response = None
    
    # Clear flags immediately after reading
    state.y_or_n_press.clear()
    state.y_pressed.clear()
    state.n_pressed.clear()
    
    return response