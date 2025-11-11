import threading, time, cv2
import numpy as np
from pynput import keyboard

from googleTTS import speak_text, stop_speech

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

def on_key_press(key):
    """Handle keyboard input: 'm' for mic, 'c' to cancel mode, 'y'/'n' to confirm"""
    current_time = time.time()
    with state.lock:
        if current_time - state.last_press_time < 0.3:
            return
        state.last_press_time = current_time

        # STOP TTS IMMEDIATELY ON ANY KEY PRESS
        stop_speech()

        try:
            # Handle character keys
            if hasattr(key, 'char') and key.char:
                if key.char == 'm':
                    if state.in_detection:
                        state.stop_requested.set()
                        print("Stopping detection")
                    state.m_press.set()
                    
                elif key.char == 'c':
                    if state.in_detection:
                        state.stop_requested.set()
                    state.cancel_mode.set()
                    print("Exiting mode, returning to main menu")
        except AttributeError:
            pass

# Create and start the keyboard listener
listener = keyboard.Listener(on_press=on_key_press)
listener.start()

def cleanup():
    """Release resources - now handled by resource_manager"""
    from resource_manager import cleanup as rm_cleanup
    rm_cleanup()

def wait_for_mic():
    """Wait for initial 'm' press to start"""
    print("\nPress 'm' to start (Esc to exit)")
    speak_text("Press 'm' to start")
    state.m_press.clear()
    state.mic_active = False  

    while not state.m_press.is_set():
        state.m_press.wait(timeout=0.5)
    
    state.m_press.clear()
    state.mic_active = True

def wait_for_m_in_mode(mode, cap=None):
    """Wait for 'm' press with optional live camera feed for mode 1"""
    from resource_manager import is_shutting_down
    
    if state.m_press.is_set():
        state.m_press.clear()
        return True
    
    # Set prompts based on mode
    if mode == "1":
        prompt = "Press 'm' to locate new objects, or 'c' to exit mode"
        print(f"\n{prompt}")
        speak_text(prompt)
        
        # If camera provided, show live feed like other modes
        if cap is not None:
            while not state.m_press.is_set() and not state.cancel_mode.is_set():
                if is_shutting_down():
                    return False
                
                ret, frame = cap.read()
                if not ret:
                    if is_shutting_down():
                        return False
                    print("Camera error during wait")
                    return False
                
                # Flush buffer
                for _ in range(3):
                    cap.grab()
                
                # Add overlay text
                display_frame = frame.copy()
                h, w = display_frame.shape[:2]
                
                text = "OBJECT DETECTION - Press 'M' for new request"
                cv2.putText(display_frame, text, (20, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 100), 2)
                
                cv2.imshow("Detection", display_frame)
                
                if cv2.getWindowProperty("Detection", cv2.WND_PROP_VISIBLE) < 1:
                    print("\nWindow closed - Exiting...")
                    return False
                
                cv2.waitKey(1)
                time.sleep(0.033)  # ~30fps
            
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
        # overlay = display_frame.copy()

        # these two lines add a darkend rectangle behind the text
        # cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
        # cv2.addWeighted(overlay, 0.5, display_frame, 0.5, 0, display_frame)
        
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
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 100), 2)
        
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