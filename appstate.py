import threading, time, keyboard

from googleTTS import speak_text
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