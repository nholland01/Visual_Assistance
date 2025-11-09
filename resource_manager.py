import cv2
import pygame
from pynput import keyboard
import torch
import gc
import sys
import threading
import os
import time

class ResourceManager:
    def __init__(self):
        self.camera_captures = []
        self.tts_threads = []
        self.pygame_initialized = False
        self.keyboard_listener = None  # Changed: store pynput listener
        self.models_loaded = {}
        self.lock = threading.Lock()
        self.cleanup_called = False
        self.shutting_down = threading.Event()
    
    def register_camera(self, cap):
        with self.lock:
            if cap not in self.camera_captures:
                self.camera_captures.append(cap)

    def register_tts_thread(self, thread):
        with self.lock:
            self.tts_threads.append(thread)

    def register_pygame(self):
        with self.lock:
            self.pygame_initialized = True

    def register_keyboard_listener(self, listener):  # Changed: register listener
        with self.lock:
            self.keyboard_listener = listener
    
    def register_model(self, name, model):
        with self.lock:
            self.models_loaded[name] = model

    def cleanup_tts(self):
        try:
            if self.pygame_initialized:
                try:
                    from googleTTS import stop_speech
                    stop_speech()
                except:
                    pass

                with self.lock:
                    threads = self.tts_threads.copy()

                for thread in threads:
                    if thread and thread.is_alive():
                        thread.join(timeout=0.3)  

                self.tts_threads.clear()

        except Exception as e:
            print(f"TTS cleanup warning: {e}")

    def cleanup_cameras(self):
        try:
            with self.lock:
                cameras = self.camera_captures.copy()

            for cap in cameras:
                try:
                    if cap is not None and cap.isOpened():
                        cap.release()
                except Exception as e:
                    print(f"Camera release warning: {e}")

            self.camera_captures.clear()

        except Exception as e:
            print(f"Camera cleanup warning: {e}")

    def cleanup_opencv_windows(self):
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

        except Exception as e:
            print(f"OpenCV cleanup warning: {e}")

    def cleanup_pygame(self):
        try:
            if self.pygame_initialized:
                pygame.mixer.quit()
                self.pygame_initialized = False

        except Exception as e:
            print(f"Pygame cleanup warning: {e}")

    def cleanup_keyboard(self):
        try:
            if self.keyboard_listener:
                self.keyboard_listener.stop()
                self.keyboard_listener = None

        except Exception as e:
            print(f"Keyboard cleanup warning: {e}")

    def cleanup_cuda(self):
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"CUDA cleanup warning: {e}")

    def cleanup_models(self):
        try:
            with self.lock:
                self.models_loaded.clear()
            print("Model references cleared")

        except Exception as e:
            print(f"Model cleanup warning: {e}")

    def cleanup_all(self):
        if self.cleanup_called:
            return
        
        self.cleanup_called = True
        self.shutting_down.set()        # set a flag to signal the shutdown of all threads
        print("\nCleaning up resources...")

        self.cleanup_tts()
        self.cleanup_cameras()
        self.cleanup_opencv_windows()
        self.cleanup_pygame()
        self.cleanup_keyboard()
        self.cleanup_cuda()
        self.cleanup_models()
        
        gc.collect()

# Global instance
resource_manager = ResourceManager()

def cleanup():
    """Main cleanup function"""
    resource_manager.cleanup_all()

def cleanup_models():
    resource_manager.cleanup_models()

def register_cleanup_handlers(exit_key='esc'):
    import atexit
    import signal

    atexit.register(cleanup) # register for normal exit

    def signal_handler(sig, frame):
        print(f"\nReceived signal {sig}")
        cleanup()
        sys.exit(0)
    
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    # Register emergency exit key using pynput
    def on_press(key):
        try:
            # Check for escape key
            if key == keyboard.Key.esc:
                print(f"\n'ESC' pressed - Exiting...")
                # Just set the shutdown flag, let main thread handle cleanup
                resource_manager.shutting_down.set()
        except AttributeError:
            pass
    
    # Create and start the listener
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    resource_manager.register_keyboard_listener(listener)
    
    print(f"Cleanup handlers registered (Press 'ESC' to exit)")

def register_camera(cap):
    resource_manager.register_camera(cap)

def register_tts_thread(thread):
    resource_manager.register_tts_thread(thread)

def register_pygame():
    resource_manager.register_pygame()

def register_keyboard_hook():
    """Deprecated - use register_keyboard_listener instead"""
    pass

def register_model(name, model):
    resource_manager.register_model(name, model)

def is_shutting_down():
    """Check if system is shutting down"""
    return resource_manager.shutting_down.is_set()

def flush_key_events():
    """Clear out any key events to prevent carry-over from idle or previous loops"""
    # Note: pynput doesn't have direct event clearing like keyboard library
    # This function is kept for compatibility but may not work as expected
    pass