from gtts import gTTS
import pygame
import tempfile
import os
from resource_manager import register_pygame, register_tts_thread
import threading

# Initialize pygame mixer once
pygame.mixer.init()
register_pygame()

# Thread-safe stop flag
_stop_flag = threading.Event()
_current_thread = None
_thread_lock = threading.Lock()

def stop_speech():
    """Stop current TTS playback"""
    global _stop_flag
    _stop_flag.set()
    try:
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
    except:
        pass

def speak_text(text):
    """
    Convert text to speech using Google TTS and play it.
    Thread-safe and can be interrupted.
    
    Args:
        text: String to be spoken
    """
    global _stop_flag, _current_thread
    
    from resource_manager import is_shutting_down
    if is_shutting_down():
        return
    
    _stop_flag.clear()
    
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            temp_file = fp.name
            tts.save(temp_file)
        
        if is_shutting_down():
            try:
                os.unlink(temp_file)
            except:
                pass
            return
        
        pygame.mixer.music.load(temp_file)
        pygame.mixer.music.play()
        
        while pygame.mixer.music.get_busy() and not _stop_flag.is_set() and not is_shutting_down():
            pygame.time.Clock().tick(10)
        
        try:
            os.unlink(temp_file)
        except:
            pass
        
    except Exception as e:
        if not is_shutting_down():
            print(f"TTS Error: {e}")
    finally:
        _stop_flag.clear()

def speak_text_threaded(text):
    """
    Speak text in a separate thread.
    Returns the thread object.
    """
    global _current_thread
    
    with _thread_lock:
        thread = threading.Thread(target=speak_text, args=[text], daemon=True)
        thread.start()
        _current_thread = thread
        register_tts_thread(thread)
        return thread