from gtts import gTTS
import pygame
import threading
from io import BytesIO
from resource_manager import register_pygame, register_tts_thread, is_shutting_down

# Initialize pygame mixer once
pygame.mixer.init()
register_pygame()

# Thread-safe stop flag
_stop_flag = threading.Event()
_current_thread = None
_thread_lock = threading.Lock()

def stop_speech():
    """Stop current TTS playback"""
    _stop_flag.set()
    try:
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
    except:
        pass

def speak_text(text):
    """
    Convert text to speech using Google TTS and play it.
    Uses in-memory buffer (BytesIO) instead of temp files.
    Thread-safe and can be interrupted.
    
    Args:
        text: String to be spoken
    """
    if is_shutting_down():
        return
    
    _stop_flag.clear()
    
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        
        # Use BytesIO buffer (in-memory)
        audio_buffer = BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        if is_shutting_down() or _stop_flag.is_set():
            audio_buffer.close()
            return
        
        pygame.mixer.music.load(audio_buffer, 'mp3')
        pygame.mixer.music.play()
        
        # Wait for playback to finish or stop signal
        while pygame.mixer.music.get_busy() and not _stop_flag.is_set() and not is_shutting_down():
            pygame.time.Clock().tick(10)
        
        # Stop if flag set
        if _stop_flag.is_set() or is_shutting_down():
            pygame.mixer.music.stop()
        
        # Clean up buffer
        audio_buffer.close()
        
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