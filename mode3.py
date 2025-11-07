import cv2, os, re

from speechrecog import listen_for_command
from googleTTS import speak_text
from appstate import wait_for_m_in_mode, y_or_n, state, reset_mode_state

folder_path = r"C:\Users\noahb\OneDrive\Documents\Senior Design\Visual_Assistance\Saved_Images"

def screenshot(cap):
    """Screenshot mode: capture and save images"""
    
    from resource_manager import is_shutting_down
    
    print("\nEntered Screenshot Mode")
    speak_text("Entered Screenshot Mode")
    
    while not state.cancel_mode.is_set():
        if is_shutting_down():
            return
        
        # Wait for 'm' press to take screenshot
        continue_mode = wait_for_m_in_mode("3")
        if not continue_mode or is_shutting_down():
            break
        
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            print("Screenshot Error: Could not capture frame")
            speak_text("Screenshot Error")
            continue
        
        print("Screenshot taken, what would you like to name it?")
        speak_text("Screenshot taken, what would you like to name it?")
        
        # Name confirmation loop
        confirmed = False
        while not confirmed and not state.cancel_mode.is_set():
            if is_shutting_down():
                return
            
            # Get name from voice
            command = listen_for_command(duration=5)
            
            if is_shutting_down():
                return
            
            print(f"You are naming the image: '{command}'. Press 'y' to confirm, 'n' to retry")
            speak_text(f"You are naming the image: {command}. Press 'y' to confirm, 'n' to retry")
            
            response = y_or_n()
            
            if response == 'y':
                # Clean filename
                command = command.lower()
                command = re.sub(r'[^a-z0-9]+', '_', command)
                command = command.strip('_')
                
                if not command:
                    command = "screenshot"
                
                # Save image
                os.makedirs(folder_path, exist_ok=True)
                save_path = get_unique_filename(folder_path, command)
                
                success = cv2.imwrite(save_path, frame)
                if success:
                    print(f"Image saved to {save_path}")
                    speak_text(f"Image saved as {command}")
                else:
                    print(f"Failed to save image to {save_path}")
                    speak_text("Failed to save image")
                
                confirmed = True
                
            elif response == 'n':
                print("Please say a new name")
                speak_text("Please say a new name")
            
            if is_shutting_down():
                return
    
    reset_mode_state()
    if not is_shutting_down():
        print("Exited Screenshot Mode")
        speak_text("Exited Screenshot Mode")

def get_unique_filename(directory, base_name, ext=".jpg"):
    """Return a unique filename by appending a number if needed"""
    path = os.path.join(directory, base_name + ext)
    count = 1
    while os.path.exists(path):
        path = os.path.join(directory, f"{base_name}_{count}{ext}")
        count += 1
    return path
import cv2, os, re

from speechrecog import listen_for_command
from googleTTS import speak_text
from appstate import wait_for_m_in_mode, y_or_n, state, reset_mode_state

folder_path = r"C:\Users\noahb\OneDrive\Documents\Senior Design\Visual_Assistance\Saved_Images"

def screenshot(cap):
    """Screenshot mode: capture and save images"""
    
    from resource_manager import is_shutting_down
    
    print("\nEntered Screenshot Mode")
    speak_text("Entered Screenshot Mode")
    
    while not state.cancel_mode.is_set():
        if is_shutting_down():
            return
        
        # Wait for 'm' press to take screenshot
        continue_mode = wait_for_m_in_mode("3")
        if not continue_mode or is_shutting_down():
            break
        
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            print("Screenshot Error: Could not capture frame")
            speak_text("Screenshot Error")
            continue
        
        print("Screenshot taken, what would you like to name it?")
        speak_text("Screenshot taken, what would you like to name it?")
        
        # Name confirmation loop
        confirmed = False
        while not confirmed and not state.cancel_mode.is_set():
            if is_shutting_down():
                return
            
            # Get name from voice
            command = listen_for_command(duration=5)
            
            if is_shutting_down():
                return
            
            print(f"You are naming the image: '{command}'. Press 'y' to confirm, 'n' to retry")
            speak_text(f"You are naming the image: {command}. Press 'y' to confirm, 'n' to retry")
            
            response = y_or_n()
            
            if response == 'y':
                # Clean filename
                command = command.lower()
                command = re.sub(r'[^a-z0-9]+', '_', command)
                command = command.strip('_')
                
                if not command:
                    command = "screenshot"
                
                # Save image
                os.makedirs(folder_path, exist_ok=True)
                save_path = get_unique_filename(folder_path, command)
                
                cv2.imwrite(save_path, frame)
                print(f"Image saved to {save_path}")
                speak_text(f"Image saved as {command}")
                
                confirmed = True
                
            elif response == 'n':
                print("Please say a new name")
                speak_text("Please say a new name")
            
            if is_shutting_down():
                return
    
    reset_mode_state()
    print("Exited Screenshot Mode")
    speak_text("Exited Screenshot Mode")

def get_unique_filename(directory, base_name, ext=".jpg"):
    """Return a unique filename by appending a number if needed"""
    path = os.path.join(directory, base_name + ext)
    count = 1
    while os.path.exists(path):
        path = os.path.join(directory, f"{base_name}_{count}{ext}")
        count += 1
    return path