import cv2, os, re
import time

from speechrecog import listen_for_command
from googleTTS import speak_text
from appstate import wait_for_m_in_mode, y_or_n, state, reset_mode_state

folder_path = r"Saved_Videos"

def screen_record(cap):
    """Video recording mode: record and save videos"""
    
    from resource_manager import is_shutting_down
    
    print("\nEntered Video Recording Mode")
    speak_text("Entered Video Recording Mode")
    
    while not state.cancel_mode.is_set():
        if is_shutting_down():
            return
        
        # Wait for 'm' press to start recording
        print("Press 'm' to start recording, or 'c' to exit mode")
        speak_text("Press 'm' to start recording, or 'c' to exit mode")
        
        continue_mode = wait_for_m_in_mode("3.5")
        if not continue_mode or is_shutting_down():
            break
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 30.0
        ret, frame = cap.read()
        if not ret:
            print("Recording Error: Could not capture frame")
            speak_text("Recording Error: Could not capture frame")
            continue
        
        frame_size = (frame.shape[1], frame.shape[0])
        
        # Create temp file for recording
        temp_path = os.path.join(folder_path, "temp_recording.mp4")
        os.makedirs(folder_path, exist_ok=True)
        out = cv2.VideoWriter(temp_path, fourcc, fps, frame_size)
        
        print("Recording started. Press 'm' to stop recording")
        speak_text("Recording started. Press 'm' to stop recording")
        
        state.m_press.clear()
        recording = True
        start_time = time.time()
        frame_count = 0
        
        # Recording loop
        while recording and not state.cancel_mode.is_set():
            if is_shutting_down():
                out.release()
                return
            
            ret, frame = cap.read()
            if not ret:
                print("Recording Error: Lost camera feed")
                speak_text("Recording Error: Lost camera feed")
                break
            
            # Add recording indicator to frame
            display_frame = frame.copy()
            h, w = display_frame.shape[:2]
            
            # Red recording dot
            cv2.circle(display_frame, (30, 30), 15, (0, 0, 255), -1)
            
            # Duration text
            duration = int(time.time() - start_time)
            mins = duration // 60
            secs = duration % 60
            time_text = f"REC {mins:02d}:{secs:02d}"
            cv2.putText(display_frame, time_text, (60, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow("Detection", display_frame)
            cv2.waitKey(1)
            
            # Write original frame (without overlay) to video
            out.write(frame)
            frame_count += 1
            
            # Check if 'm' pressed to stop
            if state.m_press.is_set():
                state.m_press.clear()
                recording = False
                duration = time.time() - start_time
                print(f"Recording stopped. Duration: {duration:.1f}s, Frames: {frame_count}")
                speak_text("Recording stopped")
            
            time.sleep(1/fps)
        
        out.release()
        
        if is_shutting_down():
            return
        
        # Only proceed with naming if we actually recorded something
        if frame_count == 0:
            print("No frames recorded, discarding")
            speak_text("No frames recorded")
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except:
                    pass
            continue
        
        print("What would you like to name this video?")
        speak_text("What would you like to name this video?")
        
        confirmed = False
        while not confirmed and not state.cancel_mode.is_set():
            if is_shutting_down():
                return
            
            # Get name from voice
            command = listen_for_command(duration=5)
            
            if is_shutting_down():
                return
            
            if not command or command.strip() == "":
                print("No name detected. Please say a name.")
                speak_text("No name detected. Please say a name.")
                continue
            
            print(f"You are naming the video: '{command}'. Press 'y' to confirm, 'n' to retry")
            speak_text(f"You are naming the video: {command}. Press 'y' to confirm, 'n' to retry")
            
            response = y_or_n()
            
            if response == 'y':
                # Clean filename
                command = command.lower()
                command = re.sub(r'[^a-z0-9]+', '_', command)
                command = command.strip('_')
                
                if not command:
                    command = "video"
                
                # Move temp file to final location
                final_path = get_unique_filename(folder_path, command, ext=".mp4")
                
                try:
                    os.rename(temp_path, final_path)
                    print(f"Video saved to {final_path}")
                    speak_text(f"Video saved as {command}")
                except Exception as e:
                    print(f"Failed to save video: {e}")
                    speak_text("Failed to save video")
                
                confirmed = True
                
            elif response == 'n':
                print("Please say a new name")
                speak_text("Please say a new name")
            
            if is_shutting_down():
                return
        
        # Clean up temp file if it still exists
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
    
    reset_mode_state()
    if not is_shutting_down():
        print("Exited Video Recording Mode")
        speak_text("Exited Video Recording Mode")

def get_unique_filename(directory, base_name, ext=".mp4"):
    """Return a unique filename by appending a number if needed"""
    path = os.path.join(directory, base_name + ext)
    count = 1
    while os.path.exists(path):
        path = os.path.join(directory, f"{base_name}_{count}{ext}")
        count += 1
    return path