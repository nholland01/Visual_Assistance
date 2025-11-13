import cv2, os
import time
from datetime import datetime

from googleTTS import speak_text
from appstate import state, reset_mode_state, wait_for_m_with_live_feed

folder_path = r"Saved_Videos"

def screen_record(cap):
    """Video recording mode: record and save videos"""
    
    from resource_manager import is_shutting_down
    
    print("\nEntered Video Recording Mode")
    speak_text("Entered Video Recording Mode")
    
    while not state.cancel_mode.is_set() and not is_shutting_down():
        # Wait for 'm' press to start recording
        prompt = "Press 'm' to start recording, or 'c' to exit mode"
        continue_mode = wait_for_m_with_live_feed(cap, "3.5", prompt)
        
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
        
        # Create file with timestamp
        now = datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{timestamp_str}.mp4"
        final_path = os.path.join(folder_path, filename)
        os.makedirs(folder_path, exist_ok=True)
        
        out = cv2.VideoWriter(final_path, fourcc, fps, frame_size)
        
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
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 100), 2)
            
            cv2.imshow("Detection", display_frame)
            
            if cv2.getWindowProperty("Detection", cv2.WND_PROP_VISIBLE) < 1:
                print("\nWindow closed - Exiting...")
                recording = False
                break
            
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
        
        # Check if we actually recorded something
        if frame_count == 0:
            print("No frames recorded, discarding")
            speak_text("No frames recorded")
            if os.path.exists(final_path):
                try:
                    os.remove(final_path)
                except:
                    pass
        else:
            print(f"Video saved to {final_path}")
            speak_text("Video saved")
    
    reset_mode_state()
    if not is_shutting_down():
        print("Exited Video Recording Mode")
        speak_text("Exited Video Recording Mode")