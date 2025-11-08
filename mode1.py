import time, threading, cv2, math

from pynput import keyboard
from collections import defaultdict

from objectify import classify_request
from vision import fuse_yolo_midas
from speechrecog import get_voice_input
from googleTTS import speak_text, stop_speech
from resource_manager import register_keyboard_hook, register_tts_thread

# Global state management
class AppState:
    def __init__(self):
        self.mic_ready = threading.Event()
        self.stop_requested = threading.Event()
        self.cancel_mode = threading.Event()  
        self.in_detection = False
        self.last_press_time = 0
        self.lock = threading.Lock()
        self.mic_active = False

state = AppState()

def on_key_press(event):
    """Handle keyboard input: 'm' for mic, 'c' to cancel mode"""
    current_time = time.time()
    with state.lock:
        if current_time - state.last_press_time < 0.3:
            return
        state.last_press_time = current_time

        if event.name == 'm':
            if state.in_detection:
                state.stop_requested.set()
                print("Stopping detection")
            state.mic_ready.set()
                
        elif event.name == 'c':
            if state.in_detection:
                state.stop_requested.set()
            state.cancel_mode.set()
            print("Exiting mode, returning to main menu")

def on_key_press(key):
    try:
        if hasattr(key,'char') and key.char:
            print(f"Key pressed: {key.char}")
    except AttributeError:
        print(f"Special key pressed {key}")

listener = keyboard.Listener(on_press=on_key_press)
listener.start()

register_keyboard_hook()

def cleanup():
    """Release resources - now handled by resource_manager"""
    from resource_manager import cleanup as rm_cleanup
    rm_cleanup()

def wait_for_mic():
    """Wait for initial 'm' press to start"""
    print("\nPress 'm' to start (Ctrl+C to exit)")
    speak_text("Press 'm' to start")
    state.mic_ready.clear()
    state.mic_active = False  

    while not state.mic_ready.is_set():
        state.mic_ready.wait(timeout=0.5)
    
    state.mic_ready.clear()
    state.mic_active = True

def wait_for_mic_in_mode():
    """Wait for 'm' press while in location mode"""
    if state.mic_ready.is_set():
        state.mic_ready.clear()
        return True
    
    print("\nPress 'm' for new command, 'c' to exit mode")
    speak_text("Press 'm' for new command, or 'c' to exit mode")
    
    while not state.mic_ready.is_set() and not state.cancel_mode.is_set():
        state.mic_ready.wait(timeout=0.5)
    
    state.mic_ready.clear()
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
    state.mic_ready.clear()

def detection_loop(cap, yolo_model, midas, transform, class_id, class_name_string):
    """Enhanced detection loop with proper multi-object tracking and TTS management"""
    
    from resource_manager import is_shutting_down  # Add this import
    
    state.in_detection = True
    state.stop_requested.clear()

    print(f"\nDetecting {class_name_string}. Press 'm' for mic, 'c' to exit mode.")

    # Tracking state
    tracked_objects = {}
    next_object_id = 0
    speech_queue = []
    tts_thread = None
    last_tts_objects = set()
    
    # Tuning parameters
    MATCH_DISTANCE = 80
    MIN_STABLE_FRAMES = 3
    MAX_MISSING_FRAMES = 5
    MOVEMENT_THRESHOLD = 40
    MIN_MOVE_FRAMES = 3

    while not state.stop_requested.is_set() and not state.cancel_mode.is_set():
        # CHECK FOR SHUTDOWN FIRST
        if is_shutting_down():
            return
            
        ret, frame = cap.read()
        if not ret:
            if is_shutting_down():  # Check if camera error is due to shutdown
                return
            print("Camera error")
            break

        for _ in range(3):
                cap.grab()

        objects, _, annotated_frame = fuse_yolo_midas(
            frame, yolo_model, midas, transform, class_name_string, class_id=class_id
        )

        cv2.imshow("Detection", annotated_frame)
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty("Detection", cv2.WND_PROP_VISIBLE) < 1:
            print("\nWindow closed - Exiting detection")
            break

        current_time = time.time()
        current_matched_ids = set()
        
        # Group detections by label to handle multiple objects of same type
        detections_by_label = defaultdict(list)
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            detections_by_label[obj["label"]].append({
                "obj": obj,
                "cx": cx,
                "cy": cy,
                "bbox": obj["bbox"]
            })

        # Match detections to existing trackers
        for label, detections in detections_by_label.items():
            label_trackers = {k: v for k, v in tracked_objects.items() if v["label"] == label}
            
            # Greedy matching: pair closest detection-tracker combos
            unmatched_detections = detections.copy()
            unmatched_trackers = set(label_trackers.keys())
            
            while unmatched_detections and unmatched_trackers:
                best_match = None
                best_distance = MATCH_DISTANCE
                
                for det in unmatched_detections:
                    for tracker_id in unmatched_trackers:
                        tracker = tracked_objects[tracker_id]
                        dist = math.hypot(det["cx"] - tracker["position"][0],
                                        det["cy"] - tracker["position"][1])
                        if dist < best_distance:
                            best_distance = dist
                            best_match = (det, tracker_id)
                
                if best_match:
                    det, tracker_id = best_match
                    update_tracker(tracked_objects[tracker_id], det, current_time, 
                                 MOVEMENT_THRESHOLD, MIN_MOVE_FRAMES)
                    current_matched_ids.add(tracker_id)
                    unmatched_detections.remove(det)
                    unmatched_trackers.remove(tracker_id)
                else:
                    break
            
            # Create new trackers for unmatched detections
            for det in unmatched_detections:
                tracked_objects[next_object_id] = create_tracker(det, current_time)
                current_matched_ids.add(next_object_id)
                next_object_id += 1

        # Update missing trackers
        for obj_id, tracker in list(tracked_objects.items()):
            if obj_id not in current_matched_ids:
                tracker["missing_frames"] += 1
                if tracker["missing_frames"] > MAX_MISSING_FRAMES:
                    del tracked_objects[obj_id]

        # Collect objects ready for announcement
        new_objects = []
        moved_objects = []
        
        for obj_id, tracker in tracked_objects.items():
            # Initial announcement after stable detection
            if not tracker["announced"] and tracker["stable_frames"] >= MIN_STABLE_FRAMES:
                new_objects.append(tracker["last_obj"])
                tracker["announced"] = True
                tracker["last_announced_pos"] = tracker["position"]
            
            # Movement announcement
            elif tracker["announced"] and tracker["movement_frames"] >= MIN_MOVE_FRAMES:
                if tracker["position"] != tracker["last_announced_pos"]:
                    moved_objects.append(tracker["last_obj"])
                    tracker["last_announced_pos"] = tracker["position"]
                    tracker["movement_frames"] = 0

        # Handle TTS intelligently
        if new_objects or moved_objects:
            current_speech_objects = set(obj["label"] for obj in new_objects + moved_objects)
            
            # Only interrupt TTS if we're talking about objects that just moved
            should_interrupt = False
            if tts_thread and tts_thread.is_alive():
                # Interrupt if the moving object is being mentioned in current TTS
                if current_speech_objects & last_tts_objects:
                    should_interrupt = True
            
            if should_interrupt:
                stop_speech()
                if tts_thread:
                    tts_thread.join(timeout=0.3)
            
            # Build and speak combined message
            speech = build_detection_speech(new_objects, moved_objects)
            last_tts_objects = current_speech_objects
            
            tts_thread = threading.Thread(target=speak_text, args=[speech], daemon=True)
            register_tts_thread(tts_thread)
            tts_thread.start()

        time.sleep(0.1)

    state.in_detection = False

def create_tracker(detection, current_time):
    """Initialize a new object tracker"""
    return {
        "label": detection["obj"]["label"],
        "bbox": detection["bbox"],
        "position": (detection["cx"], detection["cy"]),
        "first_seen": current_time,
        "last_seen": current_time,
        "stable_frames": 1,
        "missing_frames": 0,
        "movement_frames": 0,
        "announced": False,
        "last_announced_pos": None,
        "last_obj": detection["obj"]
    }

def update_tracker(tracker, detection, current_time, move_threshold, min_move_frames):
    """Update existing tracker with new detection"""
    # Calculate movement
    move_distance = math.hypot(detection["cx"] - tracker["position"][0],
                              detection["cy"] - tracker["position"][1])
    
    # Update tracker data
    old_position = tracker["last_obj"]["position"]  # Store old position description
    tracker["bbox"] = detection["bbox"]
    tracker["position"] = (detection["cx"], detection["cy"])
    tracker["last_seen"] = current_time
    tracker["missing_frames"] = 0
    tracker["last_obj"] = detection["obj"]
    
    # Track stability and movement
    if move_distance > move_threshold:
        tracker["movement_frames"] += 1
        tracker["stable_frames"] = 0
    else:
        tracker["stable_frames"] += 1
        # DON'T decrement movement_frames - let it accumulate
    
    # Check if position description changed (different region)
    new_position = detection["obj"]["position"]
    if tracker["announced"] and old_position != new_position:
        # Position description changed - force movement announcement
        tracker["movement_frames"] = min_move_frames  # Set to threshold

def build_detection_speech(new_objects, moved_objects):
    """Build natural speech from detected objects"""
    parts = []
    
    # Group by label to handle multiples
    new_by_label = defaultdict(list)
    moved_by_label = defaultdict(list)
    
    for obj in new_objects:
        new_by_label[obj["label"]].append(obj)
    for obj in moved_objects:
        moved_by_label[obj["label"]].append(obj)
    
    # Announce new objects
    for label, objs in new_by_label.items():
        count = len(objs)
        label_name = "bottles" if count > 1 and label == "bottle" else label
        if count > 1:
            label_name = label + "s" if not label.endswith("s") else label
        
        for obj in objs:
            position = obj["position"]
            depth = obj["depth_category"]
            if count > 1:
                parts.append(f"{label} {position}, {depth}")
            else:
                parts.append(f"{label} is {position}, {depth}")
    
    # Announce moved objects
    for label, objs in moved_by_label.items():
        for obj in objs:
            position = obj["position"]
            depth = obj["depth_category"]
            parts.append(f"{label} moved to {position}, {depth}")
    
    return ". ".join(parts)

def object_location(cap, yolo_model, midas, transform, initial_command):
    """Location mode: continuous object detection until cancelled"""
    
    from resource_manager import is_shutting_down  # Add this import
    
    command = initial_command
    first_iteration = True
    
    while not state.cancel_mode.is_set():
        # CHECK FOR SHUTDOWN
        if is_shutting_down():
            return
            
        if not first_iteration:
            continue_mode = wait_for_mic_in_mode()
            if not continue_mode:
                break
            
            if is_shutting_down():  # Check after waiting
                return
                
            command = get_voice_input(duration=5)
        
        if is_shutting_down():  # Check after voice input
            return
        
        # Classify requested object
        class_id = classify_request(command)

        if first_iteration and class_id == "80":
            print("Trying to locate your object but it is not supported")
            speak_text("Trying to locate your object but it is not supported")
            first_iteration = False
            continue
        elif class_id == "80":
            print("Requested object is not supported")
            speak_text("Requested object is not supported")
            continue
        
        class_name_string = [yolo_model.names[int(i)] for i in class_id]
        
        print(f"Locating {class_name_string}")
        speak_text(f"Locating {class_name_string}")
        
        # Run detection
        detection_loop(cap, yolo_model, midas, transform, class_id, class_name_string)
        reset_state()
        
        if state.cancel_mode.is_set() or is_shutting_down():  # Check shutdown here too
            break
        
        first_iteration = False  # Add this line - was missing!
    
    reset_mode_state()
    if not is_shutting_down():  # Only speak if not shutting down
        print("Exited Mode 1")
        speak_text("Exited Mode 1")
    
    reset_mode_state()
    print("Exited Mode 1")
    speak_text("Exited Mode 1")
