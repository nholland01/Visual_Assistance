import time, threading, cv2, math

from pynput import keyboard
from collections import defaultdict

from objectify import classify_request
from vision import fuse_yolo_midas
from speechrecog import get_voice_input
from googleTTS import speak_text_threaded, stop_speech
from resource_manager import register_tts_thread, register_model, is_shutting_down
from appstate import reset_state, reset_mode_state, wait_for_m_in_mode, state
from vision import setup_yolo, setup_midas
from intermediary_frames import idle_mode

def detection_loop(cap, yolo_model, midas, transform, class_id, class_name_string):
    """Enhanced detection loop with proper multi-object tracking and TTS management"""
    
    state.in_detection = True
    state.stop_requested.clear()

    print(f"\nDetecting {class_name_string}. Press 'm' for mic, 'c' to exit mode.")

    # Tracking state
    tracked_objects = {}
    next_object_id = 0
    tts_thread = None
    last_tts_objects = set()
    
    # Tuning parameters
    MATCH_DISTANCE = 80
    MIN_STABLE_FRAMES = 3
    MAX_MISSING_FRAMES = 5
    MOVEMENT_THRESHOLD = 40
    MIN_MOVE_FRAMES = 3

    # clear m_press for the object_location loop
    state.m_press.clear()

    while not state.stop_requested.is_set() and not state.cancel_mode.is_set() and not is_shutting_down() and not state.m_press.is_set():
        ret, frame = cap.read()
        if not ret:
            print("Camera error")
            break

        for _ in range(3):
            cap.grab()

        objects = fuse_yolo_midas(
            frame, yolo_model, midas, transform, class_name_string, class_id=class_id
        )

        cv2.imshow("Detection", frame)
        cv2.waitKey(1)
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
            
            tts_thread = threading.Thread(target=speak_text_threaded, args=[speech], daemon=True)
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

def object_location(cap, command):
    """Location mode: continuous object detection until cancelled"""
    
    speak_text_threaded("Just a moment.")

    # Load models
    print("Loading models...")
    yolo_model, _ = setup_yolo("yolo11n.pt")
    midas, transform = setup_midas("MiDaS_small")

    # loop initializations
    first_iteration = True
    state.m_press.clear()
    class_id = classify_request(command)
    
    try:
        while not state.cancel_mode.is_set() and not is_shutting_down():
            if state.m_press.is_set() and not first_iteration:
                command = get_voice_input(duration=5)
                class_id = classify_request(command)
                state.m_press.clear()

            if first_iteration and class_id == "80":
                print("Trying to locate your object but it is not supported")
                speak_text_threaded("Trying to locate your object but it is not supported")
                first_iteration = False
                state.cancel_mode.set()
                continue

            elif class_id == "80":
                print("Requested object is not supported")
                speak_text_threaded("Requested object is not supported")
                idle_mode(cap)
                continue
            
            class_name_string = [yolo_model.names[int(i)] for i in class_id]
            
            print(f"Locating {class_name_string}")
            speak_text_threaded(f"Locating {class_name_string}")
            
            # Run detection
            detection_loop(cap, yolo_model, midas, transform, class_id, class_name_string)
            reset_state()
            
            if state.cancel_mode.is_set() or is_shutting_down():
                break
            
            first_iteration = False
    finally:
        # Clean up YOLO and Midas
        del yolo_model
        del midas
        del transform
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        reset_mode_state()
        if not is_shutting_down():  # Only speak if not shutting down
            print("Exited Object Detection Mode.")
            speak_text_threaded("Exited Object Detection Mode.")