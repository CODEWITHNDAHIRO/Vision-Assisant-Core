import subprocess
import csv
from datetime import datetime
import os
import time
from turtle import title
import cv2
from matplotlib import text
import mediapipe as mp

# Create a logs directory if it doesn't exist
if not os.path.exists('logs'):
    os.makedirs('logs')

def log_gesture(gesture_name):
    file_path = 'logs/usage_stats.csv'
    file_exists = os.path.isfile(file_path)
    
    with open(file_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        # Add header if it's a new file
        if not file_exists:
            writer.writerow(['Timestamp', 'Gesture'])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gesture_name])
def notify(title, text):
    """Triggers a native macOS system notification banner."""
    os.system(f"""osascript -e 'display notification "{text}" with title "{title}"'""")

# Initialize MediaPipe Hand Tracking Module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# --- MAIN EXECUTION LOOP ---

# Initialize camera feed (0 is usually the native FaceTime HD Camera)
cap = cv2.VideoCapture(0)

# State Machine tracking variables for Privacy Guard
standby_mode = False
last_seen_time = time.time()
STANDBY_THRESHOLD = 5.0 # Seconds before dimming system power

print("🚀 Vision Assistant Core Active. Press 'q' in the view window to exit safely.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab hardware camera frame.")
        break
        
    # Flip the frame horizontally for a intuitive selfie-view mirror experience
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    # MediaPipe requires RGB format, OpenCV defaults to BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    # Check if hand landmarks are captured in the frame
    if results.multi_hand_landmarks:
        # Reset the idle timer because a hand is actively present
        last_seen_time = time.time()
        
        # If waking up from standby mode, send a system alert
        if standby_mode:
            notify("Vision Assistant Engine", "System Awake - Core Resumed")
            standby_mode = False
            
        for hand_landmarks in results.multi_hand_landmarks:
            # Render visual landmarks over the video feed window
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Extract coordinates for Thumb Tip (4) and Index Tip (8)
            thumb = hand_landmarks.landmark[4]
            index = hand_landmarks.landmark[8]
            
            # Calculate 2D Euclidean distance between thumb and index finger tips
            distance = ((thumb.x - index.x)**2 + (thumb.y - index.y)**2)**0.5
            
            # Map distance raw decimal scale into a clean 0-100 master system volume range
            # Adjust the 0.05 (pinch) and 500 multiplier based on your camera reach comfort
            vol = int((distance - 0.05) * 500)
            vol = max(0, min(100, vol)) # Bounds enforcement
            
            # Execute AppleScript to bind value directly to native macOS volume controller
            subprocess.run(["osascript", "-e", f"set volume output volume {vol}"])
            
            # Log telemetry record data locally
            log_gesture("Volume Control Adjustment")
            
    else:
        # Calculate how long the frame area has been empty
        idle_duration = time.time() - last_seen_time
        
        if idle_duration > STANDBY_THRESHOLD and not standby_mode:
            notify("Vision Assistant Engine", "Entering Power-Saving Standby Mode")
            standby_mode = True
            
    # --- VISUAL FEED GRAPHICS CONTROLLER ---
    if standby_mode:
        # Visual Privacy Guard: Create a heavily dimmed, dark overlay screen state
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.putText(frame, "PRIVACY GUARD STANDBY", (int(w/4), int(h/2)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        # Active HUD UI Elements displaying tracking bounds context data
        cv2.putText(frame, "ACTIVE RUNNING MODE", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display window rendering frame buffer output strings
    cv2.imshow('Vision Assistant Core UI', frame)
    
    # Safe manual engine break out condition checking key code triggers
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Safely close internal hardware pipelines and release handles cleanly
cap.release()
cv2.destroyAllWindows()
print(" System pipelines released safely. Core down.")
