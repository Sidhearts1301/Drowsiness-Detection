
import cv2
import mediapipe as mp
import math
import time

from drowsiness import detect_drowsiness
from alerts import start_alert, stop_alert


# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh

# Eye landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


# ---------------------------------
# EAR CALCULATION
# ---------------------------------

def calculate_distance(point1, point2):
    return math.dist(point1, point2)


def calculate_ear(eye_points):

    vertical_1 = calculate_distance(
        eye_points[1], eye_points[5]
    )

    vertical_2 = calculate_distance(
        eye_points[2], eye_points[4]
    )

    horizontal = calculate_distance(
        eye_points[0], eye_points[3]
    )

    if horizontal == 0:
        return 0.0

    return (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)


# ---------------------------------
# DASHBOARD DESIGN
# ---------------------------------

def draw_dashboard(frame, left_ear, right_ear,
                   average_ear, status, fps, face_detected):

    h, w, _ = frame.shape

    # Dashboard panel dimensions
    panel_width = 390
    panel_height = 270

    # Create semi-transparent dark panel
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (15, 15),
        (panel_width, panel_height),
        (20, 25, 35),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.85,
        frame,
        0.15,
        0,
        frame
    )

    # Accent line
    cv2.rectangle(
        frame,
        (15, 15),
        (panel_width, 20),
        (255, 180, 0),
        -1
    )

    # Dashboard title
    cv2.putText(
        frame,
        "DROWSINESS MONITOR",
        (30, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    # Divider
    cv2.line(
        frame,
        (30, 70),
        (panel_width - 20, 70),
        (90, 90, 90),
        1
    )

    # Eye measurements
    cv2.putText(
        frame,
        f"LEFT EYE       {left_ear:.3f}",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 220, 255),
        2
    )

    cv2.putText(
        frame,
        f"RIGHT EYE      {right_ear:.3f}",
        (30, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 220, 255),
        2
    )

    cv2.putText(
        frame,
        f"AVERAGE EAR    {average_ear:.3f}",
        (30, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # Status colors
    if status == "DROWSINESS DETECTED":
        status_color = (0, 0, 255)
    elif face_detected:
        status_color = (0, 220, 0)
    else:
        status_color = (0, 165, 255)

    # Status background
    cv2.rectangle(
        frame,
        (25, 195),
        (panel_width - 15, 235),
        (45, 45, 45),
        -1
    )

    # Status text
    cv2.putText(
        frame,
        f"STATUS: {status}",
        (35, 222),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        2
    )

    # FPS information
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (30, 258),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1
    )

    # Face detection information
    face_text = (
        "FACE: DETECTED"
        if face_detected
        else "FACE: NOT DETECTED"
    )

    cv2.putText(
        frame,
        face_text,
        (175, 258),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        status_color,
        1
    )

    return frame


# ---------------------------------
# MAIN EYE DETECTION
# ---------------------------------

def run_eye_detection():

    counter = 0
    previous_status = "ALERT"

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    # Request HD resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Create resizable window
    window_name = "Real-Time Drowsiness Detection"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        window_name,
        1280,
        720
    )

    previous_time = time.time()

    try:

        with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh:

            while cap.isOpened():

                success, frame = cap.read()

                if not success:
                    print("Unable to read webcam frame.")
                    break

                # FPS calculation
                current_time = time.time()

                elapsed_time = current_time - previous_time

                fps = (
                    1.0 / elapsed_time
                    if elapsed_time > 0
                    else 0
                )

                previous_time = current_time

                h, w, _ = frame.shape

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Process face landmarks
                results = face_mesh.process(rgb_frame)

                face_detected = False

                left_ear = 0.0
                right_ear = 0.0
                average_ear = 0.0

                status = "NO FACE DETECTED"

                if results.multi_face_landmarks:

                    face_detected = True

                    for face_landmarks in results.multi_face_landmarks:

                        eye_ears = []

                        # Extract both eye landmarks
                        for eye in [LEFT_EYE, RIGHT_EYE]:

                            eye_points = []

                            for index in eye:

                                landmark = face_landmarks.landmark[index]

                                x = int(landmark.x * w)
                                y = int(landmark.y * h)

                                eye_points.append((x, y))

                                # Draw eye landmarks
                                cv2.circle(
                                    frame,
                                    (x, y),
                                    3,
                                    (0, 255, 0),
                                    -1
                                )

                            ear = calculate_ear(eye_points)

                            eye_ears.append(ear)

                        # Calculate EAR
                        left_ear = eye_ears[0]
                        right_ear = eye_ears[1]

                        average_ear = (
                            left_ear + right_ear
                        ) / 2.0

                        # Detect drowsiness
                        counter, status = detect_drowsiness(
                            average_ear,
                            counter
                        )

                        # Control audio alert
                        if status == "DROWSINESS DETECTED":

                            if previous_status != status:
                                start_alert()

                        else:

                            stop_alert()

                        previous_status = status

                else:

                    # Reset when face disappears
                    counter = 0

                    stop_alert()

                    previous_status = "ALERT"

                # Draw dashboard
                frame = draw_dashboard(
                    frame,
                    left_ear,
                    right_ear,
                    average_ear,
                    status,
                    fps,
                    face_detected
                )

                # Display frame
                cv2.imshow(
                    window_name,
                    frame
                )

                # Press Q to exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:

        # Stop audio and release resources
        stop_alert()

        cap.release()

        cv2.destroyAllWindows()

        print("Drowsiness Detection System stopped.")


if __name__ == "__main__":
    run_eye_detection()
