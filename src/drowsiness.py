
# EAR threshold
EAR_THRESHOLD = 0.21

# Number of consecutive frames required
CONSECUTIVE_FRAMES = 30


def detect_drowsiness(ear, counter):

    if ear < EAR_THRESHOLD:
        counter += 1
    else:
        counter = 0

    if counter >= CONSECUTIVE_FRAMES:
        status = "DROWSINESS DETECTED"
    else:
        status = "ALERT"

    return counter, status
