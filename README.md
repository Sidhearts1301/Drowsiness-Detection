# Real-Time Drowsiness Detection System

A Python-based computer vision project that monitors eye movements through a webcam to identify prolonged eye closure and trigger an audio warning.

## Features

- Real-time webcam monitoring
- Facial landmark detection using MediaPipe Face Mesh
- Eye landmark tracking
- Eye Aspect Ratio (EAR) calculation
- Prolonged eye-closure detection
- Audio warning using Windows system sound

## Technologies Used

- Python 3.11
- OpenCV
- MediaPipe
- NumPy
- Winsound

## Project Structure

```text
Drowsiness-Detection/
│
├── src/
│   ├── main.py
│   ├── face_detection.py
│   ├── eye_detection.py
│   ├── drowsiness.py
│   └── alerts.py
│
├── requirements.txt
├── README.md
└── venv/
```

## Installation

1. Clone the repository:

```bash
git clone <your-repository-url>
```

2. Navigate to the project directory:

```bash
cd Drowsiness-Detection
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment on Windows:

```powershell
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Execute the following command from the project root:

```bash
python src/main.py
```

- Ensure your webcam is available.
- The system displays eye measurements and detection status.
- Press **Q** to exit.

## How It Works

1. Captures live video through the webcam.
2. Detects facial landmarks using MediaPipe.
3. Extracts six landmark points for each eye.
4. Calculates the Eye Aspect Ratio (EAR).
5. Monitors consecutive frames with low EAR values.
6. Triggers an audio warning when prolonged eye closure is detected.

## Limitations

- Detection accuracy can vary with lighting, camera quality, and face position.
- EAR thresholds may require calibration.
- This is an experimental project and is not a certified driver-safety system.

## Future Improvements

- Custom audio alerts
- Detection performance optimization
- Configurable EAR thresholds
- Detection of additional fatigue indicators

---

**Developed using Python, OpenCV and MediaPipe.**