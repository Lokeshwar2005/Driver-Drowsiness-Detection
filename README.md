# Driver Drowsiness Detection 🚗💤

A real-time computer vision system that detects driver drowsiness using
facial landmarks, Eye Aspect Ratio (EAR), and Mouth Aspect Ratio (MAR).
The system triggers an alarm when signs of fatigue such as prolonged
eye closure, yawning, or head nodding are detected.

---

## 🔍 Problem Statement
Driver drowsiness is a major cause of road accidents worldwide.
Traditional vehicle-based systems fail to monitor the driver's
physiological state. This project provides a non-intrusive, vision-based
solution using a standard webcam.

---

## 💡 Solution Overview
The system continuously monitors facial behavior using MediaPipe Face
Mesh and computes:
- Eye Aspect Ratio (EAR) → detects eye closure & micro-sleeps
- Mouth Aspect Ratio (MAR) → detects yawning
- Head pose changes → detects nodding

If drowsiness persists for predefined frames, an alarm is triggered.

---

## 🛠️ Tech Stack
- Python
- OpenCV
- MediaPipe Face Mesh
- NumPy
- Threading (for non-blocking alarm)

---

## ⚙️ How It Works
1. Capture real-time webcam frames
2. Detect face & extract 468 landmarks
3. Compute EAR and MAR
4. Apply threshold-based logic
5. Trigger visual + audio alert

---

## 📊 Key Metrics
- EAR < 0.25 for consecutive frames → Drowsy
- MAR > 0.60 for sustained frames → Yawning
- Head tilt beyond threshold → Micro-sleep

---

## ▶️ Installation & Run
```bash
pip install opencv-python mediapipe numpy
python app.py

📈 Results

Real-time performance (20–30 FPS)

Accurate detection of eye closure & yawning

Lightweight and runs on basic hardware

🚧 Limitations

Reduced accuracy in very low lighting

Extreme head rotation affects detection

🔮 Future Enhancements

Night-vision camera support

Deep learning–based fatigue classification

Vehicle sensor integration
