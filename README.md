# Doctor Strange AR 🌀✨

An interactive Augmented Reality (AR) experience built with Python, OpenCV, and MediaPipe. This project uses real-time hand tracking to let you cast spells just like Doctor Strange.

## Features

* **Real-time Hand Tracking:** Uses Google's MediaPipe for robust and fast hand gesture recognition.
* **Eye of Agamotto:** Time-manipulation visual effects based on wrist positioning.
* **Sling Ring Portals:** Draw circles in the air to open fiery portals.
* **Eldritch Magic Mandalas:** Summon glowing geometric shields.
* **Mirror Dimension:** Shatter reality with custom visual distortion effects.
* **Sparks & Particles:** A custom particle engine for magical trails and sparks.

## Prerequisites

Make sure you have Python 3.7+ installed. You also need a working webcam.

## Installation

1. **Clone the repository (or download the source):**
   ```bash
   git clone https://github.com/YOUR_USERNAME/strange-ar.git
   cd strange-ar
   ```

2. **(Optional but recommended) Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main application:
```bash
python main.py
```

### Controls

Once the camera window opens, use your hands to cast spells, or use the following keyboard shortcuts to force effects or control the app:

* **[ 1 ]** - Spawn a Portal
* **[ 2 ]** - Summon a Mandala
* **[ 3 ]** - Shatter the Mirror Dimension
* **[ e ]** - Toggle the Eye of Agamotto (Time manipulation)
* **[ c ]** or **[ ESC ]** - Clear all active spells
* **[ s ]** - Take a screenshot (saved to the `screenshots/` folder)
* **[ q ]** - Quit the application

## Project Structure

* `main.py`: The entry point managing the camera loop, HUD, and spell dispatching.
* `gesture_engine.py`: Interprets hand landmarks from MediaPipe into discrete magic gestures.
* `hand_tracker.py`: Wrapper around the MediaPipe Hand Landmarker model.
* `particles.py`: Custom physics engine for the sparks and magical embers.
* `spells/`: Directory containing the logic and rendering for individual spells (Portals, Mandalas, Mirror Dimension).
* `hand_landmarker.task`: The pre-trained MediaPipe model used for hand detection.

## Acknowledgements

* Powered by [MediaPipe](https://mediapipe.dev/) and [OpenCV](https://opencv.org/).
