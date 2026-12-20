# VisionSign

VisionSign is a real-time Indian Sign Language (ISL) interpreter built with Python, OpenCV, MediaPipe, and TensorFlow/Keras. It uses your webcam to track hand and body landmarks, feeds those sequences into an LSTM neural network, and displays the predicted sign in a clean dark-mode desktop UI.

## What's Inside

- `main.py` — Runs the live webcam interpreter and CustomTkinter UI.
- `collect_data.py` — Records your own gesture sequences using MediaPipe and saves them to `data/`.
- `train_model.py` — Trains the LSTM model on everything in `data/` and saves the weights (`visionsign_model.h5`), label map (`visionsign_label_map.json`), and preprocessing stats (`visionsign_preprocess.npz`).
- `visionsign/` — Core modules for landmark extraction, data handling, model building, and UI.
- `data/` — Recorded gesture sequences (`.npy` files) and `label_map.json`.

## Setup

Both macOS and Windows work best with **Python 3.11** (MediaPipe and TensorFlow 2.15 don't play nicely with newer Python versions).

### macOS (Apple Silicon / M1–M3)

1. Install Python 3.11 and Tkinter support via Homebrew:
   ```bash
   brew install python@3.11 python-tk@3.11
   ```

2. Clone the repo and enter the folder:
   ```bash
   git clone [https://github.com/NonDarshan/VisionSign.git](https://github.com/NonDarshan/VisionSign.git)
   cd VisionSign
   ```

3. Create and activate a virtual environment:
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

4. Install the exact working package versions for Apple Silicon:
   ```bash
   pip install tensorflow-macos==2.15.0 jax==0.4.23 jaxlib==0.4.23 ml_dtypes==0.2.0 numpy==1.26.4 opencv-python==4.9.0.80 mediapipe==0.10.14 customtkinter
   ```

### Windows

1. Download and install **Python 3.11** from [python.org](https://www.python.org/downloads/) (check **"Add Python to PATH"** during installation; Tkinter is included by default on Windows).

2. Clone the repo and enter the folder:
   ```bash
   git clone [https://github.com/NonDarshan/VisionSign.git](https://github.com/NonDarshan/VisionSign.git)
   cd VisionSign
   ```

3. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

4. Install the dependencies:
   ```bash
   pip install tensorflow==2.15.0 numpy==1.26.4 opencv-python==4.9.0.80 mediapipe==0.10.14 customtkinter
   ```

## How to Use

### 1. Run the Live Interpreter

If you already have the trained `visionsign_model.h5` file, just run:

```bash
python main.py --camera-index 0 --confidence-threshold 0.40 --stable-frames 4 --cooldown-frames 15
```

- `--confidence-threshold` — Minimum confidence (`0.0` to `1.0`) needed before showing a sign. Lower is faster; higher is less noisy.
- `--stable-frames` — How many consecutive frames the same sign must be detected before it updates the output.
- `--cooldown-frames` — Pause (in frames) between consecutive outputs.

*(On macOS, if `python` isn't found, use `python3` instead.)*

### 2. Record Your Own Signs

To record new gesture sequences into `data/`:

```bash
python collect_data.py \
  --signs "namaste,hello,thanks,no,hug,blank" \
  --samples-per-sign 30 \
  --sequence-length 30 \
  --camera-index 0 \
  --data-dir data
```

- Include a `blank` class where you just sit still or move naturally with no sign—this keeps the model from guessing random words when you aren't signing.
- Make sure `data/label_map.json` lists **all** the folders inside `data/` before you train, otherwise the training script will ignore any folder missing from the file.

### 3. Retrain the Model

After adding or recording signs, retrain on the full dataset:

```bash
python train_model.py --data-dir data --epochs 30
```

Watch the terminal output at the start—it should print `classes=<number of folders>` matching everything in `data/label_map.json`. If accuracy feels low with more signs, bump `--epochs` to `50`.

## Notes

- If you hit a `ModuleNotFoundError: No module named '_tkinter'` on macOS, run `brew install python-tk@3.11` and restart your terminal.
- On macOS, make sure your terminal/IDE has **Camera** permission enabled under *System Settings → Privacy & Security → Camera*.
