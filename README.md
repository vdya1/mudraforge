# MudraForge — Forge Your Own Gestures

MudraForge is an offline, CPU-only Python desktop application and local Streamlit dashboard for user-trainable hand-gesture control. Using a standard laptop webcam and MediaPipe Hands, it converts 21 3D hand landmarks into a translation-, scale-, and handedness-invariant 63-feature vector, classifies them with scikit-learn models, stabilizes predictions with temporal smoothing, and executes safety-gated desktop actions—highlighted by a dedicated **Presentation Mode** for controlling PowerPoint, Google Slides, and PDF slideshows.

**Status:** Core pipeline, Presentation Mode, Dashboard, Quality Checks, and Evaluation suite implemented.

---

## System Architecture

```mermaid
flowchart LR
    A["Webcam Frame (640x480)"] --> B["Mirror Flip + BGR to RGB"]
    B --> C["MediaPipe Hands (21x3 Landmarks)"]
    C --> D["normalize_landmarks (63-D Vector)"]
    D --> E["StandardScaler + Scikit-Learn Classifier"]
    E --> F["PredictionSmoother (7-frame window, >=5 votes)"]
    F --> G["ActionController (DISARMED / Dry-Run Safety)"]
    G --> H["OS Actions (Right/Left, Media, Volume, Scroll, Screenshot)"]
    D -. "63-D vectors only (no video saved)" .-> I["data/gestures.csv"]
    I --> J["Trainer & Archive Rollback (models/best_model.joblib)"]
```

---

## Repository Structure

```text
mudraforge/
├── .streamlit/config.toml    # Material Design 3-inspired theme tokens
├── app.py                    # Live gesture controller (--dry-run, --live, --presentation)
├── dashboard.py              # Local Streamlit dashboard (st.navigation)
├── requirements.txt          # Pinned dependencies (CPU-only)
├── config/
│   ├── mapping.json          # 'default' and 'presentation' gesture-to-action profiles
│   └── settings.json         # Smoothing, safety timer, and camera thresholds
├── data/
│   └── gestures.csv          # Recorded 63-D feature vectors (label, session_id, f0..f62)
├── models/
│   ├── best_model.joblib     # Winning classifier artifact + metadata
│   └── archive/              # Timestamped backups for instant model rollback
├── results/                  # model_comparison.csv, confusion matrices, events.csv, benchmarks
├── screenshots/              # Desktop screenshots saved only on explicit screenshot action
├── docs/
│   └── demo_script.md        # 3-minute live viva & presentation-control demo script
├── src/
│   ├── hand_tracker.py       # MediaPipe Hands wrapper + Windows CAP_DSHOW camera helper
│   ├── features.py           # Wrist-relative, handedness-aligned, scale-invariant 63-D vector
│   ├── settings.py           # Validated Settings dataclass & JSON persistence
│   ├── recorder.py           # Webcam gesture recorder & dataset management
│   ├── trainer.py            # 4-model comparison (GroupShuffleSplit/GroupKFold) & rollback
│   ├── recognizer.py         # Model inference & PredictionSmoother
│   ├── actions.py            # Safe ActionController (DISARMED/dry-run defaults, pycaw/pyautogui)
│   ├── events.py             # CSV logger for results/events.csv
│   ├── hud.py                # OpenCV translucent HUD & compact Presentation HUD
│   └── gesture_quality.py    # Sample sufficiency, centroid similarity, & confusion checks
├── ui/
│   ├── theme.py              # CSS variables, typography, light/dark support
│   ├── components.py         # Stat tiles, chips, cards, stepper, empty states, traffic lights
│   ├── process_manager.py    # Subprocess launcher for app.py
│   └── pages/                # Home, Live control, Gestures, Add gesture, Train, Eval, Settings, Help
├── scripts/
│   ├── check_env.py          # Python, dependency, and webcam diagnostic check
│   ├── demo_tracking.py      # Phase 1 skeleton & FPS preview
│   ├── record_gestures.py    # CLI gesture recorder
│   ├── data_summary.py       # Dataset readiness summary
│   ├── train_models.py       # CLI model trainer & --rollback
│   ├── live_accuracy_test.py # 20-trial-per-gesture live accuracy evaluation
│   ├── evaluate_latency.py   # Per-stage mean/p95 latency & FPS benchmark
│   ├── false_trigger_test.py # 60-second resting-hand false-trigger test
│   └── run_ablations.py      # Controlled ablation comparisons
└── tests/                    # Automated pytest unit & UI tests
```

---

## Installation

### Windows (Primary Platform)
```cmd
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py --no-camera
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py --no-camera
```

---

## How to Run

### 1. Launch the Streamlit Dashboard (Recommended)
```bash
streamlit run dashboard.py
```
Use the dashboard to record gestures with the **5-step Add Gesture wizard**, inspect quality checks, train & compare models, edit mappings, and launch live or presentation mode.

### 2. Record & Train via CLI (Optional)
```bash
python scripts/record_gestures.py --all-defaults --sessions 3
python scripts/data_summary.py
python scripts/train_models.py
```

### 3. Run the Live Controller
- **Safe dry-run mode (default — prints/logs actions without pressing keys):**
  ```bash
  python app.py
  ```
- **Live desktop control mode:**
  ```bash
  python app.py --live
  ```
- **Presentation Mode (PowerPoint / Google Slides / PDF):**
  ```bash
  python app.py --presentation --live
  ```
  1. Press **F5** in PowerPoint (or Present in Google Slides) so the slideshow has keyboard focus.
  2. Hold **`open_palm`** for **1.5s** to **ARM** (or press **`a`**).
  3. Show **`point`** for **Next slide** (`Right` arrow) and **`peace`** for **Previous slide** (`Left` arrow).
  4. Press **`q`** or **`ESC`** inside the corner preview window to quit.

### 4. Run Tests & Evaluation Benchmarks
```bash
pytest -v
python scripts/evaluate_latency.py --frames 100
python scripts/false_trigger_test.py --duration 60
python scripts/live_accuracy_test.py --trials 20
```

---

## Troubleshooting

- **Camera fails to open:** Close Zoom/Teams/browser tabs using your webcam, or pass `--camera 1`. On Windows, `open_camera()` tries `cv2.CAP_DSHOW` first and automatically falls back to the default backend.
- **No trained model found:** Record at least 2 gesture classes (including `neutral`) and run `python scripts/train_models.py` or use **Train and compare** in the dashboard.
- **Slides do not advance in Presentation Mode:** Ensure you launched with `--live` (not dry-run), hold `open_palm` for 1.5s until the pill turns green **ARMED**, and click your PowerPoint/Slides window so it holds OS focus.
- **False triggers when hand is relaxed:** Record more `neutral` samples across varied angles, or increase `min_votes` / `min_confidence` on the **Settings** page.
- **New gesture lowers accuracy:** Use **Rollback** on **Train and compare** (or `python scripts/train_models.py --rollback`) to restore the previous `models/best_model.joblib`.

---

## Privacy Note
Webcam video frames are processed strictly in RAM and are **never** written to disk. Only anonymized 63-element normalized landmark vectors are stored in `data/gestures.csv`.

## Results

*(Populate this section after running `train_models.py`, `evaluate_latency.py`, `false_trigger_test.py`, and `live_accuracy_test.py` on your hardware—see `results/`.)*

## Related Work

## Future Scope
