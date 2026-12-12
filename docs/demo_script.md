# MudraForge — 3-Minute Live Demo Script

**Goal:** Demonstrate an offline, safety-first, user-trainable gesture system that controls a PowerPoint presentation and lets a user add a brand-new gesture live without writing code.

---

### Pre-Demo Checklist (Before Judges Arrive)
1. Activate `venv` and verify `pytest` passes.
2. Have **PowerPoint** (or Google Slides / PDF) open in the background with a 4–5 slide deck ready.
3. Have **MudraForge Dashboard** open in the browser (`streamlit run dashboard.py`) on the **Home** page.
4. Confirm good front lighting and that your default gestures (`open_palm`, `point`, `peace`, `fist`, `thumbs_up`, `neutral`) are trained.

---

### 0:00 – 0:45 | Introduction, Pipeline & Safety Model
- **Say:** *"Hi, this is MudraForge — 'Forge your own gestures.' Unlike fixed-gesture apps, users record their own gestures, verify quality, and retrain in seconds—100% offline on a laptop CPU, with zero video ever saved."*
- **Point to Home page stat tiles:** Show real model name, recorded gesture count, active profile, and last evaluation accuracy.
- **Explain the pipeline in one sentence:** Webcam (mirrored) → MediaPipe 21 landmarks → wrist-relative & scale-invariant 63-feature vector → scikit-learn classifier → 7-frame smoother → safety-gated action controller.

---

### 0:45 – 1:45 | Headline Moment 1: Presentation Mode (PowerPoint Control)
1. On **Home**, toggle **"Enable live key presses"** ON in the **Presentation mode** card and click **Start presentation mode**.
2. Switch to PowerPoint and press **F5** to launch the full-screen slideshow (the compact `320×240` preview sits cleanly in the top-right corner without blocking slides).
3. **Demonstrate safety first:** Wave your relaxed hand (`neutral`) — *"Notice nothing moves because we start DISARMED and trained a mandatory `neutral` class."*
4. Hold **`open_palm`** for **1.5 seconds** until the corner pill turns green **✓ ARMED**.
5. Show **`point`** → slide moves **forward** (bottom toast: `Next slide`). Show **`peace`** → slide moves **backward** (toast: `Previous slide`).
6. Press **ESC** to exit slideshow and **`q`** on the preview window to close cleanly.

---

### 1:45 – 2:40 | Headline Moment 2: Live Add-a-Gesture Wizard (Zero Code)
1. In the dashboard, click **Add gesture**.
2. **Step 1 (Name & action):** Type e.g. `ok_sign`, pick **Play / Pause** (or **Next slide**), show the live chip preview, and click **Next**.
3. **Step 2 (Record):** Click **Open camera and record**; hold the pose across the countdown while the dashboard progress bar updates live from `data/gestures.csv`. *(Tip: for a 3-minute slot, set samples slider to `75`–`100` for speed, or record 2 quick rounds.)*
4. **Step 3 (Quality check):** Show the 3 traffic-light cards (sample sufficiency + centroid distance naming the closest existing gesture).
5. **Step 4 (Train):** Click **Train models now** — show the winning model, accuracy delta vs the previous model, and point out the **Rollback** safety button.
6. **Step 5 (Test & save):** Click **Test in dry-run**, arm with `open_palm`, trigger `ok_sign` to show the safe `[DRY-RUN]` toast without pressing keys, then click **Save mapping**.

---

### 2:40 – 3:00 | Honest Evaluation & Wrap-Up
- Open **Evaluation** and **Train and compare** briefly:
  - Highlight session-based `GroupShuffleSplit` & `GroupKFold` (preventing frame-level data leakage), confusion matrix heatmaps, latency/FPS, and false-trigger testing.
  - Mention privacy: *"Only 63-number vectors are stored—never video."*

---

### Emergency Backup Plan
- **If webcam lighting is poor in the room:** Switch to **Dry-run** mode on **Live control**, toggle arming with key **`a`**, and show real event logging in `results/events.csv`.
- **If a newly recorded gesture hurts accuracy:** Click **Rollback to previous model** on Step 4 or **Train and compare** to restore the previous model in 1 click.
