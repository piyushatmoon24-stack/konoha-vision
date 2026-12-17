<div align="center">

# KONOHA VISION
### 3D Pixelette Byakugan Obstacle Radar & Assistive Navigation Studio

<p>
  <img src="https://img.shields.io/badge/Model-RF--DETR%20Small-FF6B1A?style=for-the-badge" alt="RF-DETR Small" />
  <img src="https://img.shields.io/badge/mAP-77.73%25-1F7A4C?style=for-the-badge" alt="mAP 77.73%" />
  <img src="https://img.shields.io/badge/Precision-85.00%25-6D5BD0?style=for-the-badge" alt="Precision 85.00%" />
  <img src="https://img.shields.io/badge/Platform-PC%20%7C%20Android%20%7C%20iOS-F59E0B?style=for-the-badge" alt="Cross Platform" />
</p>

**Real-time 8-class indoor & outdoor obstacle detection powered by Roboflow RF-DETR Small — wrapped in a living 3D Pixelette Naruto sensory experience with spatial radar & voice guidance.**

<br />

<img src="docs/preview.png" alt="Konoha Vision UI Preview" width="90%" />

</div>

---

## Why Konoha Vision?

Traditional mobility aids only detect obstacles on physical contact. **Konoha Vision** acts like an always-alert **Byakugan Sensory Field**, spotting everyday hazards before collision and speaking calm, directional audio warnings (`"Table close ahead"`, `"Person medium on left"`).

### Highlights
- **RF-DETR Small Object Detection:** Custom-trained on **6,016 raw / 10,643 augmented images** (`77.73% mAP`, `85.00% Precision`, `73.30% Recall`) across **8 critical classes**:
  `Person` · `stairs` · `Table` · `Chair` · `door` · `Pole` · `Car` · `Motorcycle`
- **3D Isometric Byakugan Field:** Plots every spotted obstacle onto a tilted 3D voxel sector grid (`LEFT / AHEAD / RIGHT` × `FAR / MED / NEAR`) with automatic `HIGH / MEDIUM / LOW` risk scoring.
- **Living 3D Pixelette World:** Features a free-roaming 3D pixel-art **Kakashi Hatake** patrolling the Konoha hills (strolling with *Icha Icha*, weaving hand signs, and unleashing **Chidori** on high-risk hazards), a Naruto Rasengan opening scroll, and an Ichiraku Ramen closing screen.
- **Keep-Alive Low Latency:** Python backend reuses a persistent `requests.Session()` TLS pool with `512px` client-side frame downscaling (~11 ms server-side ONNX execution).
- **Portable Everywhere:** Works on **Desktop, Android, and iOS Safari** (photo capture + live camera + Web Speech API voice alerts).

---

## Model & Spatial Logic

| Metric / Rule | Specification |
| :--- | :--- |
| **Architecture** | `RF-DETR Small` (`ONNX FP32` via Roboflow Serverless) |
| **Dataset (v3)** | `10,643` images (`8,854` Train · `1,199` Valid · `590` Test) |
| **Horizontal Zones** | `Left` (`< 35%`) · `Ahead` (`35%–65%`) · `Right` (`> 65%`) |
| **Proximity Levels** | `Close` (`≥ 22%` area) · `Medium` (`6%–22%`) · `Far` (`< 6%`) |
| **Voice Guidance** | Browser `speechSynthesis` with 3.8s cooldown & animated equalizer |

---

## Run Locally (API Key Safely Hidden in `.env`)

1. **Clone & enter the folder:**
   ```bash
   git clone https://github.com/<YOUR_USERNAME>/konoha-vision.git
   cd konoha-vision
   ```
2. **Install dependency:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Add your private `.env` file** (ignored by Git):
   ```bash
   cp .env.example .env
   # Edit .env and paste your Roboflow key:
   # ROBOFLOW_API_KEY=your_actual_key_here
   ```
4. **Launch Konoha Vision:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:8501` on PC (or the printed LAN URL on mobile).

---

## Deploy on Render (24/7 HTTPS)

1. Push this repo to GitHub (`.env` is excluded by `.gitignore` so your API key stays private).
2. On [Render](https://render.com), click **New + → Web Service** and connect `konoha-vision`.
3. Set **Build Command:** `pip install -r requirements.txt` and **Start Command:** `python app.py`.
4. Add **`ROBOFLOW_API_KEY`** under **Environment Variables**.
5. Deploy — you get a live `https://konoha-vision.onrender.com` link that works on **PC, Android, and iPhone**!
