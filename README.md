# DeepGuard AI – Explainable Deepfake Detection System

A SaaS-style React + FastAPI application for uploading images and videos, running live Vision Transformer (ViT) deepfake detection with Explainable AI (Grad-CAM / gradient saliency overlays), browsing forensic audit history, and downloading PDF reports.

## Run (PowerShell)

1. Navigate to the project root:
   ```powershell
   Set-Location "C:\Users\POLLA VISHNU VARDHAN\OneDrive\Desktop\ML PROJECT\ML PROJECT"
   ```
2. Start the FastAPI backend:
   ```powershell
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
3. In a second PowerShell window, start the React frontend:
   ```powershell
   Set-Location "C:\Users\POLLA VISHNU VARDHAN\OneDrive\Desktop\ML PROJECT\ML PROJECT"
   npm run dev
   ```
4. Open `http://localhost:5173` (API docs: `http://localhost:8000/docs`).

Optional: override the backend URL on the frontend via `VITE_API_URL` and override the Hugging Face model via `DEEPGUARD_MODEL_ID`.

## Features

- Live pretrained ViT deepfake classification (`dima806/deepfake_vs_real_image_detection`, fallback `prithivMLmods/Deep-Fake-Detector-v2-Model`) with safe demo fallback if offline
- OpenCV Haar Cascade frontal face detection & 20%-padded cropping
- Explainable AI `COLORMAP_JET` Grad-CAM / gradient saliency heatmaps served under `/media/heatmaps/`
- Spatial region attribution scores & multi-frame video sampling (up to 15 frames)
- SaaS glassmorphic UI with Poppins typography, live DB-driven Recharts analytics, record inspection modal, and PDF report export
- SQLite persistence (`database/deepguard.db`) with automatic schema migration

Terminal 1 — Backend (FastAPI)
powershell
Set-Location "C:\Users\Nithya\OneDrive\Desktop\ML PROJECT FINAL\ML PROJECT\ML PROJECT"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000


Frontend (React / Vite)
powershell
Set-Location "C:\Users\Nithya\OneDrive\Desktop\ML PROJECT FINAL\ML PROJECT\ML PROJECT"
npm run dev