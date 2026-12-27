"""
DeepGuard AI — Multi-Model Forensic Deepfake & AI-Media Detector.

Combines:
1. General AI-Generated Image Detector (`umm-maybe/AI-image-detector`, fallback `Organika/sdxl-detector`)
2. Face-Swap Deepfake Detector (`dima806/deepfake_vs_real_image_detection`) gated by strict Haar face detection
3. Container/EXIF/C2PA Metadata Forensics (without filename inspection) + FFT/Laplacian texture analysis
4. Gradient-based Grad-CAM / saliency heatmap visualization (COLORMAP_JET)
5. Optional Groq (`llama-3.3-70b-versatile`) explanation polishing when `GROQ_API_KEY` is configured
"""

from __future__ import annotations

import logging
import math
import os
import re
import struct
import threading
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

logger = logging.getLogger("deepguard.detector")

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

HEATMAP_DIR = ROOT / "database" / "uploads" / "heatmaps"
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

FACE_MODEL_CANDIDATES = [
    os.getenv("DEEPGUARD_FACE_MODEL_ID") or os.getenv("DEEPGUARD_MODEL_ID") or "dima806/deepfake_vs_real_image_detection",
]

GENERAL_MODEL_CANDIDATES = [
    os.getenv("DEEPGUARD_GENERAL_MODEL_ID") or "umm-maybe/AI-image-detector",
    "Organika/sdxl-detector",
]

DEMO_MODE = "DEMO — trained model not loaded"
LIVE_MODE_PREFIX = "LIVE — Multi-Model ViT Ensemble"
DEMO_EXPLANATION = (
    "The pretrained deepfake detectors are currently unavailable. This fallback "
    "cannot determine whether uploaded media is AI-generated or authentic; "
    "verify network/model cache access and retry."
)

_FAKE_TOKENS = ("fake", "artificial", "ai", "generated", "deepfake", "synthetic", "manipulat", "spoof")
_REAL_TOKENS = ("real", "human", "authentic", "original", "genuine", "realism", "natural")

# Explicit AI provenance/generator assertions searched strictly inside file headers/metadata (never filenames)
_STRONG_AI_METADATA_PATTERNS: tuple[tuple[str, str], ...] = (
    ("trainedalgorithmicmedia", "IPTC trainedAlgorithmicMedia"),
    ("algorithmicmedia", "IPTC algorithmicMedia"),
    ("created by google generative ai", "Google Generative AI C2PA"),
    ("google c2pa", "Google C2PA Media Services"),
    ("synthid", "SynthID Watermark Assertion"),
    ("jumdc2pa", "C2PA JUMBF Manifest"),
    ("c2pa.signature", "C2PA Cryptographic Signature"),
    ("adobe firefly", "Adobe Firefly"),
    ("midjourney", "Midjourney"),
    ("stable diffusion", "Stable Diffusion"),
    ("comfyui", "ComfyUI"),
    ("automatic1111", "Automatic1111"),
    ("dall-e", "DALL-E"),
    ("dall·e", "DALL-E"),
    ("gemini", "Google Gemini"),
    ("imagen", "Google Imagen"),
    ("veo", "Google Veo"),
    ("sora", "OpenAI Sora"),
    ("runway", "Runway Gen"),
    ("kling", "Kling AI"),
    ("luma dream machine", "Luma Dream Machine"),
    ("ideogram", "Ideogram"),
    ("leonardo.ai", "Leonardo AI"),
    ("synthesia", "Synthesia"),
    ("heygen", "HeyGen"),
)


@dataclass
class LoadedModel:
    model_id: str
    processor: Any
    model: Any
    id2label: dict[int, str]
    fake_indices: list[int]
    real_indices: list[int]


@dataclass
class DetectorState:
    loaded: bool = False
    device: str = "cpu"
    face_detector: LoadedModel | None = None
    general_detector: LoadedModel | None = None
    face_cascade: cv2.CascadeClassifier | None = None
    last_error: str | None = None


_STATE = DetectorState()
_LOCK = threading.Lock()


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    """Lazily load and cache the OpenCV Haar Cascade frontal face detector."""
    if _STATE.face_cascade is not None:
        return _STATE.face_cascade
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        logger.warning("Failed to load Haar Cascade from %s", cascade_path)
        return None
    _STATE.face_cascade = cascade
    return cascade


def _normalize_id2label(raw_id2label: dict[Any, str] | None, num_labels: int) -> dict[int, str]:
    normalized: dict[int, str] = {}
    if raw_id2label:
        for k, v in raw_id2label.items():
            normalized[int(k)] = str(v)
    for idx in range(num_labels):
        normalized.setdefault(idx, f"LABEL_{idx}")
    return normalized


def _resolve_class_indices(id2label: dict[int, str]) -> tuple[list[int], list[int]]:
    """
    Inspect model.config.id2label dynamically so REAL vs FAKE indices are never inverted.
    Returns (fake_indices, real_indices).
    """
    fake_indices: list[int] = []
    real_indices: list[int] = []

    for idx, label in sorted(id2label.items()):
        low = label.strip().lower()
        # Check fake tokens with word/substring safety (avoid matching 'ai' inside unrelated words like 'portrait')
        is_fake = any(
            (re.search(r"\bai\b", low) is not None) if tok == "ai" else (tok in low)
            for tok in _FAKE_TOKENS
        )
        is_real = any(tok in low for tok in _REAL_TOKENS)

        if is_fake and not is_real:
            fake_indices.append(idx)
        elif is_real and not is_fake:
            real_indices.append(idx)
        elif is_fake:
            fake_indices.append(idx)

    if not fake_indices and not real_indices and len(id2label) == 2:
        # Generic LABEL_0 / LABEL_1 fallback
        real_indices = [0]
        fake_indices = [1]
    elif not fake_indices:
        fake_indices = [i for i in id2label if i not in real_indices]
    elif not real_indices:
        real_indices = [i for i in id2label if i not in fake_indices]

    return fake_indices, real_indices


def _load_hf_classifier(candidates: list[str], device: str, role: str) -> tuple[LoadedModel | None, str | None]:
    """Load the first available Hugging Face image classifier from candidates (preferring local cache)."""
    errors: list[str] = []
    deduped: list[str] = []
    for c in candidates:
        if c and c not in deduped:
            deduped.append(c)

    for model_id in deduped:
        try:
            logger.info("Loading %s model '%s' on %s...", role, model_id, device)
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            try:
                # Try local cache first with HF_HUB_OFFLINE=1 to prevent background conversion HTTP threads
                os.environ["HF_HUB_OFFLINE"] = "1"
                processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
                model = AutoModelForImageClassification.from_pretrained(model_id, local_files_only=True)
            except Exception:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline
                processor = AutoImageProcessor.from_pretrained(model_id)
                model = AutoModelForImageClassification.from_pretrained(model_id)
            finally:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline

            model.to(device)
            model.eval()
            num_labels = int(getattr(model.config, "num_labels", len(getattr(model.config, "id2label", {}) or {0: "real", 1: "fake"})))
            id2label = _normalize_id2label(getattr(model.config, "id2label", None), num_labels)
            fake_indices, real_indices = _resolve_class_indices(id2label)
            logger.info(
                "Loaded %s '%s' | id2label=%s | fake_indices=%s | real_indices=%s",
                role,
                model_id,
                id2label,
                fake_indices,
                real_indices,
            )
            return LoadedModel(
                model_id=model_id,
                processor=processor,
                model=model,
                id2label=id2label,
                fake_indices=fake_indices,
                real_indices=real_indices,
            ), None
        except Exception as exc:
            msg = f"{model_id}: {exc}"
            logger.warning("Could not load %s model %s", role, msg)
            errors.append(msg)

    return None, " | ".join(errors) if errors else f"No {role} model candidates available"


def load_detector(force_retry: bool = False) -> bool:
    """
    Load both the General AI detector and Face Deepfake detector as thread-safe singletons.
    Returns True if at least one detector loaded cleanly.
    """
    if _STATE.loaded and _STATE.general_detector is not None and _STATE.face_detector is not None:
        return True

    with _LOCK:
        if _STATE.loaded and _STATE.general_detector is not None and _STATE.face_detector is not None:
            return True
        if _STATE.last_error and not force_retry and _STATE.loaded is False:
            return False

        device = "cuda" if torch.cuda.is_available() else "cpu"
        errors: list[str] = []

        if _STATE.general_detector is None:
            gen_mod, gen_err = _load_hf_classifier(GENERAL_MODEL_CANDIDATES, device, "general_ai")
            _STATE.general_detector = gen_mod
            if gen_err:
                errors.append(gen_err)

        if _STATE.face_detector is None:
            face_mod, face_err = _load_hf_classifier(FACE_MODEL_CANDIDATES, device, "face_deepfake")
            _STATE.face_detector = face_mod
            if face_err:
                errors.append(face_err)

        _STATE.device = device
        _STATE.loaded = (_STATE.general_detector is not None) or (_STATE.face_detector is not None)
        _STATE.last_error = " | ".join(errors) if errors else None
        _get_face_cascade()

        if not _STATE.loaded:
            logger.error("All deepfake/AI detector models failed to load: %s", _STATE.last_error)
        return _STATE.loaded


def get_detector_status() -> dict[str, Any]:
    """Return current health/status metadata for /api/health."""
    active_names = [
        m.model_id
        for m in (_STATE.general_detector, _STATE.face_detector)
        if m is not None
    ]
    return {
        "loaded": _STATE.loaded,
        "model_mode": "live" if _STATE.loaded else "demo",
        "model_name": " + ".join(active_names) if active_names else None,
        "general_model": _STATE.general_detector.model_id if _STATE.general_detector else None,
        "face_model": _STATE.face_detector.model_id if _STATE.face_detector else None,
        "device": _STATE.device,
        "error": _STATE.last_error,
    }


def _run_classifier(
    bundle: LoadedModel,
    bgr_image: np.ndarray,
    compute_heatmap: bool = False,
    log_prefix: str = "",
) -> tuple[float, dict[str, float], np.ndarray | None]:
    """
    Run inference with a specific LoadedModel on a BGR image/crop.
    Returns (fake_prob, prob_by_label, saliency_01_or_None).
    Logs raw id2label and softmax probabilities to console.
    """
    rgb_img = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    inputs = bundle.processor(images=pil_img, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(_STATE.device)

    if not compute_heatmap:
        with torch.no_grad():
            outputs = bundle.model(pixel_values=pixel_values)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
        prob_map = {bundle.id2label[i]: round(float(probs[i].item()), 4) for i in range(probs.shape[0])}
        fake_prob = float(sum(probs[i].item() for i in bundle.fake_indices))
        real_prob = float(sum(probs[i].item() for i in bundle.real_indices))
        denom = fake_prob + real_prob
        fake_prob = (fake_prob / denom) if denom > 0 else 0.5
        logger.info(
            "[%s%s] id2label=%s | probs=%s | fake_prob=%.4f",
            log_prefix,
            bundle.model_id,
            bundle.id2label,
            prob_map,
            fake_prob,
        )
        return fake_prob, prob_map, None

    # Gradient-enabled pass for real Grad-CAM / gradient saliency
    pixel_values = pixel_values.clone().detach().requires_grad_(True)
    bundle.model.zero_grad(set_to_none=True)

    use_hidden = True
    try:
        outputs = bundle.model(pixel_values=pixel_values, output_hidden_states=True)
    except TypeError:
        use_hidden = False
        outputs = bundle.model(pixel_values=pixel_values)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1)[0]
    prob_map = {bundle.id2label[i]: round(float(probs[i].item()), 4) for i in range(probs.shape[0])}
    fake_prob = float(sum(probs[i].item() for i in bundle.fake_indices))
    real_prob = float(sum(probs[i].item() for i in bundle.real_indices))
    denom = fake_prob + real_prob
    fake_prob = (fake_prob / denom) if denom > 0 else 0.5

    logger.info(
        "[%s%s] id2label=%s | probs=%s | fake_prob=%.4f (XAI pass)",
        log_prefix,
        bundle.model_id,
        bundle.id2label,
        prob_map,
        fake_prob,
    )

    # Pick the highest-scoring index within the predicted class
    candidate_indices = bundle.fake_indices if fake_prob >= 0.45 else bundle.real_indices
    target_idx = max(candidate_indices, key=lambda idx: float(probs[idx].item()))

    last_hidden = None
    if use_hidden and getattr(outputs, "hidden_states", None):
        last_hidden = outputs.hidden_states[-1]
        if last_hidden.requires_grad:
            last_hidden.retain_grad()

    target_logit = logits[0, target_idx]
    target_logit.backward()

    input_sal = None
    if pixel_values.grad is not None:
        grad_abs = pixel_values.grad[0].detach().abs().cpu().numpy()
        sal = np.sqrt(np.mean(np.square(grad_abs), axis=0))
        input_sal = cv2.GaussianBlur(sal.astype(np.float32), (15, 15), 0)

    patch_cam = None
    if last_hidden is not None and last_hidden.grad is not None:
        acts = last_hidden[0].detach().cpu()
        grads = last_hidden.grad[0].detach().cpu()

        # Support both ViT token sequences (N, D) and Swin/Conv 4D/3D feature maps
        if acts.ndim == 2:
            num_tokens = acts.shape[0]
            spatial_start = None
            grid_side = int(round(math.sqrt(num_tokens)))
            if grid_side * grid_side == num_tokens:
                spatial_start = 0
            else:
                grid_side = int(round(math.sqrt(max(0, num_tokens - 1))))
                if num_tokens > 1 and grid_side * grid_side == num_tokens - 1:
                    spatial_start = 1
            if spatial_start is not None and grid_side >= 4:
                acts_sp = acts[spatial_start:]
                grads_sp = grads[spatial_start:]
                weights = grads_sp.mean(dim=0, keepdim=True)
                cam_tokens = torch.relu((acts_sp * weights).sum(dim=-1))
                cam_grid = cam_tokens.reshape(grid_side, grid_side).numpy().astype(np.float32)
                if float(cam_grid.max()) <= 1e-8:
                    cam_grid = torch.abs((acts_sp * grads_sp).sum(dim=-1)).reshape(grid_side, grid_side).numpy().astype(np.float32)
                patch_cam = cam_grid
        elif acts.ndim == 3:
            # (C, H, W)
            weights = grads.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((acts * weights).sum(dim=0)).numpy().astype(np.float32)
            if float(cam.max()) <= 1e-8:
                cam = torch.abs((acts * grads).sum(dim=0)).numpy().astype(np.float32)
            patch_cam = cam

    bundle.model.zero_grad(set_to_none=True)

    crop_h, crop_w = bgr_image.shape[:2]

    def _norm01(arr: np.ndarray) -> np.ndarray:
        arr = arr.astype(np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-8:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr - lo) / (hi - lo)

    if patch_cam is not None and input_sal is not None:
        cam_up = cv2.resize(_norm01(patch_cam), (crop_w, crop_h), interpolation=cv2.INTER_CUBIC)
        inp_up = cv2.resize(_norm01(input_sal), (crop_w, crop_h), interpolation=cv2.INTER_CUBIC)
        combined = _norm01(0.60 * cam_up + 0.40 * inp_up)
    elif patch_cam is not None:
        combined = _norm01(cv2.resize(_norm01(patch_cam), (crop_w, crop_h), interpolation=cv2.INTER_CUBIC))
    elif input_sal is not None:
        combined = _norm01(cv2.resize(_norm01(input_sal), (crop_w, crop_h), interpolation=cv2.INTER_CUBIC))
    else:
        combined = np.zeros((crop_h, crop_w), dtype=np.float32)

    return fake_prob, prob_map, combined


def _detect_and_crop_face(bgr_image: np.ndarray) -> tuple[np.ndarray, bool, tuple[int, int, int, int] | None]:
    """
    Detect a high-confidence frontal face via strict OpenCV Haar Cascade settings
    (`scaleFactor=1.15, minNeighbors=7, minSize=(80, 80)`). Returns 20%-padded face crop
    if found, otherwise returns the full frame with `face_detected=False`.
    """
    cascade = _get_face_cascade()
    if cascade is None or bgr_image.size == 0:
        return bgr_image, False, None

    h, w = bgr_image.shape[:2]
    if h < 80 or w < 80:
        return bgr_image, False, None

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=7,
        minSize=(80, 80),
    )
    if len(faces) == 0:
        return bgr_image, False, None

    x, y, fw, fh = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    pad_x = int(fw * 0.20)
    pad_y = int(fh * 0.20)

    x1 = max(0, int(x) - pad_x)
    y1 = max(0, int(y) - pad_y)
    x2 = min(w, int(x + fw) + pad_x)
    y2 = min(h, int(y + fh) + pad_y)

    crop = bgr_image[y1:y2, x1:x2]
    if crop.size == 0:
        return bgr_image, False, None

    return crop, True, (x1, y1, x2, y2)


def _extract_container_strings(file_path: Path, media_type: str) -> list[str]:
    """
    Extract metadata/header text strings strictly from container headers, EXIF, XMP,
    PNG non-IDAT chunks, JPEG APP segments, or MP4 non-mdat boxes (never from filename
    and never from raw compressed video/pixel streams).
    """
    texts: list[str] = []
    data = file_path.read_bytes()

    if media_type == "image":
        try:
            with Image.open(file_path) as im:
                for k, v in (im.info or {}).items():
                    if isinstance(v, bytes):
                        texts.append(f"{k}: {v.decode('utf-8', errors='ignore')}")
                    elif isinstance(v, (str, int, float)):
                        texts.append(f"{k}: {v}")
                exif = im.getexif()
                for tag_id, val in exif.items():
                    texts.append(f"exif_{tag_id}: {val}")
        except Exception:
            pass

        # PNG structured non-IDAT chunks (catches caBX C2PA/JUMBF and tEXt/iTXt/zTXt)
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            pos = 8
            while pos + 8 <= len(data):
                length = struct.unpack(">I", data[pos : pos + 4])[0]
                ctype = data[pos + 4 : pos + 8]
                if pos + 12 + length > len(data):
                    break
                if ctype != b"IDAT":
                    chunk_bytes = data[pos + 8 : pos + 8 + length]
                    if ctype == b"zTXt":
                        parts = chunk_bytes.split(b"\x00", 2)
                        if len(parts) == 3:
                            try:
                                chunk_bytes = parts[0] + b" " + zlib.decompress(parts[2])
                            except Exception:
                                pass
                    for s in re.findall(rb"[A-Za-z0-9_.:/\- ]{4,}", chunk_bytes):
                        texts.append(s.decode("latin1", errors="ignore"))
                pos += 12 + length

        # JPEG APP0-APP15 and COM markers before SOS (0xFFDA)
        elif data.startswith(b"\xff\xd8"):
            pos = 2
            while pos + 4 <= len(data):
                if data[pos] != 0xFF:
                    break
                marker = data[pos + 1]
                if marker in (0xDA, 0xD9):  # SOS / EOI
                    break
                if marker == 0x00 or (0xD0 <= marker <= 0xD7):
                    pos += 2
                    continue
                seg_len = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
                if seg_len < 2 or pos + 2 + seg_len > len(data):
                    break
                seg_bytes = data[pos + 4 : pos + 2 + seg_len]
                for s in re.findall(rb"[A-Za-z0-9_.:/\- ]{4,}", seg_bytes):
                    texts.append(s.decode("latin1", errors="ignore"))
                pos += 2 + seg_len
    else:
        # MP4/MOV ISO BMFF boxes (skip mdat compressed stream)
        if len(data) >= 12 and data[4:8] in (b"ftyp", b"moov", b"free", b"skip", b"wide"):
            pos = 0
            while pos + 8 <= len(data):
                size = struct.unpack(">I", data[pos : pos + 4])[0]
                btype = data[pos + 4 : pos + 8]
                hdr = 8
                if size == 1 and pos + 16 <= len(data):
                    size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
                    hdr = 16
                elif size == 0:
                    size = len(data) - pos
                if size < 8 or pos + size > len(data):
                    break
                if btype != b"mdat":
                    box_bytes = data[pos + hdr : pos + size]
                    for s in re.findall(rb"[A-Za-z0-9_.:/\- ]{4,}", box_bytes):
                        texts.append(s.decode("latin1", errors="ignore"))
                pos += size
        else:
            # AVI / generic header scan before compressed movi frames (capped to 64 KB)
            movi_idx = data.find(b"movi")
            header_slice = data[: min(len(data), movi_idx if movi_idx > 0 else 65536)]
            for s in re.findall(rb"[A-Za-z0-9_.:/\- ]{4,}", header_slice):
                texts.append(s.decode("latin1", errors="ignore"))

    return texts


def _inspect_metadata(file_path: Path, media_type: str) -> dict[str, Any]:
    """
    Inspect EXIF, PIL info, and structured container boxes for AI provenance/generator tags
    and genuine camera EXIF. Never reads filename.
    """
    has_camera_exif = False
    camera_parts: list[str] = []

    if media_type == "image":
        try:
            with Image.open(file_path) as im:
                exif = im.getexif()
                if exif:
                    make = str(exif.get(271, "")).strip()
                    model = str(exif.get(272, "")).strip()
                    if make or model:
                        has_camera_exif = True
                        camera_parts = [p for p in (make, model) if p]
                    elif len(exif) >= 3:
                        has_camera_exif = True
        except Exception:
            pass

    strings = _extract_container_strings(file_path, media_type)
    blob = "\n".join(strings).lower()

    matched_tags: list[str] = []
    for needle, label in _STRONG_AI_METADATA_PATTERNS:
        if len(needle) <= 4:
            if re.search(rf"\b{re.escape(needle)}\b", blob):
                if label not in matched_tags:
                    matched_tags.append(label)
        elif needle in blob:
            if label not in matched_tags:
                matched_tags.append(label)

    # Guard against real camera C2PA capture manifests that do NOT assert algorithmic/AI generation
    has_digital_capture_only = (
        "digitalcapture" in blob
        and not any(
            k in blob
            for k in (
                "trainedalgorithmicmedia",
                "algorithmicmedia",
                "generative ai",
                "google c2pa",
                "synthid",
                "adobe firefly",
                "midjourney",
                "stable diffusion",
                "comfyui",
                "gemini",
                "imagen",
                "veo",
                "sora",
            )
        )
    )

    if has_digital_capture_only:
        matched_tags = [t for t in matched_tags if "C2PA" not in t]

    has_explicit_ai = len(matched_tags) > 0
    if has_explicit_ai:
        signal = f"Explicit AI provenance detected ({', '.join(matched_tags[:4])})"
        fake_floor = 0.90 if any(
            t in matched_tags
            for t in (
                "IPTC trainedAlgorithmicMedia",
                "IPTC algorithmicMedia",
                "Google Generative AI C2PA",
                "Google C2PA Media Services",
                "SynthID Watermark Assertion",
                "C2PA Cryptographic Signature",
                "C2PA JUMBF Manifest",
                "Adobe Firefly",
                "Midjourney",
                "Stable Diffusion",
                "ComfyUI",
                "Google Gemini",
                "Google Imagen",
                "Google Veo",
                "OpenAI Sora",
            )
        ) else 0.75
    elif has_camera_exif:
        cam_str = " ".join(camera_parts) if camera_parts else "EXIF camera fields"
        signal = f"Camera EXIF metadata present ({cam_str}); no AI generator tags"
        fake_floor = 0.0
    else:
        signal = "No camera EXIF or explicit AI generator tags found (neutral minor signal)"
        fake_floor = 0.0

    logger.info(
        "[METADATA] media_type=%s | explicit_ai=%s | camera_exif=%s | tags=%s | signal=%s",
        media_type,
        has_explicit_ai,
        has_camera_exif,
        matched_tags,
        signal,
    )
    return {
        "ai_tags": matched_tags,
        "has_explicit_ai_metadata": has_explicit_ai,
        "has_camera_exif": has_camera_exif,
        "metadata_signal": signal,
        "metadata_fake_floor": fake_floor,
    }


def _compute_texture_metrics(bgr_image: np.ndarray) -> dict[str, Any]:
    """
    Compute lightweight spatial frequency (2D FFT high-frequency ratio) and edge sharpness
    (Laplacian variance) to surface AI texture smoothing or upsampling anomalies.
    """
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    g256 = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    f = np.fft.fftshift(np.fft.fft2(g256))
    mag = np.log1p(np.abs(f))
    y, x = np.ogrid[:256, :256]
    r = np.sqrt((x - 128) ** 2 + (y - 128) ** 2)
    low_energy = float(mag[r <= 48].mean()) + 1e-6
    high_energy = float(mag[r > 48].mean())
    fft_hf_ratio = high_energy / low_energy

    # Map smoothing / spectral drop-off into an intuitive 0-100 anomaly index
    smooth_penalty = np.clip((450.0 - lap_var) / 450.0, 0.0, 1.0) * 55.0
    spectral_penalty = np.clip((0.86 - fft_hf_ratio) / 0.16, 0.0, 1.0) * 45.0
    texture_score = int(round(np.clip(smooth_penalty + spectral_penalty, 0.0, 100.0)))

    if texture_score >= 60:
        summary = f"Elevated smoothness / low micro-texture (Laplacian {lap_var:.1f}, FFT ratio {fft_hf_ratio:.3f})"
    elif texture_score >= 30:
        summary = f"Moderate frequency attenuation (Laplacian {lap_var:.1f}, FFT ratio {fft_hf_ratio:.3f})"
    else:
        summary = f"Natural high-frequency edge variance (Laplacian {lap_var:.1f}, FFT ratio {fft_hf_ratio:.3f})"

    return {
        "texture_score": texture_score,
        "laplacian_var": round(lap_var, 2),
        "fft_hf_ratio": round(fft_hf_ratio, 4),
        "summary": summary,
    }


def _save_heatmap_overlay(bgr_crop: np.ndarray, saliency: np.ndarray) -> str:
    """Overlay COLORMAP_JET onto the analyzed image/crop and save as PNG under /media/heatmaps/."""
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    h, w = bgr_crop.shape[:2]
    max_dim = 720
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        base_img = cv2.resize(bgr_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        sal_resized = cv2.resize(saliency, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    else:
        base_img = bgr_crop
        sal_resized = cv2.resize(saliency, (w, h), interpolation=cv2.INTER_CUBIC)

    sal_u8 = np.clip(sal_resized * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(sal_u8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(base_img, 0.56, colored, 0.44, 0)

    filename = f"{uuid.uuid4().hex}.png"
    cv2.imwrite(str(HEATMAP_DIR / filename), overlay)
    return f"/media/heatmaps/{filename}"


def _compute_region_scores(
    saliency: np.ndarray,
    fake_prob: float,
    face_detected: bool,
) -> list[dict[str, Any]]:
    """
    Compute spatial attribution scores (0-100) from the XAI saliency map.
    Uses facial regions ONLY when a strict face was detected; otherwise uses frame zones.
    """
    h, w = saliency.shape[:2]
    if h < 8 or w < 8:
        return []

    def _band_score(patch: np.ndarray) -> int:
        if patch.size == 0:
            return 0
        mean_val = float(np.mean(patch))
        p95_val = float(np.percentile(patch, 95))
        spatial = 0.30 * mean_val + 0.70 * p95_val
        weight = 0.70 + 0.30 * max(fake_prob, 1.0 - fake_prob)
        return int(round(np.clip(spatial * weight * 100.0, 0.0, 100.0)))

    if not face_detected:
        upper = saliency[: int(0.35 * h), int(0.15 * w) : int(0.85 * w)]
        center = saliency[int(0.28 * h) : int(0.72 * h), int(0.22 * w) : int(0.78 * w)]
        lower = saliency[int(0.65 * h) :, int(0.15 * w) : int(0.85 * w)]
        border_mask = np.ones((h, w), dtype=bool)
        border_mask[int(0.15 * h) : int(0.85 * h), int(0.15 * w) : int(0.85 * w)] = False
        border = saliency[border_mask]
        return [
            {"name": "Upper Frame", "score": _band_score(upper)},
            {"name": "Central Subject", "score": _band_score(center)},
            {"name": "Lower Frame", "score": _band_score(lower)},
            {"name": "Edge & Blending", "score": _band_score(border)},
        ]

    eyes_patch = saliency[int(0.22 * h) : int(0.46 * h), int(0.20 * w) : int(0.80 * w)]
    mouth_patch = saliency[int(0.56 * h) : int(0.76 * h), int(0.30 * w) : int(0.70 * w)]

    jaw_mask = np.zeros((h, w), dtype=bool)
    jaw_mask[int(0.58 * h) : int(0.88 * h), int(0.14 * w) : int(0.86 * w)] = True
    jaw_mask[int(0.56 * h) : int(0.76 * h), int(0.32 * w) : int(0.68 * w)] = False
    jaw_patch = saliency[jaw_mask]

    border_mask = np.ones((h, w), dtype=bool)
    border_mask[int(0.16 * h) : int(0.86 * h), int(0.16 * w) : int(0.84 * w)] = False
    border_patch = saliency[border_mask]

    return [
        {"name": "Eyes", "score": _band_score(eyes_patch)},
        {"name": "Mouth", "score": _band_score(mouth_patch)},
        {"name": "Jawline / Contour", "score": _band_score(jaw_patch)},
        {"name": "Background / Blending", "score": _band_score(border_patch)},
    ]


def _format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    mins = int(seconds // 60)
    secs = seconds % 60.0
    return f"{mins:02d}:{secs:04.1f}"


def _evaluate_frame(
    bgr_frame: np.ndarray,
    metadata_info: dict[str, Any],
    frame_label: str = "",
) -> dict[str, Any]:
    """
    Evaluate one image or video frame with the multi-model ensemble:
    - General AI detector runs on full frame.
    - Strict Haar Cascade gates the Face Deepfake detector on the cropped face.
    - Combines scores with explicit AI metadata evidence.
    """
    crop_bgr, face_detected, _ = _detect_and_crop_face(bgr_frame)

    general_fake_prob = None
    if _STATE.general_detector is not None:
        general_fake_prob, _, _ = _run_classifier(
            _STATE.general_detector,
            bgr_frame,
            compute_heatmap=False,
            log_prefix=frame_label,
        )

    face_fake_prob = None
    if face_detected and _STATE.face_detector is not None:
        face_fake_prob, _, _ = _run_classifier(
            _STATE.face_detector,
            crop_bgr,
            compute_heatmap=False,
            log_prefix=frame_label,
        )

    if face_detected and face_fake_prob is not None and general_fake_prob is not None:
        raw_prob = max(general_fake_prob, face_fake_prob)
    elif general_fake_prob is not None:
        raw_prob = general_fake_prob
    elif face_fake_prob is not None:
        raw_prob = face_fake_prob
    else:
        raw_prob = 0.5

    if metadata_info["has_explicit_ai_metadata"]:
        combined_fake_prob = max(min(1.0, raw_prob + 0.15), metadata_info["metadata_fake_floor"])
    else:
        combined_fake_prob = raw_prob

    return {
        "general_fake_prob": general_fake_prob if general_fake_prob is not None else 0.0,
        "face_fake_prob": face_fake_prob,
        "face_detected": face_detected,
        "crop_bgr": crop_bgr,
        "frame_fake_prob": combined_fake_prob,
        "result": "FAKE" if combined_fake_prob >= 0.45 else "REAL",
        "confidence": round(float(max(combined_fake_prob, 1.0 - combined_fake_prob)) * 100.0, 2),
    }


def _generate_frame_xai(
    bgr_frame: np.ndarray,
    frame_eval: dict[str, Any],
) -> tuple[str | None, list[dict[str, Any]]]:
    """
    Generate Grad-CAM / saliency heatmap using whichever detector best explains the frame
    (face model when a face drove a face-swap signal, otherwise the general AI detector).
    """
    face_detected = frame_eval["face_detected"]
    face_p = frame_eval["face_fake_prob"]
    gen_p = frame_eval["general_fake_prob"]

    use_face_xai = (
        face_detected
        and _STATE.face_detector is not None
        and (face_p is not None and (face_p >= gen_p or _STATE.general_detector is None))
    )

    if use_face_xai:
        target_bgr = frame_eval["crop_bgr"]
        _, _, saliency = _run_classifier(_STATE.face_detector, target_bgr, compute_heatmap=True, log_prefix="XAI ")
        xai_face_flag = True
    elif _STATE.general_detector is not None:
        target_bgr = bgr_frame
        _, _, saliency = _run_classifier(_STATE.general_detector, target_bgr, compute_heatmap=True, log_prefix="XAI ")
        xai_face_flag = False
    elif _STATE.face_detector is not None:
        target_bgr = frame_eval["crop_bgr"]
        _, _, saliency = _run_classifier(_STATE.face_detector, target_bgr, compute_heatmap=True, log_prefix="XAI ")
        xai_face_flag = face_detected
    else:
        return None, []

    if saliency is None:
        return None, []

    heatmap_url = _save_heatmap_overlay(target_bgr, saliency)
    regions = _compute_region_scores(saliency, frame_eval["frame_fake_prob"], face_detected=xai_face_flag)
    return heatmap_url, regions


def _deterministic_explanation(
    result: str,
    confidence: float,
    breakdown: dict[str, Any],
    regions: list[dict[str, Any]],
    is_video: bool = False,
    video_summary: dict[str, Any] | None = None,
) -> str:
    """Build a factual, deterministic forensic explanation from the ensemble scores."""
    top_regions = sorted(regions, key=lambda r: r["score"], reverse=True)[:2]
    region_text = ", ".join(f"{r['name']} ({r['score']}%)" for r in top_regions) if top_regions else "global frame"

    gen_score = breakdown["general_ai_score"]
    face_score = breakdown["face_deepfake_score"]
    face_part = (
        f"Face-deepfake ViT scored {face_score:.1f}% fake on the detected face."
        if face_score is not None
        else "No face detected — General AI & forensic pipeline used."
    )
    meta_part = breakdown["metadata_signal"]

    if is_video and video_summary:
        return (
            f"Sampled {video_summary['sampled_frames']} frames: {video_summary['fake_frames']} "
            f"flagged FAKE ({video_summary['fake_pct']:.0f}%), yielding an overall {result} verdict "
            f"({confidence:.2f}% confidence). Peak frame General AI score was {gen_score:.1f}% fake "
            f"at {video_summary['peak_timestamp']} (frame #{video_summary['peak_frame_index']}). "
            f"{face_part} Metadata: {meta_part}. Highest XAI attention: {region_text}."
        )

    return (
        f"Ensemble verdict: {result} ({confidence:.2f}% confidence). General AI detector scored "
        f"{gen_score:.1f}% synthetic likelihood. {face_part} Metadata: {meta_part}. "
        f"Highest XAI attribution appeared in {region_text}."
    )


def _polish_with_groq(
    fallback_text: str,
    result: str,
    confidence: float,
    breakdown: dict[str, Any],
    is_video: bool,
    video_summary: dict[str, Any] | None = None,
) -> str:
    """
    Optional Groq (`llama-3.3-70b-versatile`) narrative formatter.
    Never alters REAL/FAKE verdict or confidence; falls back silently if unavailable.
    """
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        return fallback_text

    prompt_payload = {
        "verdict": result,
        "confidence_percent": confidence,
        "media_type": "video" if is_video else "image",
        "model_breakdown": breakdown,
        "video_summary": video_summary,
    }

    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "temperature": 0.2,
                "max_tokens": 160,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a digital forensics analyst. Summarize the provided JSON model "
                            "scores into exactly 2 to 3 concise, factual sentences explaining why the "
                            "verdict was reached. Do not invent facts or contradict the verdict."
                        ),
                    },
                    {"role": "user", "content": str(prompt_payload)},
                ],
            },
            timeout=8.0,
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"].strip()
            if content:
                return content
        logger.warning("Groq explanation skipped (HTTP %s); using deterministic explanation.", resp.status_code)
    except Exception as exc:
        logger.warning("Groq explanation failed (%s); using deterministic explanation.", exc)

    return fallback_text


def _fallback_response(reason: str) -> dict[str, Any]:
    return {
        "result": "INCONCLUSIVE",
        "confidence": None,
        "mode": DEMO_MODE,
        "explanation": f"{DEMO_EXPLANATION} Details: {reason}",
        "heatmap": None,
        "regions": [],
        "frame_analysis": [],
        "model_breakdown": None,
    }


def analyze_image(image_path: str | Path) -> dict[str, Any]:
    """Run multi-model forensic analysis + XAI heatmap on a single image."""
    if not load_detector(force_retry=True):
        return _fallback_response(_STATE.last_error or "Models could not be loaded.")

    path = Path(image_path)
    try:
        bgr = cv2.imread(str(path))
        if bgr is None or bgr.size == 0:
            with Image.open(path) as pil_im:
                bgr = cv2.cvtColor(np.array(pil_im.convert("RGB")), cv2.COLOR_RGB2BGR)

        metadata_info = _inspect_metadata(path, "image")
        texture_metrics = _compute_texture_metrics(bgr)
        frame_eval = _evaluate_frame(bgr, metadata_info, frame_label="IMG ")
        heatmap_url, regions = _generate_frame_xai(bgr, frame_eval)

        breakdown = {
            "general_ai_score": round(frame_eval["general_fake_prob"] * 100.0, 2),
            "face_deepfake_score": (
                round(frame_eval["face_fake_prob"] * 100.0, 2)
                if frame_eval["face_fake_prob"] is not None
                else None
            ),
            "face_detected": frame_eval["face_detected"],
            "pipeline_scope": (
                "Face-cropped + General AI ensemble"
                if frame_eval["face_detected"]
                else "No face detected — General AI & forensic pipeline used"
            ),
            "metadata_signal": metadata_info["metadata_signal"],
            "metadata_ai_tags": metadata_info["ai_tags"],
            "texture_score": texture_metrics["texture_score"],
            "texture_summary": texture_metrics["summary"],
            "laplacian_var": texture_metrics["laplacian_var"],
            "fft_hf_ratio": texture_metrics["fft_hf_ratio"],
        }

        det_expl = _deterministic_explanation(
            frame_eval["result"],
            frame_eval["confidence"],
            breakdown,
            regions,
            is_video=False,
        )
        explanation = _polish_with_groq(
            det_expl,
            frame_eval["result"],
            frame_eval["confidence"],
            breakdown,
            is_video=False,
        )

        active_models = [m.model_id for m in (_STATE.general_detector, _STATE.face_detector) if m is not None]
        return {
            "result": frame_eval["result"],
            "confidence": frame_eval["confidence"],
            "mode": f"{LIVE_MODE_PREFIX} ({' + '.join(active_models)})",
            "explanation": explanation,
            "heatmap": heatmap_url,
            "regions": regions,
            "frame_analysis": [],
            "model_breakdown": breakdown,
        }
    except Exception as exc:
        logger.exception("Image analysis failed for %s", image_path)
        return _fallback_response(str(exc))


def analyze_video(video_path: str | Path) -> dict[str, Any]:
    """
    Sample 12 evenly spaced frames from a video, evaluate each with the General AI +
    strict-face Deepfake ensemble, apply temporal aggregation rules, and generate an XAI
    heatmap for the most suspicious frame.
    """
    if not load_detector(force_retry=True):
        return _fallback_response(_STATE.last_error or "Models could not be loaded.")

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return _fallback_response("Unable to open video stream with OpenCV.")

    try:
        metadata_info = _inspect_metadata(path, "video")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or math.isnan(fps):
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        sampled: list[tuple[int, float, np.ndarray]] = []
        target_samples = 12
        if total_frames > 0:
            picks = min(total_frames, target_samples)
            indices = sorted(set(int(i) for i in np.linspace(0, total_frames - 1, picks)))
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    sampled.append((idx, idx / fps, frame))
        else:
            raw_frames: list[tuple[int, float, np.ndarray]] = []
            idx = 0
            while len(raw_frames) < 450:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                raw_frames.append((idx, idx / fps, frame))
                idx += 1
            if raw_frames:
                picks = min(len(raw_frames), target_samples)
                indices = sorted(set(int(i) for i in np.linspace(0, len(raw_frames) - 1, picks)))
                sampled = [raw_frames[i] for i in indices]

        if not sampled:
            return _fallback_response("No readable video frames could be decoded.")

        frame_analysis: list[dict[str, Any]] = []
        frame_fake_probs: list[float] = []
        general_probs: list[float] = []
        face_probs: list[float] = []
        faces_detected = 0
        most_suspicious: dict[str, Any] | None = None

        for frame_idx, ts_sec, frame_bgr in sampled:
            ev = _evaluate_frame(frame_bgr, metadata_info, frame_label=f"F{frame_idx} ")
            ts_label = _format_timestamp(ts_sec)

            if ev["face_detected"]:
                faces_detected += 1
            if ev["face_fake_prob"] is not None:
                face_probs.append(ev["face_fake_prob"])
            general_probs.append(ev["general_fake_prob"])
            frame_fake_probs.append(ev["frame_fake_prob"])

            frame_analysis.append(
                {
                    "frame_index": int(frame_idx),
                    "timestamp": ts_label,
                    "result": ev["result"],
                    "confidence": ev["confidence"],
                }
            )

            if most_suspicious is None or ev["frame_fake_prob"] > most_suspicious["eval"]["frame_fake_prob"]:
                most_suspicious = {
                    "frame_index": int(frame_idx),
                    "timestamp": ts_label,
                    "bgr": frame_bgr,
                    "eval": ev,
                }

        fake_count = sum(1 for f in frame_analysis if f["result"] == "FAKE")
        fake_ratio = fake_count / float(len(frame_analysis))
        avg_fake_prob = float(np.mean(frame_fake_probs))

        is_fake = (
            fake_ratio >= 0.30
            or avg_fake_prob >= 0.42
            or metadata_info["has_explicit_ai_metadata"]
        )
        overall_result = "FAKE" if is_fake else "REAL"

        if is_fake:
            top3 = sorted(frame_fake_probs, reverse=True)[: min(3, len(frame_fake_probs))]
            sus_score = max(avg_fake_prob, float(np.mean(top3)), metadata_info["metadata_fake_floor"])
            overall_conf = round(float(np.clip(sus_score, 0.55, 0.9999)) * 100.0, 2)
        else:
            overall_conf = round(float(np.clip(1.0 - avg_fake_prob, 0.50, 0.9999)) * 100.0, 2)

        peak = most_suspicious
        assert peak is not None
        heatmap_url, regions = _generate_frame_xai(peak["bgr"], peak["eval"])
        texture_metrics = _compute_texture_metrics(peak["bgr"])

        any_face = faces_detected > 0
        breakdown = {
            "general_ai_score": round(float(np.max(general_probs)) * 100.0, 2),
            "general_ai_avg_score": round(float(np.mean(general_probs)) * 100.0, 2),
            "face_deepfake_score": round(float(np.max(face_probs)) * 100.0, 2) if face_probs else None,
            "face_detected": any_face,
            "pipeline_scope": (
                f"Face-cropped ({faces_detected}/{len(sampled)} frames) + General AI ensemble"
                if any_face
                else "No face detected — General AI & forensic pipeline used"
            ),
            "metadata_signal": metadata_info["metadata_signal"],
            "metadata_ai_tags": metadata_info["ai_tags"],
            "texture_score": texture_metrics["texture_score"],
            "texture_summary": texture_metrics["summary"],
            "laplacian_var": texture_metrics["laplacian_var"],
            "fft_hf_ratio": texture_metrics["fft_hf_ratio"],
        }

        video_summary = {
            "sampled_frames": len(frame_analysis),
            "fake_frames": fake_count,
            "fake_pct": fake_ratio * 100.0,
            "faces_detected": faces_detected,
            "peak_timestamp": peak["timestamp"],
            "peak_frame_index": peak["frame_index"],
        }

        det_expl = _deterministic_explanation(
            overall_result,
            overall_conf,
            breakdown,
            regions,
            is_video=True,
            video_summary=video_summary,
        )
        explanation = _polish_with_groq(
            det_expl,
            overall_result,
            overall_conf,
            breakdown,
            is_video=True,
            video_summary=video_summary,
        )

        active_models = [m.model_id for m in (_STATE.general_detector, _STATE.face_detector) if m is not None]
        return {
            "result": overall_result,
            "confidence": overall_conf,
            "mode": f"{LIVE_MODE_PREFIX} ({' + '.join(active_models)})",
            "explanation": explanation,
            "heatmap": heatmap_url,
            "regions": regions,
            "frame_analysis": frame_analysis,
            "model_breakdown": breakdown,
        }
    except Exception as exc:
        logger.exception("Video analysis failed for %s", video_path)
        return _fallback_response(str(exc))
    finally:
        cap.release()


def analyze_media(file_path: str | Path, media_type: str) -> dict[str, Any]:
    """Dispatch media analysis to the image or video forensic pipeline."""
    if media_type == "video":
        return analyze_video(file_path)
    return analyze_image(file_path)
