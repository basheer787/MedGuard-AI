from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.api.auth import require_roles
from app.core.config import settings
from app.models.user import User

router = APIRouter(prefix="/vision", tags=["X-ray Research"])
LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
          "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
          "Pleural_Thickening", "Hernia"]


@router.get("/status")
def vision_status(user: User = Depends(require_roles("radiologist", "clinician", "administrator"))):
    path = Path(settings.xray_checkpoint_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    return {"module": "research_only", "architecture": "DenseNet121", "classes": LABELS,
            "checkpoint_available": path.is_file(), "checkpoint_path": str(path) if path.is_file() else None,
            "dataset": "NIH ChestX-ray14 (access and usage terms apply)",
            "limitations": ["Research prediction only; not a diagnosis.",
                            "Labels are report-derived and can be noisy.",
                            "No inference is returned until a trained checkpoint is installed."]}


@router.post("/predict")
async def predict(file: UploadFile = File(...), user: User = Depends(require_roles("radiologist", "clinician", "administrator"))):
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(status_code=415, detail="Upload a PNG or JPEG chest X-ray image.")
    content = await file.read(15 * 1024 * 1024 + 1)
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB research upload limit.")
    try:
        image = Image.open(BytesIO(content))
        image.verify()
        image = Image.open(BytesIO(content))
        image.load()
        if image.width * image.height > 30_000_000:
            raise HTTPException(status_code=413, detail="Image dimensions exceed the safe processing limit.")
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=422, detail="Image content is invalid.") from exc
    checkpoint = Path(settings.xray_checkpoint_path)
    if not checkpoint.is_absolute():
        checkpoint = Path.cwd() / checkpoint
    if not checkpoint.is_file():
        raise HTTPException(status_code=503, detail="No research checkpoint is installed. Prepare the NIH dataset and train the research model first.")
    try:
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as torch_f
        from torchvision import models, transforms
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Install the optional packages in requirements-vision.txt to enable research inference.") from exc

    try:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, len(LABELS))
        state = weights.get("state_dict", weights) if isinstance(weights, dict) else weights
        model.load_state_dict(state)
        model.eval()
        target_layer = model.features.denseblock4
        captured: dict[str, torch.Tensor] = {}
        def capture(_module, _inputs, output):
            captured["activation"] = output
            output.register_hook(lambda gradient: captured.__setitem__("gradient", gradient))
        handle = target_layer.register_forward_hook(capture)
        transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        tensor = transform(image).unsqueeze(0).requires_grad_(True)
        logits = model(tensor)
        class_index = int(logits[0].argmax().item())
        model.zero_grad(set_to_none=True)
        logits[0, class_index].backward()
        activation = captured["activation"].detach()
        gradients = captured.get("gradient")
        if gradients is None:
            # DenseNet feature module tensor does not retain gradients automatically; hook gradient directly.
            raise RuntimeError("Grad-CAM gradient unavailable")
        weights_cam = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights_cam * activation).sum(dim=1, keepdim=True))
        cam = torch_f.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-8)
        heat = (cam.detach().cpu().numpy() * 255).astype(np.uint8)
        heat_image = Image.fromarray(heat).resize(image.size)
        palette = Image.new("RGB", heat_image.size)
        values = np.asarray(heat_image)
        palette = Image.fromarray(np.stack([values, np.maximum(0, 255 - np.abs(values.astype(int) - 128) * 2).astype(np.uint8), 255 - values], axis=2))
        overlay = Image.blend(image.resize((512, 512)), palette.resize((512, 512)), 0.4)
        output = BytesIO()
        overlay.save(output, format="PNG")
        probabilities = torch.sigmoid(logits[0]).detach().cpu().tolist()
        handle.remove()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Research inference could not run ({type(exc).__name__}).") from exc
    ranked = sorted(zip(LABELS, probabilities), key=lambda item: item[1], reverse=True)
    return {"mode": "research_only", "architecture": "DenseNet121", "predictions": [
                {"label": label, "score": round(float(score), 4)} for label, score in ranked[:5]],
            "gradcam_png_base64": base64.b64encode(output.getvalue()).decode("ascii"),
            "limitations": ["Model scores are not diagnoses.", "Labels are noisy report-derived labels.",
                            "A qualified radiologist must review the source image."]}
