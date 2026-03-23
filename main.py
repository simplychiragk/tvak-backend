from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import io, base64, numpy as np, cv2
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY)


def get_llm_referral(disease: str, severity: str, confidence: float) -> str:
    prompt = f"""You are a medical triage assistant helping rural health workers with no specialist training.

A computer vision model has analyzed a skin lesion photo and returned:
- Detected condition: {disease}
- Severity: {severity}
- Confidence: {round(confidence * 100, 1)}%

Write a SHORT, clear referral decision (3-5 sentences max) that a non-specialist health worker can act on immediately. Include:
1. What the condition likely is
2. Whether to refer or treat locally, and how urgently
3. One specific action to take right now

Use plain language. No medical jargon. Be direct and specific."""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0.3,
    )
    text = response.choices[0].message.content.strip()
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # strip markdown bold
    return text
    return response.choices[0].message.content.strip()

# ────────────────────────────────────────────────────────────────────────────

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISEASE_CLASSES = [
    'Actinic keratoses', 'Basal cell carcinoma', 'Benign keratosis-like lesions',
    'Chickenpox', 'Cowpox', 'Dermatofibroma', 'HFMD', 'Healthy',
    'Measles', 'Melanocytic nevi', 'Melanoma', 'Monkeypox',
    'Squamous cell carcinoma', 'Vascular lesions'
]

SEVERITY_CLASSES = ['Healthy', 'Mild', 'Serious', 'Other']
TEMPERATURE = 1.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class SkinModel(nn.Module):
    def __init__(self, num_diseases, num_severities):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.backbone = base.features
        self.pool = base.avgpool
        in_features = 1280
        self.disease_head  = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_diseases))
        self.severity_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_severities))

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.disease_head(x), self.severity_head(x)

model = SkinModel(num_diseases=len(DISEASE_CLASSES), num_severities=len(SEVERITY_CLASSES))
model.load_state_dict(torch.load("skin_model.pth", map_location=device, weights_only=True))
model.to(device)
model.eval()
print("Model loaded.")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Grad-CAM ────────────────────────────────────────────────────────────────
gradients = {}
activations = {}

def save_gradient(name):
    def hook(grad): gradients[name] = grad
    return hook

def forward_hook(module, input, output):
    activations['features'] = output
    output.register_hook(save_gradient('features'))

model.backbone[-1].register_forward_hook(forward_hook)

def generate_gradcam(tensor, class_idx, head='disease'):
    model.zero_grad()
    dis_out, sev_out = model(tensor)
    out = dis_out if head == 'disease' else sev_out
    score = out[0, class_idx]
    score.backward()
    grads = gradients['features']
    acts  = activations['features']
    weights = grads.mean(dim=[2, 3], keepdim=True)
    cam = (weights * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = cam.squeeze().cpu().detach().numpy()
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam

def overlay_gradcam(original_img: Image.Image, cam: np.ndarray) -> str:
    orig = np.array(original_img.resize((224, 224)))
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * orig + 0.45 * heatmap).astype(np.uint8)
    pil = Image.fromarray(overlay)
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

# ────────────────────────────────────────────────────────────────────────────

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    dis_out, sev_out = model(tensor)

    dis_probs = torch.softmax(dis_out / TEMPERATURE, dim=1)[0]
    sev_probs = torch.softmax(sev_out / TEMPERATURE, dim=1)[0]

    dis_conf, dis_idx = torch.max(dis_probs, dim=0)
    sev_conf, sev_idx = torch.max(sev_probs, dim=0)

    disease  = DISEASE_CLASSES[dis_idx.item()]
    severity = SEVERITY_CLASSES[sev_idx.item()]
    dis_confidence = round(dis_conf.item(), 4)
    sev_confidence = round(sev_conf.item(), 4)

    # Grad-CAM
    cam = generate_gradcam(tensor, dis_idx.item(), head='disease')
    gradcam_b64 = overlay_gradcam(img, cam)

    # LLM referral decision
    try:
        referral = get_llm_referral(disease, severity, dis_confidence)
    except Exception as e:
        referral = f"Refer to nearest health facility. (LLM unavailable: {str(e)})"

    print(f"\n--- Prediction ---")
    print(f"Disease:  {disease} ({dis_confidence*100:.1f}%)")
    print(f"Severity: {severity} ({sev_confidence*100:.1f}%)")
    print(f"Referral: {referral}")
    print(f"------------------")

    return {
        "disease":             disease,
        "disease_confidence":  dis_confidence,
        "severity":            severity,
        "severity_confidence": sev_confidence,
        "severity_probs":      {c: round(sev_probs[i].item(), 4) for i, c in enumerate(SEVERITY_CLASSES)},
        "gradcam":             gradcam_b64,
        "referral":            referral,
    }