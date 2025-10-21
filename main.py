import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image, UnidentifiedImageError
import numpy as np
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from typing import List
import io
import pillow_heif  # <-- 1. IMPORT THE NEW LIBRARY

# --- Model Class Definitions ---
# (Your model classes SiameseNetworkResNet and SiameseNetworkEfficientNet go here, unchanged)
class SiameseNetworkResNet(nn.Module):
    """Siamese Network with a ResNet-34 backbone."""
    def __init__(self):
        super(SiameseNetworkResNet, self).__init__()
        resnet = models.resnet34(weights=None)
        feature_extractor_list = list(resnet.children())[:-1]
        self.feature_extractor = nn.Sequential(*feature_extractor_list)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128)
        )
    def forward_one(self, x):
        x = self.feature_extractor(x)
        x = self.classifier(x)
        x = F.normalize(x, p=2, dim=1)
        return x

class SiameseNetworkEfficientNet(nn.Module):
    """Siamese Network with an EfficientNet-B0 backbone."""
    def __init__(self):
        super(SiameseNetworkEfficientNet, self).__init__()
        efficientnet = models.efficientnet_b0(weights=None)
        self.feature_extractor = efficientnet.features
        self.avgpool = efficientnet.avgpool
        in_features = efficientnet.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128)
        )
    def forward_one(self, x):
        x = self.feature_extractor(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        x = F.normalize(x, p=2, dim=1)
        return x

# --- FastAPI App Initialization ---
app = FastAPI()
models_dict = {}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Preprocessing Transform ---
preprocess_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- Helper Functions ---
def load_model(model_class, path):
    """Loads a model from a .pth file."""
    if not os.path.exists(path):
        print(f"Warning: Model file not found at {path}")
        return None
    try:
        model = model_class()
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        model.eval()
        print(f"Successfully loaded model from {path}")
        return model
    except Exception as e:
        print(f"Error loading model from {path}: {e}")
        return None

async def process_image(file: UploadFile):
    """Reads and preprocesses an uploaded image file with enhanced error handling."""
    contents = await file.read()
    try:
        if not contents:
            raise ValueError("Uploaded file is empty.")

        image_stream = io.BytesIO(contents)
        image = Image.open(image_stream)

        if image.mode != 'RGB':
            image = image.convert('RGB')
        return preprocess_transform(image).unsqueeze(0)

    except UnidentifiedImageError:
        error_detail = f"Cannot identify image file format for '{file.filename}' (content type: {file.content_type}). It might be corrupted or an unsupported format."
        print(error_detail)
        raise HTTPException(status_code=400, detail=f"Invalid image file: {file.filename}. Could not identify format.")
    except Exception as e:
        error_detail = f"Failed to process image file '{file.filename}'. Error: {e}"
        print(error_detail)
        raise HTTPException(status_code=400, detail=f"Error processing image: {file.filename}.")


# --- Application Startup Event ---
@app.on_event("startup")
async def startup_event():
    """Load models when the application starts."""

    # --- 2. ADD THIS LINE ---
    # Register the .heic opener with PIL so it can read HEIC files
    pillow_heif.register_heif_opener()
    print("HEIF opener registered.") # Added log message

    print(f"Loading models onto device: {device}")
    models_dict['resnet'] = load_model(SiameseNetworkResNet, "models/adv_siamese_resnet.pth")
    models_dict['efficientnet'] = load_model(SiameseNetworkEfficientNet, "models/adv_siamese_efficientnet.pth")
    if not models_dict['resnet'] or not models_dict['efficientnet']:
        print("CRITICAL: One or more models failed to load. The application might not work as expected.")

# --- API Endpoints ---
@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main HTML page."""
    if not os.path.exists("index.html"):
         raise HTTPException(status_code=404, detail="Index HTML file not found.")
    with open("index.html") as f:
        return HTMLResponse(content=f.read(), status_code=200)


@app.post("/verify/")
async def verify_signatures_endpoint(genuine_files: List[UploadFile] = File(...), test_file: UploadFile = File(...)):
    if not models_dict.get('resnet') or not models_dict.get('efficientnet'):
        raise HTTPException(status_code=503, detail="Models are not loaded. Cannot process request.")

    if len(genuine_files) < 5:
        raise HTTPException(status_code=400, detail="Please upload at least 5 genuine signature files.")

    processed_genuine_tensors = []
    processed_test_tensor = None

    try:
        processed_test_tensor = await process_image(test_file)
        for f in genuine_files:
             processed_genuine_tensors.append(await process_image(f))

    except HTTPException as e:
         raise e
    except Exception as e:
         print(f"Unexpected error during image preprocessing: {e}")
         raise HTTPException(status_code=500, detail="An internal error occurred while processing images.")

    try:
        test_tensor = processed_test_tensor.to(device)
        genuine_tensors = [t.to(device) for t in processed_genuine_tensors]

        all_avg_scores = []
        all_best_scores = []
        all_individual_scores = {}

        with torch.no_grad():
            for model_name, model in models_dict.items():
                test_embedding = model.forward_one(test_tensor)
                genuine_embeddings = [model.forward_one(t) for t in genuine_tensors]

                distances = [F.pairwise_distance(test_embedding, ge).item() for ge in genuine_embeddings]

                individual_model_scores = [max(0.0, (1.0 - d / 2.0)) * 100 for d in distances]
                all_individual_scores[model_name] = individual_model_scores

                avg_distance = np.mean(distances)
                similarity_percent = max(0.0, (1.0 - avg_distance / 2.0)) * 100
                all_avg_scores.append(similarity_percent)

                best_match_model_score = max(individual_model_scores) if individual_model_scores else 0
                all_best_scores.append(best_match_model_score)

        final_average_score = np.mean(all_avg_scores) if all_avg_scores else 0
        final_best_match_score = np.mean(all_best_scores) if all_best_scores else 0

        num_genuine = len(genuine_files)
        combined_individual_scores = []
        if num_genuine > 0 and 'resnet' in all_individual_scores and 'efficientnet' in all_individual_scores:
            for i in range(num_genuine):
                if i < len(all_individual_scores['resnet']) and i < len(all_individual_scores['efficientnet']):
                    avg_individual = (all_individual_scores['resnet'][i] + all_individual_scores['efficientnet'][i]) / 2
                    combined_individual_scores.append(avg_individual)
                else:
                     combined_individual_scores.append(0.0)

        if final_average_score >= 90 or final_best_match_score >= 95:
            verdict = "Genuine"
        else:
            verdict = "Forged"

        return {
            "final_score": final_average_score,
            "best_match_score": final_best_match_score,
            "verdict": verdict,
            "individual_scores": combined_individual_scores
        }

    except Exception as e:
        print(f"Error during model inference or result calculation: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred during verification processing.")