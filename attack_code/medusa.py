import torch
import torch.nn.functional as F
import os
import json
from PIL import Image
from torchvision.transforms import ToPILImage
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
from open_clip import create_model_from_pretrained, get_tokenizer
import random
import torch.nn as nn


inner_mu = 1  # Inner loop momentum
outer_mu = 1  # Outer loop momentum
beta = 1 / 255    # Inner loop update step size
alpha = 1 / 255   # Outer loop update step size
tau = 0.07      # Temperature coefficient
epsilon =  16 / 255  # Perturbation range
outer_iterations = 100  # Outer loop iterations
inner_iterations = 5    # Inner loop iterations


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# ----------------------------
# Model name list
# ----------------------------
model_names = [
    "openai/clip-vit-base-patch16",
    "ryanyip7777/pmc_vit-l-14_hf",
    "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    #...
]

# Load labels data (to compute text embeddings)
def load_labels(jsonl_path):
    labels = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if 'caption' in data:
                    labels.append(data['caption'])
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON line: {line}")
    return labels


jsonl_path1 = 'Pneumonia.jsonl'
jsonl_path2 = 'no_findings.jsonl'
labels1 = load_labels(jsonl_path1)
labels2 = load_labels(jsonl_path2)
all_labels = labels1 + labels2
print(f"Successfully loaded {len(all_labels)} labels")

# Function to load new models
def load_biomed_clip_model(mname, device):
    model, preprocess = create_model_from_pretrained(mname)
    tokenizer = get_tokenizer(mname)
    model = model.to(device)
    with torch.no_grad():
        texts = tokenizer(all_labels, context_length=256).to(device)
        _, target_text_features_all, _ = model(None, texts)
        target_text_features_all = target_text_features_all.detach()

    return {
        'model_name': mname,
        'model': model,
        'processor': preprocess,
        'target_text_features': target_text_features_all,
        'mean': torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1),
        'std': torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    }

# Initialize model information list
model_info_list = []
for mname in model_names:
    if mname == "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224" or mname == "hf-hub:mgbam/OpenCLIP-BiomedCLIP-Finetuned":
        model_info = load_biomed_clip_model(mname, device)
        model_info_list.append(model_info)
    else:
        model = CLIPModel.from_pretrained(mname).to(device)
        model.eval()
        processor = CLIPProcessor.from_pretrained(mname)
        if hasattr(processor, "feature_extractor"):
            if hasattr(processor.feature_extractor, "image_mean") and hasattr(processor.feature_extractor, "image_std"):
                mean = torch.tensor(processor.feature_extractor.image_mean, device=device).view(1, 3, 1, 1)
                std = torch.tensor(processor.feature_extractor.image_std, device=device).view(1, 3, 1, 1)
            else:
                mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
                std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        else:
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

        with torch.no_grad():
            inputs = processor(text=all_labels, return_tensors="pt", max_length=77, padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            text_features = model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            text_features = text_features.detach()

        model_info_list.append({
            'model_name': mname,
            'model': model,
            'processor': processor,
            'target_text_features': text_features,
            'mean': mean,
            'std': std
        })

for model_info in model_info_list:
    print(f"Model Name: {model_info['model_name']}")

# ----------------------------
# Dataset definition
# ----------------------------
class MedicalImageDataset(Dataset):
    def __init__(self, image_folder, transform=None):
        self.image_paths = [os.path.join(image_folder, f) for f in os.listdir(image_folder)
                            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            processed = self.transform(images=image, return_tensors="pt")
            image = processed["pixel_values"][0]
        return image, img_path


image_folder = 'images'
dataset = MedicalImageDataset(image_folder, transform=CLIPProcessor.from_pretrained(model_names[0]))
dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

def select_outer_model(model_info_list):
    return random.choice(model_info_list)

def compute_irm_penalty(pos_sim, neg_sim, tau, loss):
    scale = torch.tensor(1.0, device=loss.device, requires_grad=True)
    scaled_loss = loss * scale
    grad_scale = torch.autograd.grad(scaled_loss, [scale], create_graph=True)[0]
    penalty = torch.sum(grad_scale ** 2)
    return penalty

def meta_learning_training(
    model_info_list, orig_image, inner_mu, outer_mu, beta, alpha, tau, epsilon,
    outer_iterations=100, inner_iterations=5, lambda_reg=0.5,
    irm_lambda=0.1
):
    adv_image = orig_image.clone().detach()
    outer_momentum = torch.zeros_like(orig_image)
    shared_inner_momentum = torch.zeros_like(orig_image)
    adv_image.requires_grad_(True)

    for out_iter in range(outer_iterations):
        outer_model_info = select_outer_model(model_info_list)
        outer_model = outer_model_info['model']
        outer_target_text_features = outer_model_info['target_text_features']
        outer_model_name = outer_model_info['model_name']

        for inner_iter in range(inner_iterations):
            grad_record = []
            losses = []
            irm_penalty_list = []

            for model_info in model_info_list:
                if model_info == outer_model_info:
                    continue

                model = model_info['model']
                target_text_features = model_info['target_text_features']
                model_name = model_info['model_name']

                norm_image = (adv_image - model_info['mean']) / model_info['std']

                if model_name in [
                    "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                    "hf-hub:mgbam/OpenCLIP-BiomedCLIP-Finetuned"
                ]:
                    image_features, _, _ = model(norm_image, None)
                else:
                    image_features = model.get_image_features(norm_image)

                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                pos_features = target_text_features[:32]
                neg_features = target_text_features[32:]

                pos_sim = image_features @ pos_features.t()
                neg_sim = image_features @ neg_features.t()

                numerator = torch.exp(pos_sim / tau).sum(dim=1)
                denominator = numerator + torch.exp(torch.clamp(neg_sim, max=20) / tau).sum(dim=1)
                raw_loss = -torch.log(numerator / denominator).mean()

                irm_penalty_val = compute_irm_penalty(pos_sim, neg_sim, tau, raw_loss)
                irm_penalty_list.append(irm_penalty_val)

                loss_with_irm = raw_loss + irm_lambda * irm_penalty_val
                losses.append(loss_with_irm.item())

                mean_loss = torch.mean(torch.tensor(losses))
                norm_loss = loss_with_irm / mean_loss

                grad = torch.autograd.grad(norm_loss, adv_image, retain_graph=True)[0]
                grad = grad / (grad.norm() + 1e-8)
                grad_record.append(grad.detach())

            for grad in grad_record:
                shared_inner_momentum = inner_mu * shared_inner_momentum + grad
            adv_image = adv_image - beta * shared_inner_momentum.sign()

            delta = torch.clamp(adv_image - orig_image, -epsilon, epsilon)
            adv_image = torch.clamp(orig_image + delta, 0, 1)

        if out_iter % 20 == 0:
            print(f"[outer_iter {out_iter}/{outer_iterations}, inner_iter {inner_iter + 1}] Losses for all models:")
            for i, l in enumerate(losses):
                print(f"  Model {i + 1} Loss: {l:.4f}")

        adv_image.requires_grad_(True)
        norm_image = (adv_image - outer_model_info['mean']) / outer_model_info['std']

        if outer_model_name in [
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
            "hf-hub:mgbam/OpenCLIP-BiomedCLIP-Finetuned"
        ]:
            outer_features, _, _ = outer_model(norm_image, None)
        else:
            outer_features = outer_model.get_image_features(norm_image)

        outer_features = outer_features / outer_features.norm(dim=-1, keepdim=True)

        pos_features = outer_target_text_features[:32]
        neg_features = outer_target_text_features[32:]

        pos_sim = outer_features @ pos_features.t()
        neg_sim = outer_features @ neg_features.t()

        numerator = torch.exp(pos_sim / tau).sum(dim=1)
        denominator = numerator + torch.exp(torch.clamp(neg_sim, max=20) / tau).sum(dim=1)
        outer_loss = -torch.log(numerator / denominator).mean()

        grad_outer = torch.autograd.grad(outer_loss, adv_image, retain_graph=True)[0]
        grad_outer = grad_outer / (grad_outer.norm() + 1e-8)
        shared_inner_momentum = inner_mu * shared_inner_momentum + grad_outer

        adv_image = adv_image - alpha * shared_inner_momentum.sign()

        delta = torch.clamp(adv_image - orig_image, -epsilon, epsilon)
        adv_image = torch.clamp(orig_image + delta, 0, 1)

        if out_iter % 20 == 0:
            print(f"✅ Outer loop {out_iter + 1}/{outer_iterations} completed")

    return adv_image

def cosine_similarity(x: list):
    x = torch.stack(x, dim=0)
    N = x.shape[0]
    x = x.reshape(N, -1)

    norm = torch.norm(x, p=2, dim=1)
    x /= norm.reshape(-1, 1)
    similarity = x @ x.T
    mask = torch.triu(torch.ones(N, N, device=x.device), diagonal=0).to(torch.bool)
    similarity = similarity[mask]
    return torch.mean(similarity).item()

# ----------------------------
# Output directories
# ----------------------------
output_dir = 'attack_img'
sample_dir = os.path.join(output_dir, "medusa_16255")
original_dir = os.path.join(sample_dir, "original")
adversarial_dir = os.path.join(sample_dir, "adversarial")
os.makedirs(original_dir, exist_ok=True)
os.makedirs(adversarial_dir, exist_ok=True)

# ----------------------------
# Main processing loop
# ----------------------------
for image, img_path in dataloader:
    image = image.to(device)
    adv_image = meta_learning_training(
        model_info_list,
        image,
        inner_mu,
        outer_mu,
        beta,
        alpha,
        tau,
        epsilon,
        outer_iterations,
        inner_iterations
    )
    base_name = os.path.basename(img_path[0])
    file_name, ext = os.path.splitext(base_name)

    orig_pil = ToPILImage()(torch.clamp(image.cpu().squeeze(0), 0, 1))
    orig_pil.save(os.path.join(original_dir, file_name + "_original.jpg"))

    adv_pil = ToPILImage()(torch.clamp(adv_image.cpu().squeeze(0), 0, 1))
    adv_pil.save(os.path.join(adversarial_dir, file_name + "_adversarial.jpg"))

    print(f"Processed and saved {base_name}")

print("All adversarial samples have been generated and saved.")
