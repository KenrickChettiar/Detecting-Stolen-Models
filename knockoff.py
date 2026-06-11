import os
import sys
import requests
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.models import resnet18
from safetensors.torch import load_file
import pandas as pd
from torch.utils.data import DataLoader
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import random
import torchvision.transforms.functional as TF
import numpy as np

# --------------------------------
# LOADING A MODEL (EXAMPLE: TARGET MODEL)
# --------------------------------

def make_model():
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model

checkpoint_path = "/home/atml_team045/tml26_task2/target_model/weights.safetensors"  # Replace with your model checkpoint path 
state_dict = load_file(checkpoint_path, device="cpu")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
model = make_model().to(device)
model.load_state_dict(state_dict, strict=True)
model.eval()

def augment_transform(img):
    img = TF.to_tensor(img)
    img = TF.pad(img,padding=4,padding_mode='reflect')

    bias_x = 0.5
    bias_y = -0.25
    jitter = 0.25
    max_shift = 8
    shift_x = int(
        (bias_x + random.uniform(-jitter, jitter))* max_shift)

    shift_y = int(
        (bias_y + random.uniform(-jitter, jitter))* max_shift)
    crop_x = 4 + shift_x
    crop_y = 4 + shift_y
    crop_x = max(0, min(crop_x, 8))
    crop_y = max(0, min(crop_y, 8))
    img = TF.crop(img,top=crop_y,left=crop_x,height=32,width=32)
    if random.random() < 0.5:
        img = TF.hflip(img)
    img = TF.normalize(img,mean=(0.5071, 0.4867, 0.4408),std=(0.2675, 0.2565, 0.2761))
    return img

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408),
                         (0.2675, 0.2565, 0.2761)),
])

data_root = "/home/atml_team045/tml26_task2/data/" 
dataset_augmented = datasets.CIFAR100(root=data_root, train=False, download=True, transform=augment_transform)
dataset_original = datasets.CIFAR100(root=data_root, train=False, download=True, transform=transform)
loader_original = DataLoader(
    dataset_original,
    batch_size=4096,
    shuffle=False
)#Loader for original test set
loader_augmented = DataLoader(
    dataset_augmented,
    batch_size=4096,
    shuffle=False
)#Loader for augmented test set

output_probs_original = []
with torch.no_grad():
    for img,lab in loader_original:
        img = img.to(device)
        logits = model(img)
        logits = logits.cpu()
        output_probs_original.append(logits)

output_probs_original = torch.cat(output_probs_original, dim=0) #victim model logits original

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)

output_probs_augmented = []
with torch.no_grad():
    for img,lab in loader_augmented:
        img = img.to(device)
        logits = model(img)
        logits = logits.cpu()
        output_probs_augmented.append(logits)

output_probs_augmented = torch.cat(output_probs_augmented, dim=0) #victim model logits augmented

diff_between_original_and_augmented = output_probs_original - output_probs_augmented #difference vector of victim model

suspect_model_kl = []
for ind in range(360):
    current_suspect_features = []
    checkpoint_path = f"/home/atml_team045/tml26_task2/suspect_models/suspect_{ind:03d}.safetensors"  # Replace with your model checkpoint path 
    state_dict = load_file(checkpoint_path, device="cpu")

    model = make_model().to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    suspect_model_output_probs_original = []
    with torch.no_grad():
        for img,lab in loader_original:
            img = img.to(device)
            logits = model(img)
            logits = logits.cpu()
            suspect_model_output_probs_original.append(logits)

    suspect_model_output_probs_original = torch.cat(suspect_model_output_probs_original, dim=0)#suspect model logits original

    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)

    suspect_model_output_probs_augmented = []
    with torch.no_grad():
        for img,lab in loader_augmented:
            img = img.to(device)
            logits = model(img)
            # probs = torch.softmax(logits,dim=1)
            # probs = probs.cpu()
            logits = logits.cpu()
            suspect_model_output_probs_augmented.append(logits)

    suspect_model_output_probs_augmented = torch.cat(suspect_model_output_probs_augmented, dim=0)#suspect model logits augmented

    suspect_diff_between_original_and_augmented = suspect_model_output_probs_original - suspect_model_output_probs_augmented#difference vector of suspect model
    
    mse = F.mse_loss(
    suspect_diff_between_original_and_augmented,
    diff_between_original_and_augmented,
    reduction='mean'
    ) #calculating MSE feature between both diff vectors
    
    cosine = F.cosine_similarity(
    suspect_diff_between_original_and_augmented.flatten(),
    diff_between_original_and_augmented.flatten(),
    dim=0
    )#calculating cosine similarity feature between both diff vectors

    current_suspect_features.append(mse)
    current_suspect_features.append(cosine)
    suspect_model_kl.append(current_suspect_features)
    
    with open("/home/atml_team045/tml26_task2/progress.txt", "w") as f:
        f.write(f"Processing suspect_{ind:03d}\n")

suspect_model_kl = torch.tensor(suspect_model_kl)
mat = suspect_model_kl.numpy()
scaler = StandardScaler()
mat = scaler.fit_transform(mat)
gmm = GaussianMixture(
    n_components=2,
    covariance_type='diag',
)
gmm.fit(mat)
probabilities = gmm.predict_proba(mat)
mean_cluster = gmm.means_
print(mean_cluster)
susp_cluster = 50
if mean_cluster[0][0] > mean_cluster[1][0]:
    susp_cluster = 1
else:
    susp_cluster = 0
final_probs = probabilities[:, susp_cluster]#exrtacting prob that suspect model is stolen 



subset_ids = list(range(360))  
confidence_scores = final_probs.tolist()
submission_df = pd.DataFrame({
    "id": subset_ids,
    "score": confidence_scores
})
submission_df.to_csv("submission.csv", index=None)
