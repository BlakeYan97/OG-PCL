import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, ConcatDataset
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from transform0824 import RadHARDatasetMultiView
from PC1L_OG import ParallelCNN_SingleLSTM_OG
import os
import json
from torchvision import transforms

batch_size = 16
num_epochs = 100
learning_rate = 1e-4
device = torch.device('cuda:0')
k_folds = 5

num_workers = 8
prefetch_factor = 4
persistent_workers = True

save_dir = "/home/user/yjq/RadHAR_Models/Cross_Val/PCL_OG/PCL_OG_Json"
os.makedirs(save_dir, exist_ok=True)

data_train = np.load("/mnt/disk2/YJQ/Extracted_RadHAR/train_all.npz", allow_pickle=True)
data_test = np.load("/mnt/disk2/YJQ/Extracted_RadHAR/test_all.npz", allow_pickle=True)

features_train = data_train['arr_0']
labels_train = data_train['arr_1']
features_test = data_test['arr_0']
labels_test = data_test['arr_1']

unique_labels = sorted(set(labels_train))
label_map = {label: i for i, label in enumerate(unique_labels)}
label_ids_train = np.array([label_map[l] for l in labels_train])
label_ids_test = np.array([label_map[l] for l in labels_test])


dataset_train_raw = RadHARDatasetMultiView(
    "/mnt/disk2/YJQ/Extracted_RadHAR/train_all.npz",
    label_map=label_map,
    transform=None
)


dataset_train_aug = RadHARDatasetMultiView(
    "/mnt/disk2/YJQ/Extracted_RadHAR/train_all.npz",
    label_map=label_map,
    augment=True  
)

test_dataset = RadHARDatasetMultiView(
    "/mnt/disk2/YJQ/Extracted_RadHAR/test_all.npz",
    label_map=label_map
)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, prefetch_factor=prefetch_factor,
                         persistent_workers=persistent_workers)

params = sum(p.numel() for p in ParallelCNN_SingleLSTM_OG(num_classes=len(label_map)).parameters() if p.requires_grad) / 1e6
print(f"Model parameters: {params:.2f} M")


def train(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for (top, front, side), labels in loader:
        top, front, side = top.to(device), front.to(device), side.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(top, front, side)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for (top, front, side), labels in loader:
            top, front, side = top.to(device), front.to(device), side.to(device)
            labels = labels.to(device)
            outputs = model(top, front, side)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(probs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    loss = total_loss / total
    accuracy = correct / total
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    return loss, accuracy, precision, recall, f1, weighted_f1, all_preds, all_labels, all_probs


skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
fold_models = []

for fold, (train_idx, val_idx) in enumerate(skf.split(features_train, label_ids_train)):
    print(f"\n================ Fold {fold+1}/{k_folds} ================")


    train_subset_raw = Subset(dataset_train_raw, train_idx)

    train_subset_aug = Subset(dataset_train_aug, train_idx)

    train_subset = ConcatDataset([train_subset_raw, train_subset_aug])

    val_subset = Subset(dataset_train_raw, val_idx) 

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,    
                              num_workers=num_workers, prefetch_factor=prefetch_factor,
                              persistent_workers=persistent_workers)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, prefetch_factor=prefetch_factor,
                            persistent_workers=persistent_workers)

    model = ParallelCNN_SingleLSTM_OG(num_classes=len(label_map)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_acc = 0.0
    for epoch in range(num_epochs):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer)
        val_loss, val_acc, _, _, _, _, _, _, _ = evaluate(model, val_loader, criterion)
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = f"/home/user/Models/PCL_OG/PCL_OG0827_fold{fold+1}.pth"
            torch.save(model.state_dict(), save_path)

    fold_models.append(save_path)

all_test_preds, all_test_labels, all_test_probs = [], [], []

for fold, model_path in enumerate(fold_models):
    model = ParallelCNN_SingleLSTM_OG(num_classes=len(label_map)).to(device)
    model.load_state_dict(torch.load(model_path))
    criterion = nn.CrossEntropyLoss()
    _, acc, prec, recall, f1, wf1, preds, labels_eval, probs = evaluate(model, test_loader, criterion)
    print(f"\n📜 Fold {fold+1} Test classification report:")
    print(classification_report(labels_eval, preds, target_names=list(label_map.keys()), digits=4))
    all_test_preds.extend(preds)
    all_test_labels.extend(labels_eval)
    all_test_probs.extend(probs)


print("\n📜 Overall Test classification report:")
print(classification_report(all_test_labels, all_test_preds, target_names=list(label_map.keys()), digits=4))

acc_mean = accuracy_score(all_test_labels, all_test_preds)
prec_mean = precision_score(all_test_labels, all_test_preds, average='macro')
recall_mean = recall_score(all_test_labels, all_test_preds, average='macro')
f1_mean = f1_score(all_test_labels, all_test_preds, average='macro')
wf1_mean = f1_score(all_test_labels, all_test_preds, average='weighted')

print("\n📊 Final Test Results (Cross-Validation Averaged Models):")
print(f"Accuracy: {acc_mean:.4f}, Precision: {prec_mean:.4f}, Recall: {recall_mean:.4f}")
print(f"Macro-F1: {f1_mean:.4f}, Weighted-F1: {wf1_mean:.4f}")

def save_model_metrics(model_name, accuracy, precision, recall, f1, wf1, params, save_path="results.json"):
    result = {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "weighted_f1": wf1,
        "params": params
    }
    with open(save_path, "a") as f:
        json.dump(result, f)
        f.write("\n")

save_model_metrics("PC1L_OG", acc_mean, prec_mean, recall_mean, f1_mean, wf1_mean, params,
                   save_path="/home/user/Models/PCL_OG/PCL_OG_Json/PC1L_OG_0827.json")
