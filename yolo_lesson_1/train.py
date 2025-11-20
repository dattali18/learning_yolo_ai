import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from models.yolo import YOLOv1
from utils.dataset import VOCDataset
from utils.loss import YOLOLoss
from tqdm import tqdm
import os


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0

    for images, targets in tqdm(dataloader, desc="Training"):
        images = images.to(device)
        targets = targets.to(device)

        # Forward
        predictions = model(images)
        loss = criterion(predictions, targets)

        # Check for NaN
        if torch.isnan(loss):
            print("Warning: NaN loss detected, skipping batch")
            continue

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


def main():
    # Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters (start conservative for M5)
    BATCH_SIZE = 8  # Smaller for MPS stability
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 135  # YOLO paper uses 135
    WEIGHT_DECAY = 5e-4

    # Dataset
    print("Loading dataset...")
    train_dataset = VOCDataset('./data/VOCdevkit/VOC2012', split='train')
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # MPS limitation
        pin_memory=False
    )

    # Model
    model = YOLOv1(num_classes=20, num_boxes=2).to(device)

    # Initialize weights
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, 0, 0.01)
            torch.nn.init.constant_(m.bias, 0)

    criterion = YOLOLoss(S=7, B=2, C=20)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # LR schedule (paper: 75 epochs @ 1e-2, 30 @ 1e-3, 30 @ 1e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[75, 105], gamma=0.1)

    # Training loop
    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        avg_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] - Loss: {avg_loss:.4f} - LR: {scheduler.get_last_lr()[0]:.6f}")

        # Save checkpoints
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f'checkpoints/yolo_epoch_{epoch + 1}.pth')
            print(f"✓ Checkpoint saved")


if __name__ == "__main__":
    os.makedirs('checkpoints', exist_ok=True)
    main()