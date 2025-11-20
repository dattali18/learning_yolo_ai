# test_setup.py
import torch
from models.yolo import YOLOv1
from utils.loss import YOLOLoss

def main():
    device = torch.device("mps")
    model = YOLOv1().to(device)
    criterion = YOLOLoss()

    # Dummy batch
    x = torch.randn(2, 3, 448, 448).to(device)
    target = torch.randn(2, 7, 7, 30).to(device)

    pred = model(x)
    loss = criterion(pred, target)

    print(f"✓ Model output: {pred.shape}")
    print(f"✓ Loss: {loss.item():.4f}")
    print("Everything works!")

if __name__ == "__main__":
    main()