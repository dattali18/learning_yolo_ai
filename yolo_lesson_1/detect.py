import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from models.yolo import YOLOv1
from utils.metrics import decode_predictions
import numpy as np

# VOC classes
CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# Colors for visualization
COLORS = plt.cm.hsv(np.linspace(0, 1, 20)).tolist()


def load_model(checkpoint_path, device):
    model = YOLOv1(num_classes=20, num_boxes=2).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def detect_image(image_path, model, device, conf_threshold=0.3, iou_threshold=0.5):
    """Run detection on single image"""
    # Load and preprocess
    image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = image.size

    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
    ])

    img_tensor = transform(image).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        predictions = model(img_tensor)

    # Decode predictions
    results = decode_predictions(
        predictions,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold
    )

    boxes, scores, classes = results[0]

    # Visualize
    draw = ImageDraw.Draw(image)

    for box, score, cls in zip(boxes, scores, classes):
        x1, y1, x2, y2 = box.cpu().numpy()

        # Scale to original size
        x1 = int(x1 * orig_w)
        y1 = int(y1 * orig_h)
        x2 = int(x2 * orig_w)
        y2 = int(y2 * orig_h)

        # Draw box
        color = tuple(int(c * 255) for c in COLORS[cls][:3])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Draw label
        label = f"{CLASSES[cls]}: {score:.2f}"
        draw.text((x1, y1 - 10), label, fill=color)

    return image, len(boxes)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load model (use untrained for now, or trained checkpoint later)
    model = YOLOv1(num_classes=20, num_boxes=2).to(device)
    # model = load_model('checkpoints/yolo_epoch_100.pth', device)

    # Test image
    image_path = './data/VOCdevkit/VOC2012/JPEGImages/2007_000027.jpg'

    result_image, num_detections = detect_image(
        image_path,
        model,
        device,
        conf_threshold=0.3,
        iou_threshold=0.5
    )

    print(f"Detected {num_detections} objects")

    # Display
    plt.figure(figsize=(12, 8))
    plt.imshow(result_image)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('detection_result.jpg')
    plt.show()


if __name__ == "__main__":
    main()