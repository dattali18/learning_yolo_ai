import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
import xml.etree.ElementTree as ET
import os


class VOCDataset(Dataset):
    def __init__(self, root_dir, split='train', S=7, B=2, C=20, transform=None):
        """
        Args:
            root_dir: Path to VOCdevkit/VOC2012
            split: 'train', 'val', or 'trainval'
            S: Grid size (7x7)
            B: Boxes per cell (2)
            C: Number of classes (20)
        """
        self.root_dir = root_dir
        self.S = S
        self.B = B
        self.C = C
        self.transform = transform or transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
        ])

        # VOC class names
        self.classes = [
            "aeroplane", "bicycle", "bird", "boat", "bottle",
            "bus", "car", "cat", "chair", "cow",
            "diningtable", "dog", "horse", "motorbike", "person",
            "pottedplant", "sheep", "sofa", "train", "tvmonitor"
        ]

        # Load image IDs
        split_file = os.path.join(root_dir, 'ImageSets', 'Main', f'{split}.txt')
        with open(split_file, 'r') as f:
            self.image_ids = [line.strip() for line in f.readlines()]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]

        # Load image
        img_path = os.path.join(self.root_dir, 'JPEGImages', f'{img_id}.jpg')
        image = Image.open(img_path).convert('RGB')

        # Load annotations
        ann_path = os.path.join(self.root_dir, 'Annotations', f'{img_id}.xml')
        boxes, labels = self._parse_annotation(ann_path)

        # Apply transforms
        original_size = image.size  # (width, height)
        image = self.transform(image)

        # Create target tensor
        target = self._encode_target(boxes, labels, original_size)

        return image, target

    def _parse_annotation(self, xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in self.classes:
                continue

            label = self.classes.index(class_name)
            bbox = obj.find('bndbox')

            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)

        return boxes, labels

    def _encode_target(self, boxes, labels, original_size):
        """
        Convert boxes to YOLO format: (S, S, B*5 + C)
        Each box: [x_center, y_center, width, height, confidence]
        """
        target = torch.zeros((self.S, self.S, self.B * 5 + self.C))

        orig_w, orig_h = original_size

        for box, label in zip(boxes, labels):
            xmin, ymin, xmax, ymax = box

            # Normalize to [0, 1]
            x_center = ((xmin + xmax) / 2) / orig_w
            y_center = ((ymin + ymax) / 2) / orig_h
            width = (xmax - xmin) / orig_w
            height = (ymax - ymin) / orig_h

            # Find grid cell
            i = int(self.S * y_center)  # row
            j = int(self.S * x_center)  # col

            # Clamp to valid range
            i = min(i, self.S - 1)
            j = min(j, self.S - 1)

            # Relative position within cell
            x_cell = self.S * x_center - j
            y_cell = self.S * y_center - i

            # If cell doesn't have object yet
            if target[i, j, 4] == 0:
                # First box
                target[i, j, 0:4] = torch.tensor([x_cell, y_cell, width, height])
                target[i, j, 4] = 1  # Confidence

                # Class probabilities
                target[i, j, 10 + label] = 1

        return target


# Download helper
def download_voc(data_dir='./data'):
    """Download Pascal VOC 2012"""
    import torchvision.datasets as datasets

    datasets.VOCDetection(
        root=data_dir,
        year='2012',
        image_set='train',
        download=True
    )
    datasets.VOCDetection(
        root=data_dir,
        year='2012',
        image_set='val',
        download=True
    )
    print(f"Dataset downloaded to {data_dir}")


if __name__ == "__main__":
    # Test
    download_voc()
    dataset = VOCDataset('./data/VOCdevkit/VOC2012', split='train')
    img, target = dataset[0]
    print(f"Image: {img.shape}, Target: {target.shape}")