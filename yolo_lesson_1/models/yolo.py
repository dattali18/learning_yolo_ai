""""
Created by Daniel Attali
"""

import torch
import torch.nn as nn


class YOLOv1(nn.Module):
    def __init__(self, num_classes=20, num_boxes=2):
        super(YOLOv1, self).__init__()
        self.num_classes = num_classes
        self.num_boxes = num_boxes

        # Backbone (inspired by GoogLeNet)
        self.features = self._make_conv_layers()

        # Detection head
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 1024, 4096),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(4096, 7 * 7 * (num_boxes * 5 + num_classes))
        )

    def _make_conv_layers(self):
        # Simplified architecture (24 conv layers)
        layers = []
        in_channels = 3

        # Architecture: (out_channels, kernel_size, stride, padding)
        config = [
            (64, 7, 2, 3),
            'M',  # MaxPool
            (192, 3, 1, 1),
            'M',
            (128, 1, 1, 0),
            (256, 3, 1, 1),
            (256, 1, 1, 0),
            (512, 3, 1, 1),
            'M',
            # Repeat 4 times
            *[(256, 1, 1, 0), (512, 3, 1, 1)] * 4,
            (512, 1, 1, 0),
            (1024, 3, 1, 1),
            'M',
            # Repeat 2 times
            *[(512, 1, 1, 0), (1024, 3, 1, 1)] * 2,
            (1024, 3, 1, 1),
            (1024, 3, 2, 1),
            (1024, 3, 1, 1),
            (1024, 3, 1, 1),
        ]

        for layer_config in config:
            if layer_config == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                out_ch, k, s, p = layer_config
                layers.extend([
                    nn.Conv2d(in_channels, out_ch, k, s, p),
                    nn.BatchNorm2d(out_ch),
                    nn.LeakyReLU(0.1)
                ])
                in_channels = out_ch

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.fc(x)
        # Reshape to (batch, 7, 7, 30)
        return x.reshape(-1, 7, 7, self.num_boxes * 5 + self.num_classes)


# Test
if __name__ == "__main__":
    model = YOLOv1()
    x = torch.randn(1, 3, 448, 448)
    out = model(x)
    print(f"Output shape: {out.shape}")  # Should be [1, 7, 7, 30]