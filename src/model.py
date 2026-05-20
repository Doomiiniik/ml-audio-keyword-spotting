import torch
import torch.nn as nn
import torch.nn.functional as F

class KeywordCNN_Lite(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # 1) ZMNIEJSZAMY LICZBĘ KANAŁÓW 16→8
        # Powód: 2× mniej operacji, 2× szybszy forward/backward
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)   # -> [8, 32, 64]
        )

        # 2) DRUGA WARSTWA TEŻ MNIEJSZA 32→16
        # Powód: 4× mniej FLOPs niż 32 kanały
        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)   # -> [16, 16, 32]
        )

        # 3) USUWAMY TRZECIĄ WARSTWĘ
        # Powód: największy koszt obliczeniowy — out
        # Zamiast tego dajemy jedną lekką konwolucję
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # 4) GAP — zostawiamy, bo jest super wydajny
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # 5) FC — tylko 16 kanałów, więc ultra tanie
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
