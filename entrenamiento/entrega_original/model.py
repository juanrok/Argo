import torch.nn as nn
def build_classifier(in_dim=1024, hidden=256, dropout=0.3):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, 1))
