import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool

class DrugGNN(nn.Module):

    def __init__(self, hidden=64):
        super().__init__()

        self.conv1 = GCNConv(3, hidden)
        self.conv2 = GCNConv(hidden, hidden)

        self.fc = nn.Linear(hidden, hidden)

    def forward(self, x, edge_index, batch):

        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()

        x = global_mean_pool(x, batch)

        return self.fc(x)
