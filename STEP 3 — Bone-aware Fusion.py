class BoneFusion(nn.Module):

    def __init__(self, drug_dim, bone_dim=6, hidden=64):

        super().__init__()

        self.drug_fc = nn.Linear(drug_dim, hidden)
        self.bone_fc = nn.Linear(bone_dim, hidden)

        self.out = nn.Linear(hidden * 2, 1)

    def forward(self, drug_emb, bone):

        d = F.relu(self.drug_fc(drug_emb))
        b = F.relu(self.bone_fc(bone))

        x = torch.cat([d, b], dim=-1)

        return self.out(x)
