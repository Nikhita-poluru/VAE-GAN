import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import QuantileTransformer
from scipy.stats import ks_2samp

# ─────────────────────────────────────────────
# Config (Speed Optimized)
# ─────────────────────────────────────────────
CSV_PATH = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\data.csv"
OUT_DIR  = "outputs"
SEED = 42

BATCH_SIZE = 128
LATENT_DIM = 32
PRETRAIN_EPOCHS = 25
GAN_EPOCHS = 40
LR_VAE = 2e-4
LR_D   = 2e-4
KL_WEIGHT_MAX = 0.3
CORR_WEIGHT = 0.5
N_CRITIC = 1
SAMPLE_N = 2000
CHECKPOINT_INTERVAL = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)
print("Using device:", DEVICE)

# ─────────────────────────────────────────────
# Load & Preprocess
# ─────────────────────────────────────────────
df = pd.read_csv(CSV_PATH, sep=None, engine='python')
df = df.apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)

data_values = df.values.astype(np.float32)
scaler = QuantileTransformer(output_distribution='normal', random_state=SEED)
data_scaled = scaler.fit_transform(data_values).astype(np.float32)

input_dim = data_scaled.shape[1]

real_corr = torch.tensor(
    np.corrcoef(data_scaled, rowvar=False),
    dtype=torch.float32
).to(DEVICE)

dataset = TensorDataset(torch.tensor(data_scaled))
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# ─────────────────────────────────────────────
# Model Blocks
# ─────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
    def forward(self, x):
        return x + self.net(x)

class Encoder(nn.Module):
    def __init__(self, input_dim, z_dim, hidden=128, depth=2):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.fc_mu = nn.Linear(hidden, z_dim)
        self.fc_logvar = nn.Linear(hidden, z_dim)

    def forward(self, x):
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.fc_mu(h), self.fc_logvar(h)

class Decoder(nn.Module):
    def __init__(self, z_dim, output_dim, hidden=128, depth=2):
        super().__init__()
        self.proj = nn.Linear(z_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out = nn.Linear(hidden, output_dim)

    def forward(self, z):
        h = self.proj(z)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)

class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden=128, depth=2):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h).view(-1)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def reparameterize(mu, logvar):
    std = (0.5 * logvar).exp()
    return mu + std * torch.randn_like(std)

def kl_weight(epoch, total, max_w=KL_WEIGHT_MAX):
    return max_w * min(1.0, epoch / (total * 0.4))

def correlation_loss(fake, target_corr):
    if fake.size(0) < 2:
        return torch.tensor(0.0, device=DEVICE)
    fake_c = fake - fake.mean(0, keepdim=True)
    norm = fake_c.norm(2, dim=0, keepdim=True).clamp(min=1e-8)
    fake_c = fake_c / norm
    synth_corr = fake_c.T @ fake_c / fake.size(0)
    return F.mse_loss(synth_corr, target_corr)

# ─────────────────────────────────────────────
# Instantiate Models
# ─────────────────────────────────────────────
E = Encoder(input_dim, LATENT_DIM).to(DEVICE)
G = Decoder(LATENT_DIM, input_dim).to(DEVICE)
D = Discriminator(input_dim).to(DEVICE)

opt_vae = torch.optim.Adam(E.parameters(), lr=LR_VAE)
opt_g   = torch.optim.Adam(G.parameters(), lr=LR_VAE)
opt_D   = torch.optim.Adam(D.parameters(), lr=LR_D)

# ─────────────────────────────────────────────
# Phase 1: Pretrain VAE
# ─────────────────────────────────────────────
print("\n=== Phase 1: Pretraining VAE ===")

for epoch in range(PRETRAIN_EPOCHS):
    E.train(); G.train()
    total_loss = 0

    for batch_idx, (x,) in enumerate(loader):
        x = x.to(DEVICE)

        mu, logvar = E(x)
        z = reparameterize(mu, logvar)
        x_rec = G(z)

        recon = F.mse_loss(x_rec, x)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()

        if batch_idx % 3 == 0:
            corr = correlation_loss(x_rec, real_corr)
        else:
            corr = torch.tensor(0.0, device=DEVICE)

        loss = recon + kl_weight(epoch, PRETRAIN_EPOCHS) * kl + CORR_WEIGHT * corr

        opt_vae.zero_grad()
        opt_g.zero_grad()
        loss.backward()
        opt_vae.step()
        opt_g.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{PRETRAIN_EPOCHS}  Loss: {total_loss/len(loader):.4f}")

# ─────────────────────────────────────────────
# Phase 2: GAN Fine-tuning
# ─────────────────────────────────────────────
print("\n=== Phase 2: GAN Fine-tuning ===")

for epoch in range(GAN_EPOCHS):
    for batch_idx, (x,) in enumerate(loader):
        x = x.to(DEVICE)
        bs = x.size(0)

        # --- Train Discriminator ---
        mu, logvar = E(x)
        z = reparameterize(mu, logvar)
        fake = G(z).detach()

        real_score = D(x).mean()
        fake_score = D(fake).mean()
        d_loss = fake_score - real_score

        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()

        # --- Train Generator ---
        mu, logvar = E(x)
        z = reparameterize(mu, logvar)
        fake = G(z)

        recon = F.mse_loss(fake, x)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()

        adv_loss = -D(fake).mean()

        if batch_idx % 3 == 0:
            corr = correlation_loss(fake, real_corr)
        else:
            corr = torch.tensor(0.0, device=DEVICE)

        g_loss = recon + kl_weight(epoch, GAN_EPOCHS) * kl + CORR_WEIGHT * corr + 0.3 * adv_loss

        opt_vae.zero_grad()
        opt_g.zero_grad()
        g_loss.backward()
        opt_vae.step()
        opt_g.step()

    print(f"Epoch {epoch+1}/{GAN_EPOCHS}  D: {d_loss.item():.4f}  G: {g_loss.item():.4f}")

# ─────────────────────────────────────────────
# Generate Synthetic Data
# ─────────────────────────────────────────────
E.eval(); G.eval()

with torch.no_grad():
    z = torch.randn(SAMPLE_N, LATENT_DIM).to(DEVICE)
    synth_scaled = G(z).cpu().numpy()

synth = scaler.inverse_transform(synth_scaled)
df_synth = pd.DataFrame(synth, columns=df.columns)

OUTPUT_PATH = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\synthetic_data.csv"
df_synth.to_csv(OUTPUT_PATH, index=False)

print(f"\nSaved {SAMPLE_N} synthetic rows → {OUTPUT_PATH}")

# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────
#print("\n=== KS Test ===")
#for i, col in enumerate(df.columns):
#    stat, pval = ks_2samp(data_values[:, i], synth[:, i])
#    print(f"{col:<40} stat={stat:.4f} p={pval:.4f}")
#
#real_c  = np.corrcoef(data_values, rowvar=False)
#synth_c = np.corrcoef(synth, rowvar=False)
#print("\nCorrelation MSE:", np.mean((real_c - synth_c)**2))

print("\nDone.")
