
import os
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import ks_2samp
import matplotlib.pyplot as plt
from tqdm import tqdm

# ----------------------------
# User config 
# ----------------------------
CSV_PATH = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\data.csv"
OUT_DIR = "outputs"
SEED = 42
BATCH_SIZE = 128
LATENT_DIM = 32
PRETRAIN_EPOCHS = 30        
GAN_EPOCHS = 60             
LR_VAE = 1e-3
LR_D = 1e-4
KL_WEIGHT = 0.01
ADV_WEIGHT = 0.2
FM_WEIGHT = 1.0             
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAMPLE_N = 2000             
CHECKPOINT_INTERVAL = 5

os.makedirs(OUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


def to_numpy(t):
    return t.detach().cpu().numpy()

def save_checkpoint(state, filename):
    torch.save(state, filename)

# ----------------------------
# Load & preprocess data
# ----------------------------
df = pd.read_csv(CSV_PATH, sep=None, engine='python')  
df = df.apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)
print("Loaded data shape (rows, cols):", df.shape)
data_values = df.values.astype(np.float32)

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_values)
input_dim = data_scaled.shape[1]

dataset = TensorDataset(torch.tensor(data_scaled))
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# ----------------------------
# Model definitions (MLP)
# ----------------------------
class Encoder(nn.Module):
    def __init__(self, input_dim, z_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, z_dim)
        self.fc_logvar = nn.Linear(128, z_dim)

    def forward(self, x):
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h), h  

class Decoder(nn.Module):
    def __init__(self, z_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)  
        )

    def forward(self, z):
        return self.net(z)

# discriminator with spectral norm
def SNLinear(in_f, out_f):
    return nn.utils.spectral_norm(nn.Linear(in_f, out_f))

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            SNLinear(input_dim, 256),
            nn.LeakyReLU(0.2),
            SNLinear(256, 128),
            nn.LeakyReLU(0.2),
        )
        self.out = SNLinear(128, 1)

    def forward(self, x, return_feature=False):
        h = self.net[0](x)  
        
        h_full = self.net(x)
        logits = self.out(h_full)
        if return_feature:
            return logits.view(-1), h_full
        return logits.view(-1)

# ----------------------------
# Instantiate
# ----------------------------
E = Encoder(input_dim, LATENT_DIM).to(DEVICE)
G = Decoder(LATENT_DIM, input_dim).to(DEVICE)
D = Discriminator(input_dim).to(DEVICE)

# Optimizers
opt_vae = torch.optim.Adam(list(E.parameters()) + list(G.parameters()), lr=LR_VAE)
opt_D = torch.optim.Adam(D.parameters(), lr=LR_D)
opt_G = torch.optim.Adam(list(G.parameters()) + list(E.parameters()), lr=LR_VAE * 0.5)  # fine-tune joint

mse = nn.MSELoss(reduction='mean')
bce = nn.BCEWithLogitsLoss()

# ----------------------------
# Reparameterize
# ----------------------------
def reparameterize(mu, logvar):
    std = (0.5 * logvar).exp()
    eps = torch.randn_like(std)
    return mu + eps * std

# ----------------------------
# Pretrain VAE
# ----------------------------
print("=== Pretraining VAE for {} epochs ===".format(PRETRAIN_EPOCHS))
for epoch in range(PRETRAIN_EPOCHS):
    E.train(); G.train()
    running_recon = 0.0; running_kl = 0.0; n = 0
    pbar = tqdm(loader, desc=f"Pretrain epoch {epoch+1}/{PRETRAIN_EPOCHS}")
    for batch in pbar:
        x = batch[0].to(DEVICE)
        mu, logvar, _ = E(x)
        z = reparameterize(mu, logvar)
        x_rec = G(z)
        recon_loss = mse(x_rec, x)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + KL_WEIGHT * kl

        opt_vae.zero_grad()
        loss.backward()
        opt_vae.step()

        running_recon += float(recon_loss) * x.size(0)
        running_kl += float(kl) * x.size(0)
        n += x.size(0)
        pbar.set_postfix({"recon":running_recon/n, "kl":running_kl/n})

    # save checkpoint occasionally
    if (epoch+1) % CHECKPOINT_INTERVAL == 0:
        save_checkpoint({
            'epoch': epoch+1,
            'E': E.state_dict(),
            'G': G.state_dict(),
            'scaler': scaler,
        }, os.path.join(OUT_DIR, f"pretrain_checkpoint_ep{epoch+1}.pt"))

# ----------------------------
# Adversarial fine-tuning (VAE-GAN)
# ----------------------------
print("=== Adversarial fine-tuning (VAE-GAN) for {} epochs ===".format(GAN_EPOCHS))
for epoch in range(GAN_EPOCHS):
    E.train(); G.train(); D.train()
    pbar = tqdm(loader, desc=f"GAN epoch {epoch+1}/{GAN_EPOCHS}")
    for batch in pbar:
        x = batch[0].to(DEVICE)
        bs = x.size(0)

        # ---------------------
        # Train Discriminator
        # ---------------------
        with torch.no_grad():
            mu, logvar, _ = E(x)
            z = reparameterize(mu, logvar)
            x_rec = G(z)

        real_logits = D(x)
        fake_logits = D(x_rec.detach())

        d_loss = (bce(real_logits, torch.ones_like(real_logits)) +
                  bce(fake_logits, torch.zeros_like(fake_logits))) * 0.5

        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()

        # ---------------------
        # Train Generator (Decoder) + Encoder (to keep posterior reasonable)
        # ---------------------
        mu, logvar, feat_e = E(x)
        z = reparameterize(mu, logvar)
        x_rec = G(z)

        # VAE losses
        recon_loss = mse(x_rec, x)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Adversarial loss (want discriminator to label rec as real)
        fake_logits_for_G = D(x_rec)
        adv_loss = bce(fake_logits_for_G, torch.ones_like(fake_logits_for_G))

        # Feature-matching: match discriminator intermediate features on real vs fake
        # We'll extract features by forwarding through D.net manually
        # Simpler approach: use discriminator's penultimate layer outputs via a hook -
        # but we can approximate by using D.net output (128-d features)
        real_feat = D.net(x).detach()
        fake_feat = D.net(x_rec)
        fm_loss = F.mse_loss(fake_feat, real_feat)

        total_gen_loss = recon_loss + KL_WEIGHT * kl + ADV_WEIGHT * adv_loss + FM_WEIGHT * fm_loss

        opt_G.zero_grad()
        opt_vae.zero_grad()
        total_gen_loss.backward()
        opt_G.step()
        opt_vae.step()

        pbar.set_postfix({
            "d_loss": float(d_loss.item()),
            "recon": float(recon_loss.item()),
            "kl": float(kl.item()),
            "adv": float(adv_loss.item()),
            "fm": float(fm_loss.item())
        })

    # Checkpointing
    if (epoch+1) % CHECKPOINT_INTERVAL == 0:
        save_checkpoint({
            'epoch': epoch+1,
            'E': E.state_dict(),
            'G': G.state_dict(),
            'D': D.state_dict(),
            'opt_G': opt_G.state_dict(),
            'opt_D': opt_D.state_dict(),
            'scaler': scaler,
        }, os.path.join(OUT_DIR, f"gan_checkpoint_ep{epoch+1}.pt"))

# ----------------------------
# Generate synthetic data
# ----------------------------
E.eval(); G.eval()
with torch.no_grad():
    z = torch.randn(SAMPLE_N, LATENT_DIM, device=DEVICE)
    synth_scaled = G(z).cpu().numpy()
synth = scaler.inverse_transform(synth_scaled)
df_synth = pd.DataFrame(synth, columns=df.columns)

# Post-process "quality" column: round to integer and clip to 1-5
if 'quality' in df_synth.columns:
    df_synth['quality'] = df_synth['quality'].round().clip(1, 5).astype(int)

OUTPUT_PATH = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\synthetic_data.csv"

print("Saved synthetic_data.csv to", OUT_DIR)
df_synth.to_csv(OUTPUT_PATH, index=False)

