import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel
class PairVAE(nn.Module):
    def __init__(self, vposer, joint_latent_dim=32, use_means=False):
        super().__init__()
        self.vposer = vposer
        self.use_means = use_means
        self.latentD = int(vposer.latentD)  # VPoser latent size

        # Freeze VPoser
        self.vposer.eval()
        for p in self.vposer.parameters():
            p.requires_grad = False

        in_dim = 2 * self.latentD
        out_dim = 2 * self.latentD

        self.enc_common = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 32),
            nn.LeakyReLU(),
        )

        self.enc_mu = nn.Linear(32, joint_latent_dim)
        self.enc_logvar = nn.Linear(32, joint_latent_dim)

        self.dec = nn.Sequential(
            nn.Linear(joint_latent_dim, 32),
            nn.LeakyReLU(),
            nn.Linear(32, out_dim),
        )

    def reparameterize(self, mu, logvar):
        # Reparameterization trick: z = mu + eps * sigma, eps ~ N(0, I)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, poseA, poseB):
        # Encode each person -> Normal distribution
        qza = self.vposer.encode(poseA)
        qzb = self.vposer.encode(poseB)

        za = qza.mean if self.use_means else qza.rsample()
        zb = qzb.mean if self.use_means else qzb.rsample()

        x = torch.cat([za, zb], dim=-1)
        x = self.enc_common(x)
        muZ = self.enc_mu(x)
        logvarZ = self.enc_logvar(x)
        return muZ, logvarZ

    def decode(self, Z):
        out = self.dec(Z)
        za_hat, zb_hat = torch.split(out, [self.latentD, self.latentD], dim=-1)

        # Decode -> dict containing 'pose_body'
        poseA_hat = self.vposer.decode(za_hat)["pose_body"]
        poseB_hat = self.vposer.decode(zb_hat)["pose_body"]
        return {"poseA_hat": poseA_hat, "poseB_hat": poseB_hat}

    def forward(self, poseA, poseB):
        muZ, logvarZ = self.encode(poseA, poseB)
        Z = self.reparameterize(muZ, logvarZ)
        out = self.decode(Z)
        poseA_hat = out["poseA_hat"]
        poseB_hat = out["poseB_hat"]

        return {"poseA_hat": poseA_hat, "poseB_hat": poseB_hat, "muZ": muZ, "logvarZ": logvarZ}

    @torch.no_grad()
    def sample(self, num_samples, device=None):
        self.eval()
        device = device or next(self.parameters()).device

        Z = torch.randn(num_samples, self.enc_mu.out_features, device=device)  # Z ~ N(0, I)
        out = self.dec(Z)
        za_hat, zb_hat = torch.split(out, [self.latentD, self.latentD], dim=-1)

        poseA = self.vposer.decode(za_hat)["pose_body"]  # [N, 21, 3]
        poseB = self.vposer.decode(zb_hat)["pose_body"]
        return {"Z": Z, "poseA": poseA, "poseB": poseB}

def kl_standard_normal(mu, logvar):
    # KL(q(Z|x) || N(0,I)) for diagonal Gaussian
    return 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=-1)

def vae_loss(poseA, poseB, out, beta_kl=1e-3):
    rec = F.l1_loss(out["poseA_hat"], poseA) + F.l1_loss(out["poseB_hat"], poseB)
    kl = kl_standard_normal(out["muZ"], out["logvarZ"]).mean()
    return rec + beta_kl * kl, {"rec": rec.item(), "kl": kl.item()}

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = np.load(r"D:/Hi4D/pair00/dance00/smpl/000010.npz", allow_pickle=True)
    body_pose = data["body_pose"]  # (2, 69)

    vposer_dir = "../../vposer/V02_05"
    smplx_path = "../../smplx/smplx/SMPLX_MALE.npz"

    bm = BodyModel(bm_fname=smplx_path).to('cpu')
    vp, ps = load_model(vposer_dir, model_code=VPoser,
                        remove_words_in_model_weights='vp_model.',
                        disable_grad=True)
    vp = vp.to('cpu')
    model = PairVAE(vposer=vp, joint_latent_dim=32, use_means=False).to(device)

    poseA = torch.tensor(body_pose[0, :63], dtype=torch.float32).view(1, 21, 3).to(device)
    poseB = torch.tensor(body_pose[1, :63], dtype=torch.float32).view(1, 21, 3).to(device)

    out = model(poseA, poseB)
    print(out["poseA_hat"].shape, out["poseB_hat"].shape)  # should be (B,21,3) [file:31]

