# Load in trained pairVAE model
# Encode them to latent space
# Perform PCA on the latent vectors
# Visualize the first two principal components
# Color the points by the action label

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import matplotlib
# Change back end
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from src.models.pairVAE import PairVAE
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser

showPCA = True
showTSNE = True

saveFigs = True

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vposer_dir = r"../../../vposer/V02_05"

    # Load frozen VPoser
    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True
    )
    vp = vp.to(device)

    # DataLoader
    hi4d_root = r"D:/Hi4D"  # root that contains pair00, pair01, ...
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=("*/*/smplx_npz/*.npz",)
    )
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)

    # Model
    model = PairVAE(vposer=vp, joint_latent_dim=32, use_means=False).to(device)

    # Load trained model weights
    model_path = r"../../train/trained_models/whole_smplx_pairvae.pt"
    model.load_state_dict(torch.load(model_path, map_location=device))

    # action_labels = ["dance", "fight", "basketball", "highfive", "hug"]
    action_labels = ["dance", "hug"]
    latent_vectors = []


    max_samples = 300
    for poseA, poseB, goA, goB, trA, trB, _, _, file_string in dl:
        action = file_string[0].split('/')[1][:-2]
        if action not in action_labels:
            continue
        print("Processing action:", action)
        poseA = poseA.to(device)
        poseB = poseB.to(device)

        with torch.no_grad():
            mu, logvar = model.encode(poseA, poseB)
            z = model.reparameterize(mu, logvar)
            latent_vectors.append((z.cpu().numpy().squeeze(), action))

        if len(latent_vectors) >= max_samples:
            break

    # Prepare data for PCA
    latent_vectors_np = np.array([lv[0] for lv in latent_vectors])
    actions = [lv[1] for lv in latent_vectors]

    if showPCA:
        pca = PCA(n_components=2)
        latent_2d = pca.fit_transform(latent_vectors_np)

        # Plotting
        plt.figure(figsize=(10, 8))
        for action in action_labels:
            idxs = [i for i, a in enumerate(actions) if a == action]
            plt.scatter(latent_2d[idxs, 0], latent_2d[idxs, 1], label=action, alpha=0.6)
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.title('PCA of PairVAE Latent Space')
        plt.legend()
        plt.grid()
        if saveFigs:
            outdir = 'output/'
            for a in action_labels:
                outdir = outdir + f'_{a}'
            os.makedirs(outdir, exist_ok=True)
            plt.savefig(os.path.join(outdir, 'PCA_latent_space.png'))
        plt.show()

    from sklearn.manifold import TSNE
    import math

    if showTSNE:
        perplexities = [5, 10, 15, 20, 25, 30, 35]

        n_perp = len(perplexities)
        n_cols = 3
        n_rows = math.ceil(n_perp / n_cols)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)

        for idx, perp in enumerate(perplexities):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]

            print(f"Computing t-SNE with perplexity={perp}...")
            tsne = TSNE(
                n_components=2,
                perplexity=perp,
                learning_rate='auto',
                init='random',
                random_state=42,
            )
            latent_2d = tsne.fit_transform(latent_vectors_np)

            for action in action_labels:
                idxs = [i for i, a in enumerate(actions) if a == action]
                ax.scatter(latent_2d[idxs, 0], latent_2d[idxs, 1], label=action, alpha=0.6)

            ax.set_xlabel('t-SNE Dimension 1')
            ax.set_ylabel('t-SNE Dimension 2')
            ax.set_title(f'perplexity = {perp}')
            ax.grid(True)

        # Put legend once (e.g., on the last axis) or as a single figure legend
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right')

        plt.tight_layout()

        if saveFigs:
            outdir = 'output/'
            for a in action_labels:
                outdir = outdir + f'_{a}'
            os.makedirs(outdir, exist_ok=True)
            plt.savefig(os.path.join(outdir, 'TSNE_latent_space.png'))


        plt.show()









