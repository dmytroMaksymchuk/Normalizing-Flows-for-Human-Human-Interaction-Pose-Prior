import torch
from torch.utils.data import DataLoader

from data_loader.Hi4DMultiSequence import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from smplx.models.pairVAE import PairVAE, vae_loss
from src.utils.utils import export_pair_obj


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Paths (edit these) ----
    vposer_dir = r"../../vposer/V02_05"  # VPoser model folder with snapshots/
    smplx_npz = r"../smplx/smplx/SMPLX_NEUTRAL.npz"  # BodyModel file
    out_vis_dir = r"./debug_exports_all"

    # ---- Load frozen VPoser ----
    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True
    )
    vp = vp.to(device)

    # ---- Body model for exporting meshes (CPU is OK) ----
    bm = BodyModel(bm_fname=smplx_npz).to("cpu")

    # ---- Dataset / loader ----
    hi4d_root = r"D:/Hi4D"  # root that contains pair00, pair01, ...
    ds = Hi4DMultiSequence(hi4d_root)
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0, drop_last=True)

    # ---- PairVAE ----
    model = PairVAE(vposer=vp, joint_latent_dim=32, use_means=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ---- Train ----
    beta_kl = 1e-3
    epochs = 70

    for ep in range(epochs):
        model.train()
        rec_acc, kl_acc, n = 0.0, 0.0, 0

        for poseA, poseB, goA, goB, trA, trB, frame_id in dl:
            poseA = poseA.to(device)  # [B,21,3]
            poseB = poseB.to(device)

            out = model(poseA, poseB)
            loss, logs = vae_loss(poseA, poseB, out, beta_kl=beta_kl)

            opt.zero_grad()
            loss.backward()
            opt.step()

            rec_acc += logs["rec"]
            kl_acc += logs["kl"]
            n += 1


        print(f"epoch {ep:04d}  rec={rec_acc/n:.4f}  kl={kl_acc/n:.4f}  beta={beta_kl}")

        # Export a reconstruction every so often (pick a deterministic batch)
        if ep % 5 == 0:
            model.eval()

            indicies = [70, 220, 350]

            for ind in indicies:
                poseA, poseB, goA, goB, trA, trB, frame_id = ds[ind]
                poseA = poseA.unsqueeze(0).to(device)
                poseB = poseB.unsqueeze(0).to(device)

                # transforms should match bm device (cpu in your code)
                goA = goA.unsqueeze(0).to("cpu")
                goB = goB.unsqueeze(0).to("cpu")
                trA = trA.unsqueeze(0).to("cpu")
                trB = trB.unsqueeze(0).to("cpu")

                out = model(poseA, poseB)

                export_pair_obj(
                    bm=bm,
                    poseA=poseA, poseB=poseB,
                    goA=goA, goB=goB,
                    trA=trA, trB=trB,
                    out=out,
                    out_dir=out_vis_dir,
                    tag=f"frame{frame_id}_ep{ep:04d}",
                )

                print(f"Wrote OBJs to {out_vis_dir} (open in Blender/MeshLab).")

    # Save weights
    torch.save(model.state_dict(), "pairvae_hi4d_pair00_seq.pt")
    print("Saved pairvae_hi4d_pair00_seq.pt")


if __name__ == "__main__":
    main()