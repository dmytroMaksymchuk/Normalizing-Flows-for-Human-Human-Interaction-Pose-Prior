import torch
from torch.utils.data import DataLoader, random_split

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.body_model.body_model import BodyModel

from models.CINN.cinn_betas_prior import ReactionPrior, reaction_prior_loss
from src.utils.utils import export_pair_obj


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    out_vis_dir = r"../output/cinn_betas_vis"

    # Load frozen VPoser
    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    # Body model (for optional mesh export)
    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None,
    ).to("cpu")

    # Dataset
    hi4d_root = r"D:/Hi4D_fixed"
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=("*/*/smplx_npz/*.npz",),
        exclude_patterns=("pair10/argue10/smplx_npz/*.npz",
                          "pair13/*/smplx_npz/*.npz",
                          "pair17/*/smplx_npz/*.npz",
                          "pair23/highfive23/smplx_npz/*.npz",
                          "pair23/leg23/smplx_npz/*.npz",),
    )

    # Train/val/test split
    dataset_size = len(ds)
    test_ratio = 0.1
    val_ratio = 0.1
    train_ratio = 1.0 - test_ratio - val_ratio  # 0.8
    train_size = int(train_ratio * dataset_size)
    val_size = int(val_ratio * dataset_size)
    test_size = dataset_size - train_size - val_size

    # Fixed seed for reproducibility
    g = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(
        ds,
        [train_size, val_size, test_size],
        generator=g,
    )

    batch_size = 64
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    # Model: conditional reaction prior (cINN)
    # NOTE: Now using conditional flow - no changes to API needed!
    reaction_model = ReactionPrior(
        vposer=vp,
        latentD=int(vp.latentD),
        beta_dim=16,
        n_layers=8,
        hidden_dim=256,
    ).to(device)

    opt = torch.optim.Adam(reaction_model.flow.parameters(), lr=1e-4)

    epochs = 100
    lambda_sym = 1.0
    best_val_loss = float("inf")
    best_model_path = "../output/trained_models/cinn_betas_best.pt"

    print("=" * 60)
    print("Training Conditional Reaction Prior (cINN)")
    print("=" * 60)
    print(f"Loss: Negative Log-Likelihood (NLL)")
    print(f"Model: p(z_B | z_A) with 8 coupling layers")
    print(f"Latent dim: {vp.latentD}")
    print(f"Dataset size: train={train_size}, val={val_size}, test={test_size}")
    print("=" * 60)

    for ep in range(epochs):
        # ----- TRAIN -----
        reaction_model.train()
        train_loss_acc, n_train = 0.0, 0

        for poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_ids in train_dl:
            poseA = poseA.to(device)  # [B, 21, 3]
            poseB = poseB.to(device)
            betasA = betasA.to(device)
            betasB = betasB.to(device)

            # Forward pass - now computes NLL terms
            out = reaction_model(poseA, poseB, betasA, betasB)

            # Loss is now negative log-likelihood (not KL)
            loss, logs = reaction_prior_loss(
                out,
                lambda_sym=lambda_sym
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

            train_loss_acc += logs["loss_total"]
            n_train += 1

        avg_train_loss = train_loss_acc / n_train

        # ----- VALIDATION -----
        reaction_model.eval()
        val_loss_acc, n_val = 0.0, 0

        with torch.no_grad():
            for poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_ids in val_dl:
                poseA = poseA.to(device)
                poseB = poseB.to(device)

                out = reaction_model(poseA, poseB, betasA.to(device), betasB.to(device))
                loss, logs = reaction_prior_loss(
                    out,
                    lambda_sym=lambda_sym
                )

                val_loss_acc += logs["loss_total"]
                n_val += 1

        avg_val_loss = val_loss_acc / n_val

        print(
            f"epoch {ep:04d} "
            f"train_loss={avg_train_loss:.4f} "
            f"val_loss={avg_val_loss:.4f} "
            f"(nll_B={logs['loss_AB']:.4f}, nll_A={logs['loss_BA']:.4f})"
        )

        # Save best model based on validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(reaction_model.state_dict(), best_model_path)
            print(f"  → Saved new best model to: {best_model_path}")

        if ep % 10 == 0:
            reaction_model.eval()
            indices = [20, 50, 70]
            n_reaction_samples = 3

            for ind in indices:
                poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = ds[ind]
                poseA_batch = poseA.unsqueeze(0).to(device)  # [1, 21, 3]
                poseB_gt = poseB.unsqueeze(0).to(device)

                goA = goA.unsqueeze(0).to("cpu")
                goB = goB.unsqueeze(0).to("cpu")
                trA = trA.unsqueeze(0).to("cpu")
                trB = trB.unsqueeze(0).to("cpu")
                betasA = betasA.unsqueeze(0).to("cpu")
                betasB = betasB.unsqueeze(0).to("cpu")

                poseB_samples = reaction_model.sample_reaction(
                    poseA=poseA_batch,
                    betasA=betasA.to(device),
                    betasB=betasB.to(device),
                    n_samples=n_reaction_samples
                )  # [1, n_samples, 21, 3]

                # Export ground truth pair
                export_pair_obj(
                    bm=bm,
                    poseA=poseA_batch.cpu(),
                    poseB=poseB_gt.cpu(),
                    goA=goA, goB=goB,
                    trA=trA, trB=trB,
                    betasA=betasA, betasB=betasB,
                    out={
                        "poseA_hat": poseA_batch.cpu(),
                        "poseB_hat": poseB_gt.cpu()
                    },
                    out_dir=out_vis_dir,
                    tag=f"frame{frame_id}_ep{ep:04d}_GT",
                )

                # Export each diverse reaction sample
                for s in range(n_reaction_samples):
                    poseB_react = poseB_samples[0, s, :, :].unsqueeze(0)  # [1, 21, 3]

                    export_pair_obj(
                        bm=bm,
                        poseA=poseA_batch.cpu(),
                        poseB=poseB_react.cpu(),
                        goA=goA, goB=goB,
                        trA=trA, trB=trB,
                        betasA=betasA, betasB=betasB,
                        out={
                            "poseA_hat": poseA_batch.cpu(),
                            "poseB_hat": poseB_react.cpu()
                        },
                        out_dir=out_vis_dir,
                        tag=f"frame{frame_id}_ep{ep:04d}_sample{s}",
                    )

                print(f"  → Generated {n_reaction_samples} diverse reactions for frame {frame_id}")

            print(f"  Wrote OBJs to {out_vis_dir}.")

    # ----- FINAL TEST EVAL (using best model) -----
    print("\n" + "=" * 60)
    print("Final evaluation on test set")
    print("=" * 60)

    # Load best weights before testing
    reaction_model.load_state_dict(torch.load(best_model_path, map_location=device))
    reaction_model.to(device)
    reaction_model.eval()

    test_loss_acc, n_test = 0.0, 0
    with torch.no_grad():
        for poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_ids in test_dl:
            poseA = poseA.to(device)
            poseB = poseB.to(device)

            out = reaction_model(poseA, poseB, betasA.to(device), betasB.to(device))
            loss, logs = reaction_prior_loss(
                out,
                lambda_sym=lambda_sym
            )

            test_loss_acc += logs["loss_total"]
            n_test += 1

    avg_test_loss = test_loss_acc / n_test
    print(
        f"Test loss={avg_test_loss:.4f} "
        f"(nll_B={logs['loss_AB']:.4f}, nll_A={logs['loss_BA']:.4f})"
    )


    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print("\nKey differences from original implementation:")
    print("  ✓ Now uses conditional flow p(z_B | z_A)")
    print("  ✓ Training with NLL (not KL)")
    print("  ✓ Can sample DIVERSE reactions from same action")
    print("  ✓ Full generative model for multimodal interactions")
    print("=" * 60)


if __name__ == "__main__":
    main()
