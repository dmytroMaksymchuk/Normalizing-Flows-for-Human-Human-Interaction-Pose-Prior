import pickle as pkl
import torch
from smplx import SMPLX

pkl_path = r"C:\TuDelft\Thesis\dmytro-2025\smplx_repo\output\frame000010_person1.pkl"
with open(pkl_path, "rb") as f:
    res = pkl.load(f)

print(res.keys())
print("betas:", res["betas"].shape)
print("body_pose:", res["body_pose"].shape)
print("global_orient:", res["global_orient"].shape)
print("vertices:", res["vertices"].shape)
print("faces:", res["faces"].shape)

device = torch.device('cpu')

model_path = r"C:\TuDelft\Thesis\dmytro-2025\smplx_models\smplx\SMPLX_NEUTRAL.npz"
smplx = SMPLX(model_path=model_path, gender='neutral', batch_size=res["betas"].shape[0]).to(device)

# res[...] are already tensors (from transfer_model), just move them
betas = res["betas"].to(device)
body_pose = res["body_pose"].to(device)
global_orient = res["global_orient"].to(device)
transl = res["transl"].to(device)

out = smplx(
    betas=betas,
    body_pose=body_pose,
    global_orient=global_orient,
    transl=transl,
    pose2rot=True,      # axis-angle → rotations
    get_skin=True,
)
print("recomputed verts:", out.vertices.shape)
