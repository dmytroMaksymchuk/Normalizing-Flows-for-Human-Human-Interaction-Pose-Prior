import os
import subprocess

REPO_ROOT    = r"C:\TuDelft\Thesis\dmytro-2025\smplx_repo"
PYTHON_EXE   = r"C:\TuDelft\Thesis\dmytro-2025\.venv_py10\Scripts\python.exe"
TEMPLATE_CFG = os.path.join(REPO_ROOT, "config_files", "smpl2smplx_template.yaml")

INPUT_OBJ_FOLDER = r"D:\ImageMesh\BEV\results_0.08"   # folder with your BEV .obj files
OUTPUT_FOLDER    = r"D:\ImageMesh\BEV\results_0.08\smplx"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Write a one-off config
cfg_path = os.path.join(REPO_ROOT, "config_files", "smpl2smplx_bev.yaml")
with open(TEMPLATE_CFG, "r") as f:
    txt = f.read()
txt = txt.replace("__DATA_FOLDER__", INPUT_OBJ_FOLDER.replace("\\", "/"))
txt = txt.replace("__OUTPUT_FOLDER__", OUTPUT_FOLDER.replace("\\", "/"))
with open(cfg_path, "w") as f:
    f.write(txt)

# Run transfer_model
os.chdir(REPO_ROOT)
subprocess.run(
    [PYTHON_EXE, "-m", "transfer_model", "--exp-cfg", cfg_path],
    check=True
)
