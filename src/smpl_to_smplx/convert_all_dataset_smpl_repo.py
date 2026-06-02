import os
import glob
import sys
import subprocess
import time
from tqdm import tqdm  # pip install tqdm

HI4D_ROOT = r"E:\TUDelft\Thesis\Hi4D"
REPO_ROOT = r"C:\TU_Delft\Thesis\dmytro-2025\external\smplx_repo"
PYTHON_EXE = r"C:\TU_Delft\Thesis\dmytro-2025\.venv_py10\Scripts\python.exe"
TEMPLATE_CFG = os.path.join(REPO_ROOT, "config_files", "smpl2smplx_template.yaml")
TMP_CFG_DIR = os.path.join(REPO_ROOT, "config_files", "tmp_hi4d")

MAX_PROCESSES = 10

SKIP_CONVERTED = False


def find_action_folders(root):
    all_paths = []

    for i in range(0, 1):   # 01 to 19
        pair_name = f"pair{i:02d}"   # zero-padded (01, 02, ..., 19)
        pattern = os.path.join(root, pair_name, "*", "smpl_obj")
        all_paths.extend(glob.glob(pattern))

    print(all_paths)
    return sorted(all_paths)


def write_tmp_cfg(action_smpl_obj, out_folder, idx):
    os.makedirs(TMP_CFG_DIR, exist_ok=True)
    with open(TEMPLATE_CFG, "r") as f:
        txt = f.read()
    txt = txt.replace("__DATA_FOLDER__", action_smpl_obj.replace("\\", "/"))
    txt = txt.replace("__OUTPUT_FOLDER__", out_folder.replace("\\", "/"))
    cfg_path = os.path.join(TMP_CFG_DIR, f"smpl2smplx_{idx:03d}.yaml")
    with open(cfg_path, "w") as f:
        f.write(txt)
    return cfg_path


def main():
    os.chdir(REPO_ROOT)

    action_folders = find_action_folders(HI4D_ROOT)
    print(f"Found {len(action_folders)} action folders")

    # Filter out ones that already have output
    jobs = []
    for idx, smpl_obj in enumerate(action_folders):
        action_root = os.path.dirname(smpl_obj)
        out_folder = os.path.join(action_root, "smplx_new")
        os.makedirs(out_folder, exist_ok=True)

        in_files = [f for f in os.listdir(smpl_obj) if f.endswith(".obj")]
        out_files = [f for f in os.listdir(out_folder) if f.endswith(".pkl")]

        # treat folder as done only if all frames converted
        if SKIP_CONVERTED and len(out_files) >= len(in_files) and len(in_files) > 0:
            continue

        cfg_path = write_tmp_cfg(smpl_obj, out_folder, idx)
        jobs.append((smpl_obj, cfg_path))

    print(f"{len(jobs)} folders to process")

    running = []  # list of (Popen, folder)
    pbar = tqdm(total=len(jobs), desc="Folders completed")

    job_iter = iter(jobs)

    # helper to start a new job if any left
    def start_next():
        try:
            smpl_obj, cfg_path = next(job_iter)
        except StopIteration:
            return
        cmd = [
            PYTHON_EXE,
            "-m",
            "transfer_model",
            "--exp-cfg",
            cfg_path,
        ]
        print("\nStarting:", smpl_obj)
        print("  cfg:", cfg_path)
        proc = subprocess.Popen(
            cmd,
            # show logs so you see why it exits with code 1
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        running.append((proc, smpl_obj))

    # fill up initial slots
    for _ in range(min(MAX_PROCESSES, len(jobs))):
        start_next()

    # main loop
    while running:
        time.sleep(5)
        still_running = []
        for proc, folder in running:
            ret = proc.poll()
            if ret is None:
                still_running.append((proc, folder))
            else:
                # one folder is done
                pbar.update(1)
                pbar.write(f"Finished: {folder} (code {ret})")
                # start another job if available
                start_next()
        running = still_running

    pbar.close()
    print("All jobs done.")


if __name__ == "__main__":
    main()
