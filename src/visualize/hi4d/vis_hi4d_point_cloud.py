import numpy as np
import trimesh

data_path = r"D:/Hi4D/pair00/dance00/smpl/000120.npz"
data = np.load(data_path, allow_pickle=True)
verts = data["verts"]  # expected: (2, N, 3) or (N, 3)

def as_people(verts):
    if verts.ndim == 3 and verts.shape[0] == 2:
        return verts[0], verts[1]
    if verts.ndim == 2:
        return verts, None
    raise ValueError(f"Unexpected verts shape: {verts.shape}")

va, vb = as_people(verts)

def show_pointcloud(va, vb=None, stride=10):
    # optional subsampling for speed
    va = va[::stride]
    colors_a = np.tile(np.array([[80, 140, 255, 255]], dtype=np.uint8), (len(va), 1))
    pc_a = trimesh.points.PointCloud(vertices=va, colors=colors_a)  # PointCloud supports (n,3) vertices [web:37]

    geoms = [pc_a]

    if vb is not None:
        vb = vb[::stride]
        colors_b = np.tile(np.array([[255, 120, 120, 255]], dtype=np.uint8), (len(vb), 1))
        pc_b = trimesh.points.PointCloud(vertices=vb, colors=colors_b)
        geoms.append(pc_b)

    scene = trimesh.Scene(geoms)
    scene.show()

show_pointcloud(va, vb, stride=2)
