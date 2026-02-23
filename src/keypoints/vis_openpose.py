import json
import numpy as np
import os
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# COCO/Body_25-style pairs for original OpenPose BODY_25 model
# If you used COCO model, adjust indices accordingly. [web:232][web:235]
BODY25_PAIRS = [
    (1, 8),  # neck to mid-hip
    (1, 2), (2, 3), (3, 4),        # right arm
    (1, 5), (5, 6), (6, 7),        # left arm
    (8, 9), (9, 10), (10, 11),     # right leg
    (8, 12), (12, 13), (13, 14),   # left leg
    (1, 0), (0, 15), (15, 17),     # head right
    (0, 16), (16, 18),             # head left
]


def convert_openpose_json_to_keypoints(json_path, output_path=None):
    with open(json_path, 'r') as f:
        data = json.load(f)

    if not data['people']:
        print("No people detected in JSON!")
        return None

    person = data['people'][0]
    pose_keypoints = person['pose_keypoints_2d']
    num_keypoints = len(pose_keypoints) // 3
    kpts = np.array(pose_keypoints).reshape(num_keypoints, 3)

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.savez(output_path, **{'0': kpts})
        print(f"Saved {num_keypoints} keypoints to {output_path}")
        print(f"Keypoints shape: {kpts.shape}")

    return kpts


def visualize_keypoints_on_blank(kpts, title="OpenPose keypoints"):
    """
    kpts: (N, 3) array (x, y, confidence)
    """
    if kpts is None:
        print("No keypoints to visualize.")
        return

    xs = kpts[:, 0]
    ys = kpts[:, 1]
    conf = kpts[:, 2]

    # Only draw limbs where both endpoints have conf > 0
    lines = []
    colors = []
    for i, j in BODY25_PAIRS:
        if i < len(kpts) and j < len(kpts):
            if conf[i] > 0 and conf[j] > 0:
                lines.append([(xs[i], ys[i]), (xs[j], ys[j])])
                colors.append('lime')

    plt.figure(figsize=(6, 8))
    # draw keypoints
    valid = conf > 0
    plt.scatter(xs[valid], ys[valid], c='red', s=10)

    # draw skeleton
    if lines:
        lc = LineCollection(lines, colors=colors, linewidths=2)
        plt.gca().add_collection(lc)

    plt.gca().invert_yaxis()  # image coordinates: y down
    plt.axis('equal')
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def visualize_keypoints_on_image(img_path, kpts, title="OpenPose keypoints"):
    import matplotlib.image as mpimg

    img = mpimg.imread(img_path)
    xs = kpts[:, 0]
    ys = kpts[:, 1]
    conf = kpts[:, 2]

    lines = []
    colors = []
    for i, j in BODY25_PAIRS:
        if i < len(kpts) and j < len(kpts):
            if conf[i] > 0 and conf[j] > 0:
                lines.append([(xs[i], ys[i]), (xs[j], ys[j])])
                colors.append('lime')

    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    valid = conf > 0
    plt.scatter(xs[valid], ys[valid], c='red', s=10)

    if lines:
        lc = LineCollection(lines, colors=colors, linewidths=2)
        plt.gca().add_collection(lc)

    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    json_path = "../images/json/two_people_dance_keypoints.json"
    output_path = "../images/keypoints/two_people_dance_keypoints.npz"
    img_path = "../images/two_people_dance.png"  # adjust to your image filename

    if os.path.exists(json_path):
        kpts = convert_openpose_json_to_keypoints(json_path, output_path)

        if kpts is not None:
            valid_keypoints = kpts[kpts[:, 2] > 0]
            print(f"\nValid keypoints: {len(valid_keypoints)}/{len(kpts)}")
            print(f"Average confidence: {valid_keypoints[:, 2].mean():.3f}")

            # visualize on blank canvas
            visualize_keypoints_on_blank(kpts, title="OpenPose BODY_25 keypoints")

            # visualize over the original image (if available)
            if os.path.exists(img_path):
                visualize_keypoints_on_image(img_path, kpts, title="OpenPose BODY_25 on image")
