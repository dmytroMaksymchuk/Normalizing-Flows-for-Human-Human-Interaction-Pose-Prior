import os

import cv2


def draw_joints(img, pts2d, color, radius=4, draw_idx=True):
    out = img.copy()
    for j, (x, y) in enumerate(pts2d):
        x_i, y_i = int(round(x)), int(round(y))
        if 0 <= x_i < out.shape[1] and 0 <= y_i < out.shape[0]:
            cv2.circle(out, (x_i, y_i), radius, color, -1)
            if draw_idx:
                cv2.putText(
                    out, str(j), (x_i + 4, y_i - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
                )
    return out


def visualize_points_on_image(
        image_path,
        pts2d_list,
        labels_list=None,
        colors_list=None,
        output_path=None,
        radius=3,
        draw_idx=False,
):
    """
    API: Draw multiple point sets on image.

    image_path: "path/to/image.jpg"
    pts2d_list: list of (N, 2) arrays
    labels_list: list of ["BEV", "SMPLX", "Hi4D"] or None
    colors_list: list of [(0,0,255), (255,0,0), (0,255,0)] or None
    """
    import cv2
    import numpy as np
    from evaluation.image_to_mesh.visualize_utils import draw_joints

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    if output_path is None:
        base = os.path.splitext(image_path)[0]
        output_path = f"{base}_points_overlay.jpg"

    overlay = img.copy()

    default_colors = [(0, 0, 255), (255, 0, 0), (0, 255, 0), (255, 255, 0)]
    colors = colors_list or default_colors[:len(pts2d_list)]

    for i, pts2d in enumerate(pts2d_list):
        color = colors[i % len(colors)]
        label = labels_list[i] if labels_list and i < len(labels_list) else f"set_{i}"

        overlay = draw_joints(overlay, pts2d, color, radius=radius, draw_idx=draw_idx)

        # add legend
        legend_x = 10
        legend_y = 30 + i * 30
        cv2.putText(overlay, f"{label}", (legend_x, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(output_path, overlay)
    print(f"Saved: {output_path}")
    return overlay