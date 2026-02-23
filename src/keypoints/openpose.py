import json
import numpy as np
import os


def convert_openpose_json_to_keypoints(json_path, output_path):
    """
    Convert OpenPose JSON output to numpy keypoints array.

    Args:
        json_path: Path to OpenPose JSON file
        output_path: Path to save .npz file
    """
    # Read JSON file
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Check if any people detected
    if not data['people'] or len(data['people']) == 0:
        print("No people detected in JSON!")
        return None

    # Get first person (or you can select by highest confidence)
    person = data['people'][0]

    # Extract pose keypoints (flat array: x, y, confidence, x, y, confidence, ...)
    pose_keypoints = person['pose_keypoints_2d']

    # Reshape to (num_keypoints, 3) where 3 = (x, y, confidence)
    num_keypoints = len(pose_keypoints) // 3
    kpts = np.array(pose_keypoints).reshape(num_keypoints, 3)

    # Save to .npz format (same format as MediaPipe code)
    np.savez(output_path, **{'0': kpts})

    print(f"Saved {num_keypoints} keypoints to {output_path}")
    print(f"Keypoints shape: {kpts.shape}")

    return kpts


def batch_convert_openpose_json(input_dir, output_dir):
    """
    Convert all OpenPose JSON files in a directory to keypoints.

    Args:
        input_dir: Directory containing OpenPose JSON files
        output_dir: Directory to save .npz files
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Process all JSON files
    json_files = [f for f in os.listdir(input_dir) if f.endswith('.json')]

    for json_file in json_files:
        json_path = os.path.join(input_dir, json_file)

        # Create output filename (replace .json with .npz)
        output_filename = json_file.replace('_keypoints.json', '.npz').replace('.json', '.npz')
        output_path = os.path.join(output_dir, output_filename)

        print(f"\nProcessing {json_file}...")
        convert_openpose_json_to_keypoints(json_path, output_path)


if __name__ == '__main__':
    # Example 1: Convert single JSON file
    json_path = "../images/json/two_people_dance_keypoints.json"
    output_path = "../images/keypoints/two_people_dance_keypoints.npz"

    if os.path.exists(json_path):
        kpts = convert_openpose_json_to_keypoints(json_path, output_path)

        # Optional: Print keypoint statistics
        if kpts is not None:
            valid_keypoints = kpts[kpts[:, 2] > 0]  # Filter by confidence > 0
            print(f"\nValid keypoints: {len(valid_keypoints)}/{len(kpts)}")
            print(f"Average confidence: {valid_keypoints[:, 2].mean():.3f}")

    # Example 2: Batch convert directory
    # batch_convert_openpose_json("../image_data/dima/json_output/", "../image_data/dima/keypoints/")
