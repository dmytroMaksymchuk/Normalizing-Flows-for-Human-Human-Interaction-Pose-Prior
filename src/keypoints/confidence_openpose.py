import json

path = "../images/json/two_people_dance_keypoints.json"
# Load the JSON
with open(path, 'r') as f:
    data = json.load(f)

# Check keypoints for first person
keypoints = data['people'][1]['pose_keypoints_2d']
kpts = [(keypoints[i], keypoints[i+1], keypoints[i+2])
        for i in range(0, len(keypoints), 3)]

# Print keypoints with their confidence scores
body_parts = ['Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder',
              'LElbow', 'LWrist', 'MidHip', 'RHip', 'RKnee', 'RAnkle',
              'LHip', 'LKnee', 'LAnkle', 'REye', 'LEye', 'REar', 'LEar',
              'LBigToe', 'LSmallToe', 'LHeel', 'RBigToe', 'RSmallToe', 'RHeel']

for i, (x, y, conf) in enumerate(kpts):
    if conf == 0:
        print(f"{body_parts[i]}: NOT DETECTED")
    elif conf < 0.5:
        print(f"{body_parts[i]}: Low confidence ({conf:.2f}) at ({x:.1f}, {y:.1f})")
