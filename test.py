import pickle
import os

# FULL path to your dataset (change username if needed)
base_path = r"C:\Users\aksha\Downloads\archive\WESAD"

# choose any subject (you showed S11)
subject = "S11"

file_path = os.path.join(base_path, subject, f"{subject}.pkl")

# load file
with open(file_path, "rb") as f:
    data = pickle.load(f, encoding='latin1')  # important for WESAD

# check structure
print("Top-level keys:", data.keys())

# deeper inspection
print("\nSignal keys:", data['signal'].keys())

# check chest signals
print("\nChest signals:", data['signal']['chest'].keys())

# check wrist signals
print("\nWrist signals:", data['signal']['wrist'].keys())

# check labels
print("\nLabels shape:", data['label'].shape)