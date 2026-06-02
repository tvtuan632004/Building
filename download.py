import kagglehub
import shutil
import os

print("Downloading dataset...")
path = kagglehub.dataset_download("ravirajsinh45/real-life-industrial-dataset-of-casting-product")
print("Path to dataset files:", path)

target_dir = r"d:\TVT\build\data\casting_data\casting_data"

print(f"Copying files from {path} to {target_dir}...")
# kaggle dataset path might contain the 'casting_data/casting_data' structure already, or it might just contain train/ test/
# let's just print the contents of the downloaded path first
for root, dirs, files in os.walk(path):
    for name in dirs:
        print(os.path.join(root, name))
    break
