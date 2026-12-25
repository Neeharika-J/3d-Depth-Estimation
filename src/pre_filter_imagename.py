'''
Convert IMG_20261216_212231.jpg.jpeg to IMG_20261216_212231.jpeg

While transferring the images from the phone to the computer,
 some images were saved with an extra .jpg extension.
 This script will rename those files to have only a single .jpeg extension.
'''

from pathlib import Path
import os
from os import path

folder = Path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'object_images'))  # Replace with your actual folder path
print(folder)

count = 0

for file in folder.iterdir():
    # Check if it's a file and ends with .jpg.jpeg (case-insensitive)
    if file.is_file() and file.name.lower().endswith(".jpg.jpeg"):
        new_path = file.with_suffix("").with_suffix(".jpeg")
        
        # Avoid overwriting if the target filename already exists
        if not new_path.exists():
            file.rename(new_path)
            print(f"Renamed: {file.name} -> {new_path.name}")
            count += 1
        else:
            print(f"Skipped (target exists): {file.name}")

print(f"\nDone! Renamed {count} file(s).")

