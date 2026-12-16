#!/usr/bin/env python3
"""Download animal photos for the Free Training screen.

Fetches the Oxford-IIIT Pet Dataset (cats and dogs, 37 breeds) and writes
one folder per class into traindata_free/, the folder the app reads:

    traindata_free/cat/*.jpg
    traindata_free/dog/*.jpg            (or one folder per breed, --breeds)

The 792 MB image archive is streamed, not stored. Photos larger than 720p
are shrunk to fit 1280x720; the app shrinks them further for the network.

Usage (from python_db/):
    python3 animals.py                    # 300 cats + 300 dogs
    python3 animals.py --per-class 1000   # more photos, slower epochs
    python3 animals.py --breeds           # 37 classes, one per breed

Dataset: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar,
"Cats and Dogs", CVPR 2012. https://www.robots.ox.ac.uk/~vgg/data/pets/
License: Creative Commons Attribution-ShareAlike 4.0 International.
The copyright of the images remains with their original owners.
"""

import argparse
import io
import os
import random
import sys
import tarfile
import urllib.request

from PIL import Image

BASE_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/"
IMAGES_URL = BASE_URL + "images.tar.gz"
ANNOTATIONS_URL = BASE_URL + "annotations.tar.gz"
MAX_SIZE = (1280, 720)  # 720p
ATTRIBUTION = """Oxford-IIIT Pet Dataset
O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "Cats and Dogs",
IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2012.
https://www.robots.ox.ac.uk/~vgg/data/pets/

License: Creative Commons Attribution-ShareAlike 4.0 International
https://creativecommons.org/licenses/by-sa/4.0/
The copyright of the images remains with their original owners.
Images larger than 1280x720 were shrunk to fit; nothing else was changed.
"""


def open_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "MachineLearning-dataset"})
    return urllib.request.urlopen(request, timeout=60)


class Progress(io.RawIOBase):
    def __init__(self, stream, total, label):
        self.stream, self.total, self.label, self.done = stream, total, label, 0

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.stream.read(len(buffer))
        buffer[: len(data)] = data
        self.done += len(data)
        if self.total:
            print(f"\r{self.label}: {self.done / 1e6:6.0f} / {self.total / 1e6:.0f} MB",
                  end="", flush=True)
        return len(data)


def species_and_breeds():
    with open_url(ANNOTATIONS_URL) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    list_file = archive.extractfile("annotations/list.txt")
    if list_file is None:
        raise RuntimeError("annotations/list.txt missing from the archive")
    names = {}
    for line in list_file.read().decode().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _class_id, species, _breed_id = line.split()
        breed = name.rsplit("_", 1)[0].lower()
        names[name] = ("cat" if species == "1" else "dog", breed)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=300,
                        help="photos kept per class (default 300)")
    parser.add_argument("--breeds", action="store_true",
                        help="one class per breed (37) instead of cat / dog")
    parser.add_argument("--out", default=os.path.join("..", "traindata_free"),
                        help="output folder (default ../traindata_free)")
    parser.add_argument("--seed", type=int, default=42, help="which photos are picked")
    args = parser.parse_args()

    print("Reading the annotations...")
    labels = species_and_breeds()
    # Chosen up front so the streamed archive can skip everything else.
    by_class = {}
    for name, (species, breed) in labels.items():
        by_class.setdefault(breed if args.breeds else species, []).append(name)
    rng = random.Random(args.seed)
    wanted = {}
    for label, names in sorted(by_class.items()):
        for name in rng.sample(sorted(names), min(args.per_class, len(names))):
            wanted[name + ".jpg"] = label
    print(f"Keeping {len(wanted)} photos in {len(by_class)} classes "
          f"(up to {args.per_class} each).")

    written = {label: 0 for label in by_class}
    with open_url(IMAGES_URL) as response:
        total = int(response.headers.get("Content-Length", 0))
        stream = io.BufferedReader(Progress(response, total, "Downloading"), 1 << 20)
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                file_name = os.path.basename(member.name)
                label = wanted.get(file_name)
                if label is None or not member.isfile():
                    continue
                data = archive.extractfile(member)
                if data is None:
                    continue
                try:
                    image = Image.open(data)
                    image = image.convert("RGB")  # some are CMYK, RGBA or grey
                    image.thumbnail(MAX_SIZE)
                except OSError as error:
                    print(f"\nSkipping unreadable {file_name}: {error}")
                    continue
                folder = os.path.join(args.out, label)
                os.makedirs(folder, exist_ok=True)
                image.save(os.path.join(folder, file_name), quality=92)
                written[label] += 1
    print()

    with open(os.path.join(args.out, "ATTRIBUTION.txt"), "w") as attribution:
        attribution.write(ATTRIBUTION)
    for label, count in sorted(written.items()):
        print(f"  {label:28s} {count} photos")
    print(f"Done: {sum(written.values())} photos in {args.out}/")
    print("Open 'Free Training' in the app and press 'Load dataset'.")
    return 0 if sum(written.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
