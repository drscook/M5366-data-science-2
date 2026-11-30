"""Download the used-car listings zip to data/ (used by the scripts in experiments/; the notebook loads from the URL itself)."""
import pathlib, urllib.request

URL = ("https://raw.githubusercontent.com/albahnsen/PracticalMachineLearningClass/"
       "master/datasets/dataTrain_carListings.zip")
dest = pathlib.Path("data/dataTrain_carListings.zip")
dest.parent.mkdir(exist_ok=True)
if not dest.exists():
    urllib.request.urlretrieve(URL, dest)
print(dest, f"{dest.stat().st_size / 1e6:.1f} MB")
