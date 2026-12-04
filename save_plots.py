# test.py'yi çalıştırır ve grafikleri ekranda göstermek yerine images/ klasörüne kaydeder.
# Kullanım: python save_plots.py

import os
import runpy
import sys

import matplotlib
matplotlib.use("Agg")   # pencere açmadan çiz
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(REPO, "images")
os.makedirs(IMAGES, exist_ok=True)
sys.path.insert(0, REPO)

# test.py'deki plt.show() çağrılarının sırasıyla
names = iter([
    "gradient_descent_raw.png",
    "normalized_alpha.png",
    "regularization_overfitting.png",
])


def save_instead_of_show(*args, **kwargs):
    path = os.path.join(IMAGES, next(names))
    plt.gcf().savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")
    print("kaydedildi:", path)


plt.show = save_instead_of_show
runpy.run_path(os.path.join(REPO, "test.py"), run_name="__main__")
