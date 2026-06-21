# =========================================
# IMPORT LIBRARY
# =========================================
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =========================================
# AUGMENTASI DATASET
# =========================================
def augment_image(img):

    augmented = []

    rows, cols = img.shape[:2]

    # ROTASI
    for angle in [-30, -15, 15, 30]:

        M = cv2.getRotationMatrix2D(
            (cols / 2, rows / 2),
            angle,
            1
        )

        rotated = cv2.warpAffine(
            img,
            M,
            (cols, rows),
            borderValue=(255, 255, 255)
        )

        augmented.append(rotated)

    # SCALING
    for scale in [0.8, 1.2]:

        resized = cv2.resize(
            img,
            None,
            fx=scale,
            fy=scale
        )

        resized = cv2.resize(
            resized,
            (cols, rows)
        )

        augmented.append(resized)

    # TRANSLASI
    translations = [
        (20, 0),
        (-20, 0)
    ]

    for tx, ty in translations:

        M = np.float32([
            [1, 0, tx],
            [0, 1, ty]
        ])

        shifted = cv2.warpAffine(
            img,
            M,
            (cols, rows),
            borderValue=(255, 255, 255)
        )

        augmented.append(shifted)

    return augmented

# =========================================
# CHAIN CODE
# =========================================
directions_8 = [
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1)
]

directions_4 = [
    (1, 0),
    (0, -1),
    (-1, 0),
    (0, 1)
]

# =========================================
# CHAIN CODE 4
# =========================================
def get_chain_code_4(contour):

    chain_code = []

    points = contour.squeeze()

    if len(points.shape) < 2:
        return chain_code

    for i in range(len(points) - 1):

        dx = points[i + 1][0] - points[i][0]
        dy = points[i + 1][1] - points[i][1]

        dx = np.sign(dx)
        dy = np.sign(dy)

        if abs(dx) > abs(dy):
            dy = 0
        else:
            dx = 0

        for direction, (x, y) in enumerate(directions_4):

            if (dx, dy) == (x, y):

                chain_code.append(direction)
                break

    return chain_code

# =========================================
# CHAIN CODE 8
# =========================================
def get_chain_code_8(contour):

    chain_code = []

    points = contour.squeeze()

    if len(points.shape) < 2:
        return chain_code

    for i in range(len(points) - 1):

        dx = points[i + 1][0] - points[i][0]
        dy = points[i + 1][1] - points[i][1]

        dx = np.sign(dx)
        dy = np.sign(dy)

        for direction, (x, y) in enumerate(directions_8):

            if (dx, dy) == (x, y):

                chain_code.append(direction)
                break

    return chain_code

# =========================================
# NORMALISASI CHAIN CODE
# =========================================
def normalize_chain_code(chain_code, modulo):

    normalized = []

    if len(chain_code) < 2:
        return normalized

    for i in range(len(chain_code) - 1):

        diff = (
            chain_code[i + 1] - chain_code[i]
        ) % modulo

        normalized.append(diff)

    return normalized

# =========================================
# FOURIER DESCRIPTOR
# =========================================
def fourier_descriptor(contour):

    contour_array = contour.squeeze()

    contour_complex = np.array([
        complex(point[0], point[1])
        for point in contour_array
    ])

    fourier_result = np.fft.fft(
        contour_complex
    )

    return fourier_result

# =========================================
# NORMALISASI FOURIER
# =========================================
def normalize_fourier(fd):

    fd = np.abs(fd)

    fd[0] = 0

    if len(fd) > 1 and fd[1] != 0:
        fd = fd / fd[1]

    return fd

# =========================================
# REKONSTRUKSI FOURIER
# =========================================
def reconstruct_contour(
    fourier_result,
    descriptors
):

    reconstructed = np.zeros(
        fourier_result.shape,
        dtype=complex
    )

    reconstructed[:descriptors] = \
        fourier_result[:descriptors]

    reconstructed[-descriptors:] = \
        fourier_result[-descriptors:]

    contour_reconstructed = np.fft.ifft(
        reconstructed
    )

    contour_reconstructed = np.array([
        [
            [
                int(pt.real),
                int(pt.imag)
            ]
        ]
        for pt in contour_reconstructed
    ], dtype=np.int32)

    return contour_reconstructed

# =========================================
# DATASET
# =========================================
source_images = {
    "apel": "apel.png",
    "pisang": "pisang.png",
    "jeruk": "jeruk.png"
}

base_dir = "dataset"

os.makedirs(base_dir, exist_ok=True)

# =========================================
# MEMBUAT DATASET
# =========================================
for label, path in source_images.items():

    class_dir = os.path.join(base_dir, label)

    os.makedirs(class_dir, exist_ok=True)

    img = cv2.imread(path)

    if img is None:
        continue

    cv2.imwrite(
        os.path.join(
            class_dir,
            f"{label}_asli.jpg"
        ),
        img
    )

    augmented = augment_image(img)

    for i, aug in enumerate(augmented):

        cv2.imwrite(
            os.path.join(
                class_dir,
                f"{label}_{i}.jpg"
            ),
            aug
        )

print("\nDATASET BERHASIL DIBUAT")

# =========================================
# LOAD DATASET
# =========================================
dataset_path = "dataset"

classes = os.listdir(dataset_path)

data_fitur = []
data_label = []

# =========================================
# VISUALISASI DATASET DAN CONTOUR
# =========================================
all_images = []

for label in classes:

    folder = os.path.join(
        dataset_path,
        label
    )

    for file in os.listdir(folder):

        path = os.path.join(
            folder,
            file
        )

        img = cv2.imread(path)

        if img is None:
            continue

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        _, thresh = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY_INV +
            cv2.THRESH_OTSU
        )

        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE
        )

        if len(contours) == 0:
            continue

        cnt = max(
            contours,
            key=cv2.contourArea
        )

        contour_img = img.copy()

        cv2.drawContours(
            contour_img,
            [cnt],
            -1,
            (0, 255, 0),
            3
        )

        all_images.append(
            (file, img, contour_img)
        )

# =========================================
# PLOT DATASET
# =========================================
jumlah = len(all_images)

cols = 3
rows = int(np.ceil(jumlah / cols))

fig, axes = plt.subplots(
    rows,
    cols,
    figsize=(15, rows * 5),
    constrained_layout=True
)

fig.suptitle(
    "VISUALISASI DATASET",
    fontsize=20,
    fontweight="bold"
)

axes = axes.flatten()

for i, (file, img, contour_img) in enumerate(all_images):

    axes[i].imshow(
        cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )
    )

    axes[i].set_title(
        file,
        fontsize=10
    )

    axes[i].axis("off")

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.show()

# =========================================
# PLOT CONTOUR
# =========================================
fig, axes = plt.subplots(
    rows,
    cols,
    figsize=(18, rows * 7),
    constrained_layout=True
)

fig.suptitle(
    "VISUALISASI CONTOUR",
    fontsize=20,
    fontweight="bold"
)

axes = axes.flatten()

for i, (file, img, contour_img) in enumerate(all_images):

    axes[i].imshow(
        cv2.cvtColor(
            contour_img,
            cv2.COLOR_BGR2RGB
        )
    )

    axes[i].set_title(
        file,
        fontsize=10
    )

    axes[i].axis("off")

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.show()

# =========================================
# EKSTRAKSI FITUR
# =========================================
for label in classes:

    folder = os.path.join(
        dataset_path,
        label
    )

    for file in os.listdir(folder):

        path = os.path.join(
            folder,
            file
        )

        img = cv2.imread(path)

        if img is None:
            continue

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        _, thresh = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY_INV +
            cv2.THRESH_OTSU
        )

        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE
        )

        if len(contours) == 0:
            continue

        cnt = max(
            contours,
            key=cv2.contourArea
        )

        # REGION PROPERTY
        area = cv2.contourArea(cnt)

        perimeter = cv2.arcLength(
            cnt,
            True
        )

        M = cv2.moments(cnt)

        if M["m00"] != 0:

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

        else:

            cx, cy = 0, 0

        x, y, w, h = cv2.boundingRect(cnt)

        aspect_ratio = w / h

        hull = cv2.convexHull(cnt)

        hull_area = cv2.contourArea(hull)

        solidity = area / hull_area

        rect_area = w * h

        extent = area / rect_area

        # SPATIAL MOMENTS
        m00 = M["m00"]
        m10 = M["m10"]
        m01 = M["m01"]

        # CENTRAL MOMENTS
        mu20 = M["mu20"]
        mu02 = M["mu02"]
        mu11 = M["mu11"]

        # HU MOMENTS
        hu = cv2.HuMoments(M)

        # POLYGON APPROXIMATION
        epsilon = 0.01 * perimeter

        approx = cv2.approxPolyDP(
            cnt,
            epsilon,
            True
        )

        polygon_points = len(approx)

        # FOURIER
        fd = fourier_descriptor(cnt)

        fd_norm = normalize_fourier(fd)

        fd5 = np.mean(fd_norm[:5])
        fd10 = np.mean(fd_norm[:10])
        fd20 = np.mean(fd_norm[:20])

        fitur = [

            area,
            perimeter,

            cx,
            cy,

            aspect_ratio,
            extent,
            solidity,

            m00,
            m10,
            m01,

            mu20,
            mu02,
            mu11,

            hu[0][0],
            hu[1][0],
            hu[2][0],
            hu[3][0],
            hu[4][0],
            hu[5][0],
            hu[6][0],

            polygon_points,

            fd5,
            fd10,
            fd20
        ]

        data_fitur.append(fitur)

        data_label.append(label)

# =========================================
# DATAFRAME
# =========================================
nama_fitur = [

    "Area",
    "Perimeter",

    "Centroid_X",
    "Centroid_Y",

    "Aspect_Ratio",
    "Extent",
    "Solidity",

    "m00",
    "m10",
    "m01",

    "mu20",
    "mu02",
    "mu11",

    "Hu1",
    "Hu2",
    "Hu3",
    "Hu4",
    "Hu5",
    "Hu6",
    "Hu7",

    "Polygon",

    "FD5",
    "FD10",
    "FD20"
]

df = pd.DataFrame(
    data_fitur,
    columns=nama_fitur
)

df["Label"] = data_label

# =========================================
# TABEL REGION DAN MOMENT
# =========================================
print("\n===================================")
print("TABEL REGION DAN MOMENT")
print("===================================")

print(df.to_string(index=False))

# =========================================
# CHAIN CODE DAN FOURIER
# =========================================
sample_files = [
    ("apel", "apel_asli.jpg"),
    ("pisang", "pisang_asli.jpg"),
    ("jeruk", "jeruk_asli.jpg")
]

for label, filename in sample_files:

    path = os.path.join(
        dataset_path,
        label,
        filename
    )

    img = cv2.imread(path)

    if img is None:
        continue

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV +
        cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    cnt = max(
        contours,
        key=cv2.contourArea
    )

    # CHAIN CODE
    chain4 = get_chain_code_4(cnt)
    chain8 = get_chain_code_8(cnt)

    chain4_norm = normalize_chain_code(
        chain4,
        4
    )

    chain8_norm = normalize_chain_code(
        chain8,
        8
    )

    # FOURIER
    fd = fourier_descriptor(cnt)

    recon5 = reconstruct_contour(fd, 5)
    recon10 = reconstruct_contour(fd, 10)
    recon20 = reconstruct_contour(fd, 20)

    # POLYGON
    epsilon = 0.01 * cv2.arcLength(
        cnt,
        True
    )

    approx = cv2.approxPolyDP(
        cnt,
        epsilon,
        True
    )

    polygon_img = img.copy()

    cv2.drawContours(
        polygon_img,
        [approx],
        -1,
        (255, 0, 0),
        6
    )

    # RECON IMAGE
    def create_recon_image(contour):

        canvas = np.ones_like(img) * 255

        cv2.drawContours(
            canvas,
            [contour],
            -1,
            (0, 0, 255),
            2
        )

        return canvas

    recon_img5 = create_recon_image(recon5)
    recon_img10 = create_recon_image(recon10)
    recon_img20 = create_recon_image(recon20)

    # VISUALISASI
    fig, ax = plt.subplots(
        2,
        4,
        figsize=(18, 8)
    )

    fig.suptitle(
        f"ANALISIS BENTUK - {label.upper()}",
        fontsize=16,
        fontweight="bold"
    )

    ax[0, 0].imshow(
        cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )
    )

    ax[0, 0].set_title("Gambar Asli")
    ax[0, 0].axis("off")

    ax[0, 1].imshow(
        cv2.cvtColor(
            polygon_img,
            cv2.COLOR_BGR2RGB
        )
    )

    ax[0, 1].set_title("Polygon")
    ax[0, 1].axis("off")

    ax[0, 2].plot(chain4_norm[:100])

    ax[0, 2].set_title(
        "Chain Code 4"
    )

    ax[0, 2].grid(True)

    ax[0, 3].plot(chain8_norm[:100])

    ax[0, 3].set_title(
        "Chain Code 8"
    )

    ax[0, 3].grid(True)

    ax[1, 0].imshow(
        cv2.cvtColor(
            recon_img5,
            cv2.COLOR_BGR2RGB
        )
    )

    ax[1, 0].set_title("FD = 5")
    ax[1, 0].axis("off")

    ax[1, 1].imshow(
        cv2.cvtColor(
            recon_img10,
            cv2.COLOR_BGR2RGB
        )
    )

    ax[1, 1].set_title("FD = 10")
    ax[1, 1].axis("off")

    ax[1, 2].imshow(
        cv2.cvtColor(
            recon_img20,
            cv2.COLOR_BGR2RGB
        )
    )

    ax[1, 2].set_title("FD = 20")
    ax[1, 2].axis("off")

    ax[1, 3].plot(
        np.abs(fd[:50])
    )

    ax[1, 3].set_title(
        "Spektrum Fourier"
    )

    ax[1, 3].grid(True)

    plt.tight_layout()
    plt.show()

# =========================================
# FITUR KLASIFIKASI
# =========================================
fitur_region = [
    "Area",
    "Perimeter",
    "Aspect_Ratio"
]

fitur_moment = [
    "Hu1",
    "Hu2",
    "Hu3"
]

fitur_fourier = [
    "FD5",
    "FD10",
    "FD20"
]

fitur_semua = (
    fitur_region +
    fitur_moment +
    fitur_fourier
)

# =========================================
# EVALUASI KNN
# =========================================
def evaluasi_knn(fitur):

    X = df[fitur].values

    y = df["Label"].values

    X_train, X_test, y_train, y_test = \
        train_test_split(

            X,
            y,

            test_size=0.3,

            random_state=42,

            stratify=y
        )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    )

    X_test = scaler.transform(
        X_test
    )

    knn = KNeighborsClassifier(
        n_neighbors=3
    )

    knn.fit(
        X_train,
        y_train
    )

    y_pred = knn.predict(
        X_test
    )

    acc = accuracy_score(
        y_test,
        y_pred
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    return acc, cm, y

# =========================================
# EVALUASI SEMUA FITUR
# =========================================
akurasi_region, cm_region, y_region = evaluasi_knn(
    fitur_region
)

akurasi_moment, cm_moment, y_moment = evaluasi_knn(
    fitur_moment
)

akurasi_fourier, cm_fourier, y_fourier = evaluasi_knn(
    fitur_fourier
)

akurasi_semua, cm_semua, y_semua = evaluasi_knn(
    fitur_semua
)

# =========================================
# CONFUSION MATRIX
# =========================================
fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 10)
)

fig.suptitle(
    "CONFUSION MATRIX",
    fontsize=16,
    fontweight="bold"
)

conf_data = [

    (
        cm_region,
        "REGION",
        akurasi_region,
        axes[0, 0]
    ),

    (
        cm_moment,
        "MOMENT",
        akurasi_moment,
        axes[0, 1]
    ),

    (
        cm_fourier,
        "FOURIER",
        akurasi_fourier,
        axes[1, 0]
    ),

    (
        cm_semua,
        "SEMUA FITUR",
        akurasi_semua,
        axes[1, 1]
    )
]

for cm, nama, acc, ax in conf_data:

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.unique(y_region)
    )

    disp.plot(
        cmap="Blues",
        ax=ax,
        colorbar=False
    )

    ax.set_title(
        f"{nama}\nAkurasi: {acc*100:.2f}%"
    )

plt.tight_layout()
plt.show()

# =========================================
# HASIL AKURASI
# =========================================
hasil = {

    "Region": akurasi_region,

    "Moment": akurasi_moment,

    "Fourier": akurasi_fourier,

    "Semua": akurasi_semua
}

print("\n===================================")
print("HASIL AKURASI")
print("===================================")

for k, v in hasil.items():

    print(
        k,
        ":",
        round(v * 100, 2),
        "%"
    )

# =========================================
# GRAFIK AKURASI
# =========================================
plt.figure(figsize=(8, 5))

kategori = list(hasil.keys())

nilai = [
    v * 100
    for v in hasil.values()
]

bars = plt.bar(
    kategori,
    nilai
)

plt.title(
    "Perbandingan Akurasi Descriptor",
    fontsize=14,
    fontweight="bold"
)

plt.ylabel("Akurasi (%)")

plt.ylim(0, 100)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 1,
        f"{height:.2f}%",
        ha='center'
    )

plt.grid(
    axis='y',
    linestyle='--',
    alpha=0.5
)

plt.show()

# =========================================
# FITUR PALING DISKRIMINATIF
# =========================================
fitur_terbaik = max(
    hasil,
    key=hasil.get
)

print("\n===================================")
print("FITUR PALING DISKRIMINATIF")
print("===================================")

print(
    fitur_terbaik,
    "dengan akurasi",
    round(
        hasil[fitur_terbaik] * 100,
        2
    ),
    "%"
)
