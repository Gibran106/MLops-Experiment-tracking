from pathlib import Path
from ultralytics import YOLO

DATA = Path("dataset_bbox_split_e4.yaml")
WEIGHTS = Path("yolo26n.pt")
OUTPUT = Path("hasil_praktik_e4")

if not DATA.exists():
    raise FileNotFoundError(f"Dataset YAML tidak ditemukan: {DATA}")

if not WEIGHTS.exists():
    raise FileNotFoundError(f"Model tidak ditemukan: {WEIGHTS}")

if OUTPUT.exists() and (OUTPUT / "E4_epochs50").exists():
    raise FileExistsError(
        f"Folder {OUTPUT / 'E4_epochs50'} sudah ada. "
        "Hentikan agar hasil sebelumnya tidak tertimpa."
    )

print("Memuat model YOLO26n pretrained...")
model = YOLO(str(WEIGHTS))

print("Memulai training E4...")
results = model.train(
    data=str(DATA.resolve()),
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=2,
    project=str(OUTPUT),
    name="E4_epochs50",
    pretrained=True,
    patience=50,
    save=True,
    save_period=10,
    plots=True,
    amp=False,
    exist_ok=False
)

print("\nTraining E4 selesai!")
print("Lokasi hasil:", results.save_dir)
