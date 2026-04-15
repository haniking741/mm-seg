import os
import shutil
import numpy as np
from PIL import Image
from pathlib import Path

# ============================================================
# ✏️ غيّر هذه المسارات فقط
# ✅ بعد (صحيح) — فقط أضف r قبل علامة الاقتباس
MIXED_TRAIN = r"G:\dacl10k_EVA\dacl10k\AAA_MMSEG\data2\training"
MIXED_VAL   = r"G:\dacl10k_EVA\dacl10k\AAA_MMSEG\data2\validation"
OUTPUT_ROOT = r"G:\dacl10k_EVA\dacl10k\dataset_good"
# ============================================================

def separate_and_verify(mixed_dir, split_name, output_root):
    mixed_dir = Path(mixed_dir)
    img_out = Path(output_root) / "images" / split_name
    ann_out = Path(output_root) / "annotations" / split_name

    img_out.mkdir(parents=True, exist_ok=True)
    ann_out.mkdir(parents=True, exist_ok=True)

    jpg_files = list(mixed_dir.glob("*.jpg")) + list(mixed_dir.glob("*.JPG"))
    png_files = list(mixed_dir.glob("*.png")) + list(mixed_dir.glob("*.PNG"))

    print(f"\n{'='*55}")
    print(f" Split: {split_name}")
    print(f" صور JPG موجودة : {len(jpg_files)}")
    print(f" ماسكات PNG موجودة: {len(png_files)}")
    print(f"{'='*55}")

    # ---------- نسخ الصور ----------
    for f in jpg_files:
        shutil.copy2(f, img_out / f.name)

    # ---------- نسخ الماسكات ----------
    for f in png_files:
        shutil.copy2(f, ann_out / f.name)

    # ============================================================
    # التحقق 1: هل لكل صورة ماسك مقابل؟
    # ============================================================
    img_stems = {f.stem for f in jpg_files}
    ann_stems = {f.stem for f in png_files}

    matched = img_stems & ann_stems
    imgs_only = img_stems - ann_stems # صور بدون ماسك
    anns_only = ann_stems - img_stems # ماسكات بدون صورة

    print(f"\n✅ مزدوجة (صورة + ماسك) : {len(matched)}")
    if imgs_only:
        print(f"⚠️ صور بدون ماسك : {len(imgs_only)}")
        for name in list(imgs_only)[:5]:
            print(f" - {name}.jpg")
    if anns_only:
        print(f"⚠️ ماسكات بدون صورة : {len(anns_only)}")
        for name in list(anns_only)[:5]:
            print(f" - {name}.png")

    # ============================================================
    # التحقق 2: فحص الماسكات (mode + قيم البكسل)
    # ============================================================
    print(f"\n🔍 فحص عينة من الماسكات...")
    errors = []
    all_values = set()
    rgb_masks = []

    sample = list(ann_out.glob("*.png"))[:20] # فحص أول 20 ماسك

    for mask_path in sample:
        img = Image.open(mask_path)
        arr = np.array(img)
        all_values.update(np.unique(arr).tolist())

        if img.mode == "RGB":
            rgb_masks.append(mask_path.name)
        if arr.ndim == 3 and img.mode != "RGB":
            errors.append(f"{mask_path.name}: شكل غير متوقع {arr.shape}")

    print(f" Mode الماسكات : {Image.open(sample[0]).mode if sample else 'N/A'}")
    print(f" قيم البكسل الفريدة (عينة): {sorted(all_values)}")

    if rgb_masks:
        print(f"\n❌ ماسكات RGB (تحتاج تحويل): {rgb_masks[:5]}")
    else:
        print(f"\n✅ جميع الماسكات single-channel")

    # ============================================================
    # التحقق 3: أبعاد متطابقة بين الصورة وماسكها
    # ============================================================
    print(f"\n📐 فحص تطابق الأبعاد (عينة 10 صور)...")
    mismatch = []
    for img_path in list(img_out.glob("*.jpg"))[:10]:
        ann_path = ann_out / (img_path.stem + ".png")
        if ann_path.exists():
            img_size = Image.open(img_path).size # (W, H)
            ann_size = Image.open(ann_path).size
            if img_size != ann_size:
                mismatch.append(f"{img_path.name}: صورة{img_size} ≠ ماسك{ann_size}")

    if mismatch:
        print(f" ❌ أبعاد غير متطابقة:")
        for m in mismatch:
            print(f" {m}")
    else:
        print(f" ✅ الأبعاد متطابقة")

    # ============================================================
    # التحقق 4: هل القيم منطقية لـ mmseg (0 إلى 19)؟
    # ============================================================
    max_val = max(all_values) if all_values else -1
    if max_val > 19:
        print(f"\n❌ قيم بكسل أكبر من 19 (max={max_val}) — يحتاج مراجعة")
    elif max_val == 255:
        print(f"\n❌ قيم 255 موجودة — الماسكات binary وليست class IDs")
    else:
        print(f"\n✅ قيم البكسل منطقية لـ mmseg (max={max_val})")

    return len(matched), len(imgs_only), len(anns_only)


# ============================================================
# تشغيل الفصل والتحقق
# ============================================================
t_match, t_img, t_ann = separate_and_verify(MIXED_TRAIN, "train", OUTPUT_ROOT)
v_match, v_img, v_ann = separate_and_verify(MIXED_VAL, "val", OUTPUT_ROOT)

print(f"""
{'='*55}
📦 الهيكل الجديد جاهز في:
   {OUTPUT_ROOT}/
   ├── images/
   │ ├── train/ ({t_match} صورة)
   │ └── val/ ({v_match} صورة)
   └── annotations/
       ├── train/ ({t_match} ماسك)
       └── val/ ({v_match} ماسك)
{'='*55}
""")