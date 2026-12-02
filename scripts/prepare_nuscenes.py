import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points, box_in_image, BoxVisibility

CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


def map_grouped_category(category_name: str) -> str:
    """Agrupa las categorías detalladas de nuScenes en 3 clases principales."""
    if category_name.startswith("vehicle."):
        return "vehiculo"
    if category_name.startswith("human.pedestrian."):
        return "peaton"
    return "otros"


def build_scene_splits(nusc: NuScenes, seed: int = 42) -> dict[str, str]:
    """Divide las escenas completas en train (60%), val (20%) y test (20%)."""
    scene_tokens = sorted([s["token"] for s in nusc.scene])
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(scene_tokens))

    n_total = len(shuffled)
    n_train = max(1, int(round(n_total * 0.6)))
    n_val = max(1, int(round(n_total * 0.2)))

    splits = {}
    for idx, token in enumerate(shuffled):
        if idx < n_train:
            splits[token] = "train"
        elif idx < n_train + n_val:
            splits[token] = "val"
        else:
            splits[token] = "test"
    return splits


def extract_crop_for_annotation(
    nusc: NuScenes,
    sample: dict,
    ann_token: str,
    crop_size: int = 64,
) -> np.ndarray | None:
    """Busca la primera cámara donde el objeto sea visible y extrae su recorte."""
    for cam in CAMERAS:
        cam_token = sample["data"][cam]
        cam_data = nusc.get("sample_data", cam_token)
        img_path = Path(nusc.dataroot) / cam_data["filename"]

        _, boxes, camera_intrinsic = nusc.get_sample_data(
            cam_token,
            box_vis_level=BoxVisibility.ANY,
            selected_anntokens=[ann_token],
        )
        if not boxes:
            continue

        box = boxes[0]
        im_size = (cam_data["width"], cam_data["height"])
        if not box_in_image(box, camera_intrinsic, im_size, vis_level=BoxVisibility.ANY):
            continue

        corners_3d = box.corners()
        corners_2d = view_points(corners_3d, camera_intrinsic, normalize=True)[:2, :]

        x_min = max(0, int(np.floor(np.min(corners_2d[0, :]))))
        y_min = max(0, int(np.floor(np.min(corners_2d[1, :]))))
        x_max = min(im_size[0], int(np.ceil(np.max(corners_2d[0, :]))))
        y_max = min(im_size[1], int(np.ceil(np.max(corners_2d[1, :]))))

        if (x_max - x_min) < 4 or (y_max - y_min) < 4:
            continue

        with Image.open(img_path) as img:
            crop = img.crop((x_min, y_min, x_max, y_max)).resize(
                (crop_size, crop_size), Image.Resampling.BILINEAR
            )
            return np.asarray(crop, dtype=np.uint8)

    return None


def main():
    parser = argparse.ArgumentParser(description="Preparación de datos nuScenes para entrenamiento distribuido")
    parser.add_argument("--dataroot", type=str, required=True, help="Ruta a la carpeta de nuScenes (ej. C:/nuscenes)")
    parser.add_argument("--version", type=str, default="v1.0-mini", help="Versión de nuScenes")
    parser.add_argument("--output-dir", type=str, default="./data", help="Carpeta de salida")
    parser.add_argument("--crop-size", type=int, default=64, help="Tamaño cuadrado de recorte (ej. 64)")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para partición por escena")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DATA_PREP] Cargando nuScenes ({args.version}) desde {args.dataroot}...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    scene_splits = build_scene_splits(nusc, seed=args.seed)

    rows = []
    crops = []
    crop_labels = []
    crop_splits = []

    for scene in nusc.scene:
        scene_token = scene["token"]
        scene_name = scene["name"]
        split = scene_splits[scene_token]
        sample_token = scene["first_sample_token"]

        while sample_token:
            sample = nusc.get("sample", sample_token)
            # Pose del vehículo ego (usando LIDAR_TOP como referencia espacial)
            lidar_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            ego_pose = nusc.get("ego_pose", lidar_data["ego_pose_token"])
            ego_pos = np.array(ego_pose["translation"], dtype=np.float64)

            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                obj_pos = np.array(ann["translation"], dtype=np.float64)
                distance = float(np.linalg.norm(obj_pos - ego_pos))

                # Velocidad escalar (m/s) en el plano XY
                vel = nusc.box_velocity(ann_token)
                speed = float(np.linalg.norm(vel[:2])) if not np.isnan(vel).any() else 0.0

                # Tamaño: nuScenes guarda [width, length, height]
                width, length, height = [float(v) for v in ann["size"]]
                visibility = int(ann["visibility_token"]) if ann["visibility_token"] else -1
                cat_raw = ann["category_name"]
                cat_group = map_grouped_category(cat_raw)

                rows.append({
                    "sample_token": sample_token,
                    "ann_token": ann_token,
                    "scene_token": scene_token,
                    "scene_name": scene_name,
                    "split": split,
                    "category": cat_raw,
                    "category_group": cat_group,
                    "width": width,
                    "length": length,
                    "height": height,
                    "distance": round(distance, 4),
                    "visibility": visibility,
                    "num_lidar_pts": int(ann["num_lidar_pts"]),
                    "num_radar_pts": int(ann["num_radar_pts"]),
                    "speed": round(speed, 4),
                })

                # Extraer recorte de imagen para la CNN
                crop_arr = extract_crop_for_annotation(nusc, sample, ann_token, crop_size=args.crop_size)
                if crop_arr is not None:
                    crops.append(crop_arr)
                    crop_labels.append(cat_group)
                    crop_splits.append(split)

            sample_token = sample["next"]

    df_obj = pd.DataFrame(rows)
    csv_path = out_dir / "objetos.csv"
    df_obj.to_csv(csv_path, index=False, encoding="utf-8")

    # Guardar recortes de imagen y sus etiquetas/splits alineados
    crops_np = np.stack(crops, axis=0) if crops else np.empty((0, args.crop_size, args.crop_size, 3), dtype=np.uint8)
    np.save(out_dir / "recortes.npy", crops_np)

    df_crops = pd.DataFrame({
        "label": crop_labels,
        "split": crop_splits,
    })
    df_crops.to_csv(out_dir / "recortes_meta.csv", index=False, encoding="utf-8")

    manifest = {
        "dataset_version": f"{args.version}-seed{args.seed}-crop{args.crop_size}",
        "total_objects": len(df_obj),
        "total_crops": int(crops_np.shape[0]),
        "crop_shape": list(crops_np.shape),
        "scene_splits": scene_splits,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[DATA_PREP] Listo. Objetos: {len(df_obj)} | Recortes: {crops_np.shape}")
    print(f"[DATA_PREP] Distribución de splits en objetos:\n{df_obj['split'].value_counts()}")


if __name__ == "__main__":
    main()