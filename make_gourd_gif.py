
from pathlib import Path
import argparse
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image


def read_mtl(path):
    materials = {}
    if not path.exists():
        return materials
    current = None
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "newmtl" and len(parts) > 1:
            current = parts[1]
        elif parts[0] == "Kd" and current and len(parts) >= 4:
            materials[current] = np.clip(np.asarray(parts[1:4], float), 0, 1)
    return materials


def read_obj(path):
    vertices, faces, face_materials = [], [], []
    material = "default"
    for line in path.read_text(errors="ignore").splitlines():
        p = line.strip().split()
        if not p or p[0].startswith("#"):
            continue
        if p[0] == "v" and len(p) >= 4:
            vertices.append([float(p[1]), float(p[2]), float(p[3])])
        elif p[0] == "usemtl" and len(p) > 1:
            material = p[1]
        elif p[0] == "f" and len(p) >= 4:
            ids = []
            for token in p[1:]:
                index = int(token.split("/")[0])
                ids.append(index - 1 if index > 0 else len(vertices) + index)
            for j in range(1, len(ids) - 1):
                faces.append([ids[0], ids[j], ids[j + 1]])
                face_materials.append(material)
    if not vertices or not faces:
        raise ValueError(f"В {path} не найдены вершины или грани OBJ")
    return np.asarray(vertices, float), np.asarray(faces, int), face_materials


def subdivide_large_faces(vertices, faces, materials, max_edge=1.25):
    """Делит слишком крупные треугольники, чтобы корректно сортировать глубину."""
    verts = [row.copy() for row in vertices]
    result_faces, result_materials = [], []
    midpoint_cache = {}

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in midpoint_cache:
            midpoint_cache[key] = len(verts)
            verts.append((verts[a] + verts[b]) / 2.0)
        return midpoint_cache[key]

    for face, material in zip(faces, materials):
        pending = [tuple(map(int, face))]
        while pending:
            a, b, c = pending.pop()
            edges = [(np.linalg.norm(verts[a] - verts[b]), a, b, c),
                     (np.linalg.norm(verts[b] - verts[c]), b, c, a),
                     (np.linalg.norm(verts[c] - verts[a]), c, a, b)]
            length, u, v, opposite = max(edges, key=lambda item: item[0])
            if length <= max_edge:
                result_faces.append((a, b, c))
                result_materials.append(material)
            else:
                mid = midpoint(u, v)
                pending.append((u, mid, opposite))
                pending.append((mid, v, opposite))
    return np.asarray(verts, float), np.asarray(result_faces, int), result_materials


def face_normals(vertices, faces):
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    return normals / np.maximum(lengths[:, None], 1e-12)


def make_gourd_transform(vertices, center, yaw, scale):
    v = vertices.copy()
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2
    v[:, 1] -= v[:, 1].min()
    v *= scale
    a = math.radians(yaw)
    rotation = np.array([
        [math.cos(a), 0, math.sin(a)],
        [0, 1, 0],
        [-math.sin(a), 0, math.cos(a)],
    ])
    return v @ rotation.T + np.asarray(center, float)


def mesh_colors(vertices, faces, base_colors, light_position, ambient=0.42):
    normals = face_normals(vertices, faces)
    centers = vertices[faces].mean(axis=1)
    to_light = np.asarray(light_position)[None, :] - centers
    to_light /= np.maximum(np.linalg.norm(to_light, axis=1)[:, None], 1e-12)
    diffuse = np.maximum(0.0, np.einsum("ij,ij->i", normals, to_light))
    intensity = ambient + (1.0 - ambient) * diffuse
    return np.clip(base_colors * intensity[:, None], 0, 1)


def camera_project(world_vertices, camera_position, target, aspect, fov_degrees):
    """Переводит мировые XYZ в экранные XY перспективной камеры."""
    world_up = np.array([0.0, 1.0, 0.0])
    forward = target - camera_position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    relative = world_vertices - camera_position
    depth = relative @ forward
    cam_x = relative @ right
    cam_y = relative @ up

    focal = 1.0 / math.tan(math.radians(fov_degrees) / 2.0)
    safe_depth = np.maximum(depth, 1e-5)
    screen_x = (cam_x * focal / safe_depth) / aspect
    screen_y = cam_y * focal / safe_depth
    return np.column_stack((screen_x, screen_y)), depth


def render_frame(scene_vertices, scene_faces, scene_colors,
                 gourd_vertices, gourd_faces, gourd_colors,
                 camera_position, target, args):
    aspect = args.width / args.height
    projected_scene, depth_scene = camera_project(
        scene_vertices, camera_position, target, aspect, args.fov
    )
    projected_gourd, depth_gourd = camera_project(
        gourd_vertices, camera_position, target, aspect, args.fov
    )

    all_faces = np.concatenate((scene_faces, gourd_faces + len(scene_vertices)), axis=0)
    all_projected = np.vstack((projected_scene, projected_gourd))
    all_depth = np.concatenate((depth_scene, depth_gourd))
    all_colors = np.vstack((scene_colors, gourd_colors))

    face_depth = all_depth[all_faces].mean(axis=1)
    # Painter's algorithm: дальние грани рисуются первыми, ближние — поверх них.
    order = np.argsort(face_depth)[::-1]
    polygons, colors = [], []
    for face_index in order:
        tri = all_faces[face_index]
        depths = all_depth[tri]
        if np.any(depths <= 0.12):
            continue
        polygon = all_projected[tri]
        if np.max(np.abs(polygon)) > 80:
            continue
        polygons.append(polygon)
        colors.append(all_colors[face_index])

    fig = plt.figure(figsize=(args.width / 100, args.height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    sky = "#cfe0e8"
    fig.patch.set_facecolor(sky)
    ax.set_facecolor(sky)
    collection = PolyCollection(
        polygons, facecolors=colors, edgecolors="none", linewidths=0,
        antialiaseds=False
    )
    ax.add_collection(collection)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("auto")
    ax.axis("off")

    fig.canvas.draw()
    frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    plt.close(fig)
    return frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=192)


def create_animation(args):
    base = Path(__file__).resolve().parent
    gourd_path = Path(args.gourd) if args.gourd else base / "gourd.obj"
    garden_path = Path(args.garden) if args.garden else base / "garden.obj"
    mtl_path = Path(args.mtl) if args.mtl else garden_path.with_suffix(".mtl")
    output = Path(args.output)
    if not output.is_absolute():
        output = base / output
    for path in (gourd_path, garden_path):
        if not path.exists():
            raise FileNotFoundError(f"Не найден файл: {path}")

    gv, gf, _ = read_obj(gourd_path)
    sv, sf, garden_materials = read_obj(garden_path)
    # Большие поверхности (особенно газон) дробятся на мелкие грани.
    # Иначе одна гигантская грань может ошибочно перекрыть тыкву при сортировке глубины.
    sv, sf, garden_materials = subdivide_large_faces(
        sv, sf, garden_materials, max_edge=1.25
    )
    mtl = read_mtl(mtl_path)
    fallback = {
        "grass": (0.25, 0.43, 0.20), "path_stone": (0.62, 0.57, 0.46),
        "wood": (0.34, 0.19, 0.09), "wood_light": (0.52, 0.32, 0.16),
        "leaf_dark": (0.12, 0.30, 0.12), "leaf": (0.20, 0.42, 0.16),
        "leaf_light": (0.31, 0.50, 0.19), "soil": (0.25, 0.16, 0.09),
        "flower_red": (0.75, 0.12, 0.12), "flower_yellow": (0.95, 0.68, 0.10),
        "flower_purple": (0.48, 0.22, 0.62), "flower_center": (0.95, 0.78, 0.22),
        "roof": (0.25, 0.18, 0.14), "wall": (0.72, 0.62, 0.45),
        "glass": (0.22, 0.42, 0.52),
    }
    garden_base = np.asarray([
        mtl.get(name, np.asarray(fallback.get(name, (0.55, 0.55, 0.55))))
        for name in garden_materials
    ])

    raw_height = gv[:, 1].max() - gv[:, 1].min()
    scale = args.gourd_height / raw_height
    gourd_base = np.tile(np.array([[0.76, 0.43, 0.17]]), (len(gf), 1))

    frames = []
    count = max(4, args.frames)
    for i in range(count):
        phase = 2 * math.pi * i / count

        # Тыква заметно перемещается по вытянутой замкнутой траектории
        # относительно неподвижного сада; небольшое покачивание добавляет
        # ощущение самостоятельного движения, не меняя форму модели.
        object_x = args.path_radius * math.cos(phase)
        object_z = args.path_radius * 0.80 * math.sin(phase)
        object_y = 0.035 + args.gourd_bob * (0.5 + 0.5 * math.sin(2.0 * phase))
        yaw = (args.spin * i / count) % 360.0
        gourd_world = make_gourd_transform(
            gv, (object_x, object_y, object_z), yaw, scale
        )

        # Камера сопровождает тыкву, но движется по независимой орбите:
        # поэтому она действительно меняет ракурс относительно объекта.
        # Высота камеры плавно меняется в течение облёта, создавая
        # чередование более горизонтального и верхнего ракурсов.
        camera_angle = (args.camera_orbits * phase
                        + math.radians(args.camera_start))
        camera_height_now = (
            args.camera_height
            + args.camera_height_swing * (0.5 + 0.5 * math.sin(phase - math.pi / 2))
        )
        camera_position = np.array([
            object_x + args.camera_radius * math.cos(camera_angle),
            args.look_height + camera_height_now,
            object_z + args.camera_radius * math.sin(camera_angle),
        ])
        target = np.array([object_x, args.look_height, object_z])

        # Садовые координаты и их порядок не меняются ни в одном кадре.
        light_position = np.array([5.0, 9.0, 4.0])
        garden_colors = mesh_colors(sv, sf, garden_base, light_position, ambient=0.48)
        gourd_colors = mesh_colors(gourd_world, gf, gourd_base,
                                   light_position, ambient=0.34)
        frames.append(render_frame(
            sv, sf, garden_colors, gourd_world, gf, gourd_colors,
            camera_position, target, args
        ))
        if (i + 1) % 4 == 0 or i == count - 1:
            print(f"Обработано кадров: {i + 1}/{count}")

    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output, save_all=True, append_images=frames[1:],
        duration=max(20, int(args.duration * 1000 / count)),
        loop=0, optimize=False
    )
    print(f"GIF сохранён: {output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Анимация тыквы в неподвижном саду")
    parser.add_argument("--gourd", default=None, help="Путь к gourd.obj")
    parser.add_argument("--garden", default=None, help="Путь к garden.obj")
    parser.add_argument("--mtl", default=None, help="Путь к garden.mtl")
    parser.add_argument("--output", default="gourd_in_garden.gif")
    parser.add_argument("--frames", type=int, default=36)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--gourd-height", type=float, default=2.8)
    parser.add_argument("--path-radius", type=float, default=7.2,
                        help="Радиус перемещения тыквы по саду")
    parser.add_argument("--gourd-bob", type=float, default=0.42,
                        help="Амплитуда вертикального покачивания тыквы")
    parser.add_argument("--camera-radius", type=float, default=7.5)
    parser.add_argument("--camera-height", type=float, default=4.8,
                        help="Минимальная высота камеры над точкой наведения")
    parser.add_argument("--camera-height-swing", type=float, default=2.2,
                        help="Изменение высоты камеры для верхних ракурсов")
    parser.add_argument("--camera-orbits", type=float, default=1.5,
                        help="Число облётов камеры за один цикл движения тыквы")
    parser.add_argument("--look-height", type=float, default=1.35,
                        help="Высота точки, на которую смотрит камера")
    parser.add_argument("--fov", type=float, default=48.0,
                        help="Вертикальный угол обзора камеры")
    parser.add_argument("--spin", type=float, default=360.0,
                        help="Поворот тыквы за полный цикл, в градусах")
    parser.add_argument("--camera-start", type=float, default=-35.0)
    return parser.parse_args()


if __name__ == "__main__":
    create_animation(parse_args())
