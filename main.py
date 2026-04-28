import math
import os
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from PIL import Image


DRAW_SET = "ABCDEFGHIJKLMNOPQRSTU0123456789"
MOVE_SET = "abcdefghijklmnopqrstu"


def apply_rules(word: str, rules: dict) -> str:
    return "".join(rules.get(ch, ch) for ch in word)


def generate_iterations(axiom: str, rules: dict, iterations: int) -> list:
    words = [axiom]
    word = axiom
    for _ in range(iterations):
        word = apply_rules(word, rules)
        words.append(word)
    return words


def interpret_2d(word: str, angle_deg: float, step: float = 1.0) -> list:
    x = y = 0.0
    heading = 90.0
    stack = []
    segments = []

    for ch in word:
        if ch in DRAW_SET:
            rad = math.radians(heading)
            nx = x + step * math.cos(rad)
            ny = y + step * math.sin(rad)
            segments.append(((x, y), (nx, ny)))
            x, y = nx, ny
        elif ch in MOVE_SET:
            rad = math.radians(heading)
            x += step * math.cos(rad)
            y += step * math.sin(rad)
        elif ch == "+":
            heading += angle_deg
        elif ch == "-":
            heading -= angle_deg
        elif ch == "|":
            heading += 180.0
        elif ch == "[":
            stack.append((x, y, heading))
        elif ch == "]" and stack:
            x, y, heading = stack.pop()

    return segments


def draw_2d(ax, segments, color: str = "green", linewidth: float = 0.8) -> None:
    if not segments:
        return
    lc = LineCollection(segments, colors=color, linewidths=linewidth)
    ax.add_collection(lc)
    all_pts = [pt for seg in segments for pt in seg]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    xspan = max(xs) - min(xs) or 1.0
    yspan = max(ys) - min(ys) or 1.0
    pad = 0.05 * max(xspan, yspan)
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)


def rotate(vec: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return c * vec + s * np.cross(axis, vec) + (1.0 - c) * np.dot(axis, vec) * axis


def interpret_3d(word: str, angle_deg: float, step: float = 1.0) -> list:
    pos = np.zeros(3)
    H = np.array([0.0, 1.0, 0.0])
    L = np.array([-1.0, 0.0, 0.0])
    U = np.array([0.0, 0.0, 1.0])
    stack = []
    segments = []

    for ch in word:
        if ch in DRAW_SET:
            npos = pos + step * H
            segments.append((tuple(pos), tuple(npos)))
            pos = npos
        elif ch in MOVE_SET:
            pos = pos + step * H
        elif ch == "+":
            H, L = rotate(H, U, angle_deg), rotate(L, U, angle_deg)
        elif ch == "-":
            H, L = rotate(H, U, -angle_deg), rotate(L, U, -angle_deg)
        elif ch == "&":
            H, U = rotate(H, L, angle_deg), rotate(U, L, angle_deg)
        elif ch == "^":
            H, U = rotate(H, L, -angle_deg), rotate(U, L, -angle_deg)
        elif ch == "\\":
            L, U = rotate(L, H, angle_deg), rotate(U, H, angle_deg)
        elif ch == "/":
            L, U = rotate(L, H, -angle_deg), rotate(U, H, -angle_deg)
        elif ch == "|":
            H, L = rotate(H, U, 180.0), rotate(L, U, 180.0)
        elif ch == "[":
            stack.append((pos.copy(), H.copy(), L.copy(), U.copy()))
        elif ch == "]" and stack:
            pos, H, L, U = (s.copy() for s in stack.pop())

    return segments


def draw_3d(ax, segments, color: str = "saddlebrown", linewidth: float = 0.5) -> None:
    if not segments:
        return
    lc = Line3DCollection(segments, colors=color, linewidths=linewidth)
    ax.add_collection3d(lc)

    all_pts = [pt for seg in segments for pt in seg]
    coords = list(zip(*all_pts))
    ranges = [max(c) - min(c) or 1.0 for c in coords]
    mids = [(max(c) + min(c)) / 2.0 for c in coords]
    half = max(ranges) / 2.0

    ax.set_xlim3d(mids[0] - half, mids[0] + half)
    ax.set_ylim3d(mids[1] - half, mids[1] + half)
    ax.set_zlim3d(mids[2] - half, mids[2] + half)


def export_obj(segments: list, obj_path: str, cylinder_radius: float = 0.15, sides: int = 8) -> None:
    def make_orthonormal(direction: np.ndarray):
        d = direction / (np.linalg.norm(direction) + 1e-10)
        if abs(d[0]) < 0.9:
            perp1 = np.array([d[1], -d[0], 0.0])
        else:
            perp1 = np.array([0.0, d[2], -d[1]])
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(d, perp1)
        return perp1, perp2

    vertices = []
    faces = []

    for start, end in segments:
        start_idx = len(vertices) + 1
        direction = np.array(end) - np.array(start)
        perp1, perp2 = make_orthonormal(direction)

        for i in range(sides):
            angle = 2 * math.pi * i / sides
            offset = cylinder_radius * (math.cos(angle) * perp1 + math.sin(angle) * perp2)
            vertices.append(tuple(np.array(start) + offset))
            vertices.append(tuple(np.array(end) + offset))

        for i in range(sides):
            i_next = (i + 1) % sides
            v0 = start_idx + i * 2
            v1 = start_idx + i * 2 + 1
            v2 = start_idx + i_next * 2
            v3 = start_idx + i_next * 2 + 1
            faces.append((v0, v1, v3))
            faces.append((v0, v3, v2))

    with open(obj_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# L-system 3D export (cylinder mesh)\n")
        fh.write(f"# segments: {len(segments)}\n")
        for v in vertices:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in faces:
            fh.write(f"f {f[0]} {f[1]} {f[2]}\n")


def Lsystem(
    axiom: str,
    rules: dict,
    angle: float,
    iterations: int,
    step: float = 1.0,
    title: str = "L-System",
    color: str = "green",
    linewidth: float = 0.8,
    gif_path: str | None = None,
    obj_path: str | None = None,
    gif_duration: int = 800,
    output_dir: str = ".",
    mode: str = "2d",
) -> list:
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'=' * 62}")
    print(f"  {title}")
    print(f"  Axiom   : {axiom}")
    print(f"  Rules   : {rules}")
    print(f"  Angle   : {angle} deg   Mode: {mode.upper()}")
    print(f"{'=' * 62}")

    words = generate_iterations(axiom, rules, iterations)

    for i, w in enumerate(words):
        preview = w if len(w) <= 80 else w[:77] + "…"
        print(f"  iter {i:2d}  (len={len(w):>7,}):  {preview}")

    def make_fig(word: str, label: str):
        if mode == "3d":
            fig = plt.figure(figsize=(8, 8), facecolor="white")
            ax = fig.add_subplot(111, projection="3d")
            ax.set_facecolor("white")
            segments = interpret_3d(word, angle, step)
            draw_3d(ax, segments, color=color, linewidth=linewidth)
            ax.set_title(label, fontsize=9)
            ax.set_axis_off()
        else:
            fig, ax = plt.subplots(figsize=(8, 8), facecolor="white")
            ax.set_facecolor("white")
            segments = interpret_2d(word, angle, step)
            draw_2d(ax, segments, color=color, linewidth=linewidth)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(label, fontsize=9)
        return fig

    if mode != "3d":
        frames = []
        for i, word in enumerate(words):
            label = f"{title}  [iteration {i}]"
            fig = make_fig(word, label)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=80, facecolor="white")
            buf.seek(0)
            frames.append(Image.open(buf).convert("RGBA"))
            buf.close()
            plt.close(fig)

        if gif_path is None:
            gif_path = os.path.join(output_dir, f"{title}_animation.gif")

        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            optimize=False,
            duration=gif_duration,
            loop=0,
        )
        print(f"  Animation : {gif_path}")

    if mode == "3d":
        if obj_path is None:
            obj_path = os.path.join(output_dir, f"{title}_final.obj")
        segments = interpret_3d(words[-1], angle, step)
        export_obj(segments, obj_path)
        print(f"  OBJ       : {obj_path}")

    fig = make_fig(words[-1], f"{title}  [iteration {iterations}]")
    final_path = os.path.join(output_dir, f"{title}_final.png")
    fig.savefig(final_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Final PNG : {final_path}")

    return words


def demo_koch_snowflake(output_dir: str = ".") -> list:
    return Lsystem(
        axiom="F--F--F",
        rules={"F": "F+F--F+F"},
        angle=60,
        iterations=4,
        title="Koch_Snowflake",
        color="royalblue",
        output_dir=output_dir,
    )


def demo_sierpinski_triangle(output_dir: str = ".") -> list:
    return Lsystem(
        axiom="A",
        rules={"A": "B-A-B", "B": "A+B+A"},
        angle=60,
        iterations=7,
        title="Sierpinski_Triangle",
        color="darkorange",
        output_dir=output_dir,
    )


def demo_dragon_curve(output_dir: str = ".") -> list:
    return Lsystem(
        axiom="FX",
        rules={"X": "X+YF+", "Y": "-FX-Y"},
        angle=90,
        iterations=12,
        title="Dragon_Curve",
        color="crimson",
        output_dir=output_dir,
    )


def demo_fractal_plant(output_dir: str = ".") -> list:
    return Lsystem(
        axiom="X",
        rules={"X": "F+[[X]-X]-F[-FX]+X", "F": "FF"},
        angle=25,
        iterations=5,
        title="Fractal_Plant",
        color="forestgreen",
        output_dir=output_dir,
    )


def demo_hilbert_curve(output_dir: str = ".") -> list:
    return Lsystem(
        axiom="X",
        rules={"X": "-YF+XFX+FY-", "Y": "+XF-YFY-FX+"},
        angle=90,
        iterations=6,
        title="Hilbert_Curve",
        color="mediumpurple",
        output_dir=output_dir,
    )


def demo_3d_tree(output_dir: str = ".") -> list:
    return Lsystem(
        axiom="A",
        rules={"A": "F[+A][-A][&A][^A]", "F": "FF"},
        angle=25.7,
        iterations=4,
        step=1.0,
        title="3D_Fractal_Tree",
        color="saddlebrown",
        mode="3d",
        output_dir=output_dir,
    )


if __name__ == "__main__":
    out = "output"
    demo_koch_snowflake(out)
    demo_sierpinski_triangle(out)
    demo_dragon_curve(out)
    demo_fractal_plant(out)
    demo_hilbert_curve(out)
    demo_3d_tree(out)
