import argparse
import csv
import os

import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import kp_utils as ku


def task_1ab(img, methods, out):
    gray = ku.to_gray(img)
    features = {}
    print("\n=== 1a/1b: numar de keypoints pe metoda ===")
    for m in methods:
        kps, des = ku.detect(m, gray, name="original")
        features[m] = (kps, des)
        print(f"{m:<11} {len(kps):>6} keypoints")

        vis = cv2.drawKeypoints(img, kps, None, color=(0, 255, 0),
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        cv2.putText(vis, f"{m}: {len(kps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(out, f"1a_keypoints_{m}.jpg"), vis)

    print("\n=== 1b: distributia pe grila 8x8 ===")
    grids = {m: ku.grid_counts(features[m][0], gray.shape) for m in methods}
    with open(os.path.join(out, "1b_grid_8x8.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        for m, G in grids.items():
            total = G.sum()
            empty = int((G == 0).sum())
            cv_ = G.std() / G.mean() if G.mean() > 0 else float("nan")
            top8 = np.sort(G.ravel())[-8:].sum() / total * 100 if total else 0
            print(f"\n{m}: total={total}, celule goale={empty}/64, "
                  f"std/medie={cv_:.2f}, top 8 celule={top8:.1f}% din puncte")
            print(G)
            wr.writerow([m])
            wr.writerows(G.tolist())
            wr.writerow([])

    cols = min(3, len(methods))
    rows = int(np.ceil(len(methods) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, m in zip(axes, methods):
        G = grids[m]
        P = G / G.sum() * 100 if G.sum() else G
        im = ax.imshow(P, cmap="hot")
        ax.set_title(f"{m} ({G.sum()} kp), % per celula")
        for r in range(8):
            for c in range(8):
                ax.text(c, r, G[r, c], ha="center", va="center",
                        fontsize=7, color="cyan")
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes[len(methods):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "1b_grid_heatmaps.png"), dpi=120)
    plt.close(fig)
    return features


def blur_transforms():
    t = []
    for k in (3, 5, 9, 15):
        t.append((f"medie {k}x{k}", lambda im, k=k: (cv2.blur(im, (k, k)), None)))
    for k in (3, 5, 9, 15):
        t.append((f"gauss {k}x{k}",
                  lambda im, k=k: (cv2.GaussianBlur(im, (k, k), 0), None)))
    return t


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2        
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh)), M


def rotation_transforms():
    angles = (15, 30, 45, 90, 180, -15, -30, -45)
    return [(f"rotatie {a:+d}", lambda im, a=a: rotate(im, a)) for a in angles]


def add_gaussian_noise(img, sigma, seed=0):
    rng = np.random.default_rng(seed)        
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def noise_transforms():
    return [(f"zgomot sigma={s}", lambda im, s=s: (add_gaussian_noise(im, s), None))
            for s in (5, 10, 20, 40, 60)]


def run_matching_experiment(task, img, features, methods, transforms, out,
                            example_method="SIFT"):
    gray = ku.to_gray(img)
    rows = []
    print(f"\n=== {task}: matching original vs imagine transformata ===")
    print("Format: total potriviri (corecte geometric, la <=3 px)")
    header = f"{'transformare':<18} {'metoda':<11} {'kp orig':>7} {'kp nou':>7}" + \
             "".join(f"{mt:>18}" for mt in ku.MATCHERS)
    print(header)
    print("-" * len(header))

    for label, fn in transforms:
        img2, M = fn(img)
        gray2 = ku.to_gray(img2)
        for m in methods:
            kps1, des1 = features[m]
            kps2, des2 = ku.detect(m, gray2, verbose=False)
            line = f"{label:<18} {m:<11} {len(kps1):>7} {len(kps2):>7}"
            row = {"task": task, "transformare": label, "metoda": m,
                   "kp_original": len(kps1), "kp_transformat": len(kps2)}
            for mt in ku.MATCHERS:
                matches = ku.match(des1, des2, m, mt)
                correct = ku.count_correct(matches, kps1, kps2, M)
                row[f"{mt}_total"] = len(matches)
                row[f"{mt}_corecte"] = correct
                line += f"{f'{len(matches)} ({correct})':>18}"

                if m == example_method and mt == "BF_KNN":
                    best = sorted(matches, key=lambda x: x.distance)[:50]
                    vis = cv2.drawMatches(img, kps1, img2, kps2, best, None,
                                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                    fname = f"{task}_{m}_{label}".replace(" ", "_").replace("=", "") \
                        .replace("+", "p").replace("-", "m")
                    cv2.imwrite(os.path.join(out, fname + ".jpg"), vis)
            print(line)
            rows.append(row)
        print()
    return rows


def plot_experiment(rows, task, methods, out, matcher="BF_KNN"):
    labels = list(dict.fromkeys(r["transformare"] for r in rows if r["task"] == task))
    fig, ax = plt.subplots(figsize=(10, 5))
    for m in methods:
        ys = []
        for lb in labels:
            r = next(r for r in rows if r["task"] == task and r["metoda"] == m
                     and r["transformare"] == lb)
            ys.append(100 * r[f"{matcher}_corecte"] / r["kp_original"]
                      if r["kp_original"] else 0)
        ax.plot(labels, ys, marker="o", label=m)
    ax.set_ylabel(f"% keypoints potrivite corect ({matcher})")
    ax.set_title(task)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{task}_grafic.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="rezultate_part1")
    ap.add_argument("--show", action="store_true",
                    help="deschide graficele la final")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    os.makedirs(args.out, exist_ok=True)

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Nu pot citi imaginea {args.image}")
    print(f"Imagine: {args.image}, dimensiune {img.shape[1]}x{img.shape[0]}")
    print(f"OpenCV {cv2.__version__}")

    methods = ku.available_methods()
    print("Metode disponibile:", ", ".join(methods))

    features = task_1ab(img, methods, args.out)
    match_methods = [m for m in methods if features[m][1] is not None]
    example = "SIFT" if "SIFT" in match_methods else match_methods[0]

    rows = []
    for task, tr in (("1c_blur", blur_transforms()),
                     ("1d_rotatie", rotation_transforms()),
                     ("1e_zgomot", noise_transforms())):
        rows += run_matching_experiment(task, img, features, match_methods, tr,
                                        args.out, example)
        plot_experiment(rows, task, match_methods, args.out)

    with open(os.path.join(args.out, "1cde_matching.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nRezultatele sunt in folderul '{args.out}'.")

    if args.show:
        for name in sorted(os.listdir(args.out)):
            if name.endswith(".png"):
                plt.figure(figsize=(10, 6))
                plt.imshow(plt.imread(os.path.join(args.out, name)))
                plt.axis("off"); plt.title(name)
        plt.show()


if __name__ == "__main__":
    main()
