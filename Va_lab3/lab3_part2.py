import argparse
import csv
import os
import random
import re
import time
from collections import Counter

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import kp_utils as ku

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def find_split_dir(root, keys):
    for name in sorted(os.listdir(root)):
        if os.path.isdir(os.path.join(root, name)) and \
                any(name.lower().startswith(k) for k in keys):
            return os.path.join(root, name)
    return None


def label_from(path, split_dir, regex):
    parent = os.path.dirname(path)
    if os.path.abspath(parent) != os.path.abspath(split_dir):
        rel = os.path.relpath(parent, split_dir)
        return rel.split(os.sep)[0]
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(regex, stem)
    return (m.group(1) if m else stem).lower()


def load_split(split_dir, regex, max_side, per_class=0, seed=42):
    paths = []
    for dirpath, _, files in os.walk(split_dir):
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                p = os.path.join(dirpath, f)
                paths.append((p, label_from(p, split_dir, regex)))

    if per_class > 0:
        rng = random.Random(seed)
        chosen = []
        for lab in sorted({l for _, l in paths}):
            group = [x for x in paths if x[1] == lab]
            chosen += rng.sample(group, min(per_class, len(group)))
        paths = sorted(chosen)

    items = []
    for p, lab in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)     # pasul 1: grayscale
        if img is None:
            print(f"[ATENTIE] Nu pot citi {p}, o sar.")
            continue
        s = max_side / max(img.shape)
        if max_side > 0 and s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        items.append({"name": os.path.relpath(p, split_dir), "img": img, "label": lab})
    return items


def save_match_vis(x, t, m, mt, pred, path, n_draw=40):
    matches = ku.match(x["des"], t["des"], m, mt)
    best = sorted(matches, key=lambda d: d.distance)[:n_draw]
    vis = cv2.drawMatches(x["img"], x["kps"], t["img"], t["kps"], best, None,
                          matchColor=(0, 255, 255),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    ok = pred == x["label"]
    band = np.zeros((50, vis.shape[1], 3), np.uint8)
    text = (f"{m}+{mt} | real: {x['label']} | prezis: {pred} | "
            f"{len(matches)} potriviri cu {os.path.basename(t['name'])}")
    cv2.putText(band, text, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 200, 0) if ok else (0, 0, 255), 2)
    cv2.imwrite(path, np.vstack([band, vis]))


def classify(counts, train_labels, test_name, rng, log):
    counts = np.asarray(counts)
    best = counts.max()
    S = np.flatnonzero(counts == best)           # 2c: multimea de maxim
    if best == 0:
        log.append(f"{test_name}: 0 potriviri cu toate imaginile de train")
    if len(S) == 1:                               # 2d: o singura imagine
        return train_labels[S[0]], "unic"

    votes = Counter(train_labels[j] for j in S)
    top = max(votes.values())
    winners = sorted(l for l, v in votes.items() if v == top)
    if len(winners) == 1:
        return winners[0], "vot"

    chosen = rng.choice(winners)
    log.append(f"PARITATE la {test_name}: voturi {dict(votes)} "
               f"(max={best} potriviri) -> ales aleator '{chosen}'")
    return chosen, "paritate"


def confusion_matrix(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        C[idx[t], idx[p]] += 1
    return C


def print_confusion(C, labels):
    w = max(8, max(len(l) for l in labels) + 1)
    print(" " * w + "".join(f"{l:>{w}}" for l in labels) + "   <- prezis")
    for l, row in zip(labels, C):
        print(f"{l:>{w}}" + "".join(f"{v:>{w}}" for v in row))
    print(" " * (w - 4) + "real")


def save_confusion_png(C, labels, title, path):
    fig, ax = plt.subplots(figsize=(1.5 * len(labels) + 2, 1.5 * len(labels) + 1.5))
    ax.imshow(C, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Prezis"); ax.set_ylabel("Real"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, C[i, j], ha="center", va="center",
                    color="white" if C[i, j] > C.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="implicit: toate metodele disponibile")
    ap.add_argument("--matchers", nargs="+", default=ku.MATCHERS)
    ap.add_argument("--max-side", type=int, default=640,
                    help="latura maxima dupa redimensionare (0 = fara)")
    ap.add_argument("--label-regex", default=r"([A-Za-z]+)",
                    help="regex pentru eticheta din numele fisierului")
    ap.add_argument("--max-kp", type=int, default=500,
                    help="pastreaza doar cele mai puternice N keypoints per imagine "
                         "(0 = toate; matching-ul costa ~N^2, deci 0 e FOARTE lent)")
    ap.add_argument("--train-per-class", type=int, default=20,
                    help="cate imagini de train per locatie (0 = toate)")
    ap.add_argument("--test-per-class", type=int, default=5,
                    help="cate imagini de test per locatie (0 = toate)")
    ap.add_argument("--vis-matcher", default="BF_KNN",
                    help="pentru ce matcher se salveaza imaginile cu potriviri "
                         "('none' = deloc)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="rezultate_part2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train_dir = find_split_dir(args.dataset, ("train",))
    test_dir = find_split_dir(args.dataset, ("test",))
    if not train_dir or not test_dir:
        raise SystemExit("Nu gasesc folderele train/ si test/ in " + args.dataset)

    train = load_split(train_dir, args.label_regex, args.max_side,
                       args.train_per_class, args.seed)
    test = load_split(test_dir, args.label_regex, args.max_side,
                      args.test_per_class, args.seed)
    labels = sorted({x["label"] for x in train} | {x["label"] for x in test})
    print(f"Train: {len(train)} imagini, Test: {len(test)} imagini")
    for l in labels:
        print(f"  {l:<20} train={sum(x['label'] == l for x in train):>4}  "
              f"test={sum(x['label'] == l for x in test):>4}")
    print("Verifica daca etichetele de mai sus sunt chiar cele 3 locatii!\n")

    methods = ku.available_methods(args.methods or ku.ALL_METHODS)
    summary, per_image = [], []

    for m in methods:
        t0 = time.time()
        for x in train + test:
            kps, des = ku.detect(m, x["img"], name=x["name"])
            x["kps"], x["des"] = ku.keep_strongest(kps, des, args.max_kp)
        avg = np.mean([len(x["kps"]) for x in train + test])
        print(f"\n##### {m}: descriptori calculati in {time.time() - t0:.1f}s "
              f"(in medie {avg:.0f} keypoints/imagine)", flush=True)

        tr = [x for x in train if x["des"] is not None]
        for x in train:
            if x["des"] is None:
                print(f"[INFO] {m}: imaginea de train {x['name']} nu are "
                      f"keypoints -> exclusa din train")
        tr_labels = [x["label"] for x in tr]

        for mt in args.matchers:
            rng = random.Random(args.seed)
            log, y_true, y_pred = [], [], []
            t0 = time.time()
            for i, x in enumerate(test, 1):
                if i % 10 == 0 or i == len(test):
                    el = time.time() - t0
                    print(f"    {m} + {mt}: {i}/{len(test)} imagini de test, "
                          f"{el:.0f}s trecute, ~{el / i * (len(test) - i):.0f}s ramase",
                          flush=True)
                if x["des"] is None:
                    pred, how = rng.choice(labels), "fara keypoints (aleator)"
                    log.append(f"{x['name']}: fara keypoints -> eticheta aleatoare '{pred}'")
                    best_name, best = "-", 0
                else:
                    counts = [len(ku.match(x["des"], t["des"], m, mt)) for t in tr]
                    pred, how = classify(counts, tr_labels, x["name"], rng, log)
                    j = int(np.argmax(counts))
                    best_name, best = tr[j]["name"], counts[j]
                    if mt == args.vis_matcher:
                        d = os.path.join(args.out, "potriviri", m)
                        os.makedirs(d, exist_ok=True)
                        fname = os.path.basename(x["name"]).rsplit(".", 1)[0]
                        save_match_vis(x, tr[j], m, mt, pred,
                                       os.path.join(d, f"{x['label']}_{fname}.jpg"))
                y_true.append(x["label"]); y_pred.append(pred)
                per_image.append({"metoda": m, "matcher": mt, "test": x["name"],
                                  "real": x["label"], "prezis": pred, "mod": how,
                                  "cel_mai_bun_train": best_name,
                                  "max_potriviri": best})

            acc = np.mean(np.array(y_true) == np.array(y_pred))
            C = confusion_matrix(y_true, y_pred, labels)
            print(f"\n--- {m} + {mt}: acuratete = {acc * 100:.2f}% "
                  f"({sum(a == b for a, b in zip(y_true, y_pred))}/{len(y_true)}), "
                  f"{time.time() - t0:.1f}s")
            print_confusion(C, labels)
            for line in log:
                print("   ", line)
            save_confusion_png(C, labels, f"{m} + {mt}: acc {acc * 100:.1f}%",
                               os.path.join(args.out, f"confuzie_{m}_{mt}.png"))
            summary.append({"metoda": m, "matcher": mt,
                            "acuratete": round(acc * 100, 2),
                            "paritati": sum("PARITATE" in l for l in log)})

    print("\n================ REZUMAT ================")
    print(f"{'metoda':<12}" + "".join(f"{mt:>12}" for mt in args.matchers))
    for m in methods:
        row = f"{m:<12}"
        for mt in args.matchers:
            r = next(s for s in summary if s["metoda"] == m and s["matcher"] == mt)
            row += f"{r['acuratete']:>11.2f}%"
        print(row)
    best = max(summary, key=lambda s: s["acuratete"])
    print(f"\nCea mai buna combinatie: {best['metoda']} + {best['matcher']} "
          f"({best['acuratete']:.2f}%)")

    for fname, rows in (("rezumat.csv", summary), ("per_imagine.csv", per_image)):
        with open(os.path.join(args.out, fname), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(f"Rezultatele sunt in folderul '{args.out}'.")


if __name__ == "__main__":
    main()
