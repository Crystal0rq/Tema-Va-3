
import cv2
import numpy as np

ALL_METHODS = ["SIFT", "SURF", "ORB", "BRISK", "AKAZE", "KAZE",
               "HARRIS", "SHI_TOMASI", "FAST"]

BINARY_METHODS = {"ORB", "BRISK", "AKAZE"}

CORNER_METHODS = {"HARRIS", "SHI_TOMASI", "FAST"}

DEFAULT_PARAMS = {
    "SIFT":       {"contrastThreshold": 0.04},
    "SURF":       {"hessianThreshold": 400},
    "ORB":        {"nfeatures": 1000, "fastThreshold": 20},
    "BRISK":      {"thresh": 30},
    "AKAZE":      {"threshold": 0.001},
    "KAZE":       {"threshold": 0.001},
    "HARRIS":     {"blockSize": 2, "ksize": 3, "k": 0.04, "rel_thresh": 0.01},
    "SHI_TOMASI": {"maxCorners": 1000, "qualityLevel": 0.01, "minDistance": 5},
    "FAST":       {"threshold": 20},
}


def _relax(method, p):
    p = dict(p)
    if method == "SIFT":
        p["contrastThreshold"] /= 2
    elif method == "SURF":
        p["hessianThreshold"] /= 2
    elif method == "ORB":
        p["fastThreshold"] = max(1, p["fastThreshold"] // 2)
    elif method == "BRISK":
        p["thresh"] = max(1, p["thresh"] // 2)
    elif method in ("AKAZE", "KAZE"):
        p["threshold"] /= 2
    elif method == "HARRIS":
        p["rel_thresh"] /= 2
    elif method == "SHI_TOMASI":
        p["qualityLevel"] /= 2
    elif method == "FAST":
        p["threshold"] = max(1, p["threshold"] // 2)
    return p


def _factory(name):
    fn = getattr(cv2, name, None)
    if fn is None and hasattr(cv2, "xfeatures2d"):
        fn = getattr(cv2.xfeatures2d, name, None)
    return fn


_SIFT_EXTRACTOR = None


def _sift_extractor():
    global _SIFT_EXTRACTOR
    if _SIFT_EXTRACTOR is None:
        _SIFT_EXTRACTOR = _factory("SIFT_create")()
    return _SIFT_EXTRACTOR


def create_detector(method, p):
    names = {"SIFT": "SIFT_create", "SURF": "SURF_create", "ORB": "ORB_create",
             "BRISK": "BRISK_create", "AKAZE": "AKAZE_create",
             "KAZE": "KAZE_create", "FAST": "FastFeatureDetector_create"}
    fn = _factory(names[method])
    if fn is None:
        raise RuntimeError(f"{method} nu exista in aceasta versiune de OpenCV")
    try:
        if method == "SIFT":
            return fn(contrastThreshold=p["contrastThreshold"])
        if method == "SURF":
            return fn(hessianThreshold=p["hessianThreshold"])
        if method == "ORB":
            return fn(nfeatures=p["nfeatures"], fastThreshold=p["fastThreshold"])
        if method == "BRISK":
            return fn(thresh=p["thresh"])
        if method in ("AKAZE", "KAZE"):
            return fn(threshold=p["threshold"])
        if method == "FAST":
            return fn(threshold=p["threshold"])
    except cv2.error as e:
        raise RuntimeError(f"{method} nu poate fi folosit: {str(e).strip().splitlines()[-1]}")


def available_methods(methods=ALL_METHODS, verbose=True):
    ok = []
    test = np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8)
    for m in methods:
        try:
            _detect_once(m, test, DEFAULT_PARAMS[m])
            ok.append(m)
        except RuntimeError as e:
            if verbose:
                print(f"[INFO] {e} -> metoda e sarita.")
    return ok


def _detect_once(method, gray, p):
    if method == "HARRIS":
        R = cv2.cornerHarris(np.float32(gray), p["blockSize"], p["ksize"], p["k"])
        if R.max() <= 0:
            return [], None
        local_max = (R == cv2.dilate(R, None))
        mask = local_max & (R > p["rel_thresh"] * R.max())
        ys, xs = np.nonzero(mask)
        kps = [cv2.KeyPoint(float(x), float(y), 7, -1, float(R[y, x]))
               for x, y in zip(xs, ys)]
    elif method == "SHI_TOMASI":
        pts = cv2.goodFeaturesToTrack(gray, p["maxCorners"], p["qualityLevel"],
                                      p["minDistance"])
        kps = [] if pts is None else [cv2.KeyPoint(float(x), float(y), 7, -1, float(-i))
                                      for i, (x, y) in enumerate(pts.reshape(-1, 2))]
    elif method == "FAST":
        kps = list(create_detector("FAST", p).detect(gray, None))
    else:
        det = create_detector(method, p)
        kps, des = det.detectAndCompute(gray, None)
        return list(kps), des

    if not kps:
        return [], None
    kps, des = _sift_extractor().compute(gray, kps)
    return list(kps), des


def detect(method, gray, max_relax=6, verbose=True, name=""):
    p = DEFAULT_PARAMS[method]
    for attempt in range(max_relax + 1):
        kps, des = _detect_once(method, gray, p)
        if kps and des is not None and len(des) > 0:
            if attempt > 0 and verbose:
                print(f"[INFO] {method} {name}: keypoints gasite dupa "
                      f"{attempt} relaxari ale parametrilor {p}")
            return kps, des
        p = _relax(method, p)
    if verbose:
        print(f"[ATENTIE] {method} {name}: niciun keypoint, nici dupa "
              f"{max_relax} relaxari ale parametrilor.")
    return [], None


def keep_strongest(kps, des, n):
    if n <= 0 or len(kps) <= n:
        return kps, des
    idx = np.argsort([-k.response for k in kps])[:n]
    return [kps[i] for i in idx], des[idx]


def norm_for(method):
    return cv2.NORM_HAMMING if method in BINARY_METHODS else cv2.NORM_L2


MATCHERS = ["BF", "BF_KNN", "FLANN_KNN"]


def _ratio_test(knn, ratio):
    good = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    return good


def match(des1, des2, method, matcher="BF", ratio=0.75):
    if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
        return []
    norm = norm_for(method)

    if matcher == "BF":
        bf = cv2.BFMatcher(norm, crossCheck=True)
        return list(bf.match(des1, des2))

    if len(des2) < 2:          # kNN cu k=2 are nevoie de cel putin 2 puncte
        return []

    if matcher == "BF_KNN":
        bf = cv2.BFMatcher(norm)
        return _ratio_test(bf.knnMatch(des1, des2, k=2), ratio)

    if matcher == "FLANN_KNN":
        if norm == cv2.NORM_HAMMING:
            index_params = dict(algorithm=6, table_number=6, key_size=12,
                                multi_probe_level=1)
            d1, d2 = des1, des2
        else:
            index_params = dict(algorithm=1, trees=5)
            d1, d2 = np.float32(des1), np.float32(des2)
        flann = cv2.FlannBasedMatcher(index_params, dict(checks=50))
        return _ratio_test(flann.knnMatch(d1, d2, k=2), ratio)

    raise ValueError(f"Matcher necunoscut: {matcher}")


def count_correct(matches, kps1, kps2, M=None, tol=3.0):
    if not matches:
        return 0
    p1 = np.float32([kps1[m.queryIdx].pt for m in matches])
    p2 = np.float32([kps2[m.trainIdx].pt for m in matches])
    if M is not None:
        p1 = p1 @ M[:, :2].T + M[:, 2]
    return int(np.sum(np.linalg.norm(p1 - p2, axis=1) <= tol))


def grid_counts(kps, shape, n=8):
    h, w = shape[:2]
    G = np.zeros((n, n), dtype=int)
    for kp in kps:
        x, y = kp.pt
        r = min(int(y * n / h), n - 1)   # min(...) pentru punctele de pe margine
        c = min(int(x * n / w), n - 1)
        G[r, c] += 1
    return G


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)