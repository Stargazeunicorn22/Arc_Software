import cv2
import numpy as np


def detect_points(
    gray_frame: np.ndarray,
    max_corners: int = 40,
    quality_level: float = 0.01,
    min_distance: int = 15,
    block_size: int = 7,
    existing_points: np.ndarray | None = None,
    exclusion_radius: int = 12,
) -> np.ndarray:
    """Detect good feature points as an (N, 1, 2) float32 array.

    Optionally masks out areas around existing tracked points so newly
    detected points don't immediately stack on top of active ones.
    """
    mask = None
    if existing_points is not None and len(existing_points) > 0:
        mask = np.full(gray_frame.shape, 255, dtype=np.uint8)
        for pt in existing_points.reshape(-1, 2):
            x, y = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(mask, (x, y), exclusion_radius, 0, -1)

    corners = cv2.goodFeaturesToTrack(
        gray_frame,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        blockSize=block_size,
        mask=mask,
    )

    if corners is None:
        return np.empty((0, 1, 2), dtype=np.float32)

    return corners.astype(np.float32)


def filter_active_points(
    points: np.ndarray,
    status: np.ndarray,
    width: int,
    height: int,
    margin: int = 0,
) -> np.ndarray:
    """Keep only points with status == 1 that stay inside frame bounds."""
    if points is None or len(points) == 0:
        return np.empty((0, 1, 2), dtype=np.float32)

    pts = points.reshape(-1, 2)
    st = status.reshape(-1)

    in_bounds = (
        (pts[:, 0] >= margin)
        & (pts[:, 0] < width - margin)
        & (pts[:, 1] >= margin)
        & (pts[:, 1] < height - margin)
    )
    keep = (st == 1) & in_bounds
    return pts[keep].reshape(-1, 1, 2).astype(np.float32)


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Could not read initial frame.")

    old_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = old_gray.shape

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )

    target_points = 30
    min_points = 10

    # Initial automatic detection (no mouse click required)
    old_points = detect_points(old_gray, max_corners=target_points)
    refresh_flash_frames = 0

    cv2.namedWindow("Frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if len(old_points) > 0:
            new_points, status, _ = cv2.calcOpticalFlowPyrLK(
                old_gray, gray_frame, old_points, None, **lk_params
            )
            old_points = filter_active_points(new_points, status, width, height)

        # Replenish if active points drop below threshold (or hit 0)
        if len(old_points) < min_points:
            needed = target_points - len(old_points)
            fresh = detect_points(
                gray_frame,
                max_corners=needed,
                existing_points=old_points,
            )
            if len(fresh) > 0:
                if len(old_points) > 0:
                    old_points = np.vstack([old_points, fresh]).astype(np.float32)
                else:
                    old_points = fresh
                refresh_flash_frames = 12

        # Draw active points
        for pt in old_points.reshape(-1, 2):
            cv2.circle(frame, (int(round(pt[0])), int(round(pt[1]))), 4, (0, 255, 0), -1)

        status_text = f"Active pts: {len(old_points)} (min: {min_points})"
        cv2.putText(frame, status_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if refresh_flash_frames > 0:
            cv2.putText(frame, "REFRESHED", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            refresh_flash_frames -= 1

        cv2.imshow("Frame", frame)
        old_gray = gray_frame.copy()

        if (cv2.waitKey(1) & 0xFF) == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
