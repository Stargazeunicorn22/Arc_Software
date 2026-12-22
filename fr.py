import cv2
import numpy as np


def detect_points(
    gray_frame: np.ndarray,
    max_corners: int = 60,
    quality_level: float = 0.01,
    min_distance: int = 15,
    block_size: int = 7,
    existing_points: np.ndarray | None = None,
    exclusion_radius: int = 15,
    refine_subpix: bool = True,
) -> np.ndarray:
    """Detect good feature points as an (N, 1, 2) float32 array."""
    if max_corners <= 0:
        return np.empty((0, 1, 2), dtype=np.float32)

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

    if corners is None or len(corners) == 0:
        return np.empty((0, 1, 2), dtype=np.float32)

    corners = corners.astype(np.float32)

    if refine_subpix:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.03)
        corners = cv2.cornerSubPix(gray_frame, corners, (5, 5), (-1, -1), criteria)

    return corners


def detect_grid_points(
    gray_frame: np.ndarray,
    existing_points: np.ndarray | None = None,
    grid_rows: int = 3,
    grid_cols: int = 4,
    max_per_cell: int = 5,
    exclusion_radius: int = 15,
) -> np.ndarray:
    """Detect points per grid cell so background texture doesn't starve new objects."""
    h, w = gray_frame.shape
    cell_h, cell_w = h // grid_rows, w // grid_cols
    existing_xy = (
        existing_points.reshape(-1, 2)
        if existing_points is not None and len(existing_points) > 0
        else np.empty((0, 2), dtype=np.float32)
    )

    new_chunks = []

    for r in range(grid_rows):
        for c in range(grid_cols):
            y0, y1 = r * cell_h, (r + 1) * cell_h if r < grid_rows - 1 else h
            x0, x1 = c * cell_w, (c + 1) * cell_w if c < grid_cols - 1 else w

            # Count how many active points are already in this cell
            if len(existing_xy) > 0:
                in_cell = (
                    (existing_xy[:, 0] >= x0)
                    & (existing_xy[:, 0] < x1)
                    & (existing_xy[:, 1] >= y0)
                    & (existing_xy[:, 1] < y1)
                )
                cell_pts = existing_xy[in_cell]
            else:
                cell_pts = np.empty((0, 2), dtype=np.float32)

            needed = max_per_cell - len(cell_pts)
            if needed <= 0:
                continue

            roi = gray_frame[y0:y1, x0:x1]
            # Shift existing cell points into ROI local coordinates
            local_existing = (
                (cell_pts - np.array([x0, y0], dtype=np.float32)).reshape(-1, 1, 2)
                if len(cell_pts) > 0
                else None
            )

            pts = detect_points(
                roi,
                max_corners=needed,
                existing_points=local_existing,
                exclusion_radius=exclusion_radius,
            )

            if len(pts) > 0:
                pts[:, 0, 0] += x0
                pts[:, 0, 1] += y0
                new_chunks.append(pts)

    if not new_chunks:
        return np.empty((0, 1, 2), dtype=np.float32)

    return np.vstack(new_chunks).astype(np.float32)


def track_and_filter_points(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_points: np.ndarray,
    lk_params: dict,
    margin: int = 5,
    fb_error_thresh: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Track points using Lucas-Kanade with forward-backward consistency check."""
    if prev_points is None or len(prev_points) == 0:
        empty = np.empty((0, 1, 2), dtype=np.float32)
        return empty, empty

    height, width = curr_gray.shape

    curr_points, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, prev_points, None, **lk_params
    )
    back_points, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray, prev_gray, curr_points, None, **lk_params
    )

    p0 = prev_points.reshape(-1, 2)
    p1 = curr_points.reshape(-1, 2)
    p0_back = back_points.reshape(-1, 2)

    fb_error = np.linalg.norm(p0 - p0_back, axis=1)
    valid_status = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1)
    in_bounds = (
        (p1[:, 0] >= margin)
        & (p1[:, 0] < width - margin)
        & (p1[:, 1] >= margin)
        & (p1[:, 1] < height - margin)
    )

    keep = valid_status & in_bounds & (fb_error < fb_error_thresh)
    return (
        p0[keep].reshape(-1, 1, 2).astype(np.float32),
        p1[keep].reshape(-1, 1, 2).astype(np.float32),
    )


def update_points(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    points: np.ndarray,
    lk_params: dict,
    frame_idx: int,
    detect_interval: int = 10,
    min_points: int = 10,
    grid_rows: int = 3,
    grid_cols: int = 4,
    max_per_cell: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Track existing points and replenish both on low count AND periodically per grid cell."""
    prev_matched, curr_matched = track_and_filter_points(
        prev_gray, curr_gray, points, lk_params
    )

    refreshed = False
    all_active = curr_matched

    # Trigger detection if total drops too low OR on periodic interval (catches new objects!)
    should_detect = (len(all_active) < min_points) or (frame_idx % detect_interval == 0)

    if should_detect:
        fresh = detect_grid_points(
            curr_gray,
            existing_points=all_active,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            max_per_cell=max_per_cell,
        )
        if len(fresh) > 0:
            all_active = (
                np.vstack([all_active, fresh]).astype(np.float32)
                if len(all_active) > 0
                else fresh
            )
            refreshed = True

    return prev_matched, curr_matched, all_active, refreshed


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Could not read initial frame.")

    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    trail_mask = np.zeros_like(frame)

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )

    grid_rows, grid_cols, max_per_cell = 3, 4, 5
    target_points = grid_rows * grid_cols * max_per_cell  # 60 max across 12 zones
    min_points = 12
    detect_interval = 10  # Scan for new objects every 10 frames (~0.3s)

    active_points = detect_grid_points(
        prev_gray, grid_rows=grid_rows, grid_cols=grid_cols, max_per_cell=max_per_cell
    )
    refresh_banner_frames = 0
    frame_idx = 0

    cv2.namedWindow("Auto Multi-Point Tracking")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        prev_matched, curr_matched, active_points, refreshed = update_points(
            prev_gray,
            curr_gray,
            active_points,
            lk_params,
            frame_idx=frame_idx,
            detect_interval=detect_interval,
            min_points=min_points,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            max_per_cell=max_per_cell,
        )

        if refreshed:
            refresh_banner_frames = 10

        trail_mask = cv2.addWeighted(trail_mask, 0.88, np.zeros_like(trail_mask), 0, 0)

        for p_old, p_new in zip(
            prev_matched.reshape(-1, 2), curr_matched.reshape(-1, 2)
        ):
            x0, y0 = int(round(p_old[0])), int(round(p_old[1]))
            x1, y1 = int(round(p_new[0])), int(round(p_new[1]))
            cv2.line(trail_mask, (x0, y0), (x1, y1), (0, 200, 255), 2)

        output = cv2.add(frame, trail_mask)

        for pt in active_points.reshape(-1, 2):
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(output, (cx, cy), 4, (0, 255, 0), -1)

        cv2.putText(
            output,
            f"Active: {len(active_points)} / {target_points} (Min: {min_points})",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

        if refresh_banner_frames > 0:
            cv2.putText(
                output,
                "NEW POINTS ADDED",
                (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 200, 255),
                2,
            )
            refresh_banner_frames -= 1

        cv2.imshow("Auto Multi-Point Tracking", output)
        prev_gray = curr_gray

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord("r"):
            active_points = detect_grid_points(
                curr_gray,
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                max_per_cell=max_per_cell,
            )
            trail_mask = np.zeros_like(frame)
            refresh_banner_frames = 12

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
