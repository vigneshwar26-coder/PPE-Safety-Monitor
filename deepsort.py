"""
deep_sort_tracker.py
Lightweight DeepSORT-style tracker for PPE worker tracking.
No external deep_sort library required - uses IoU + Kalman filter.
"""

import numpy as np
from collections import defaultdict
import cv2


class KalmanBoxTracker:
    """Kalman filter tracker for a single bounding box."""
    count = 0

    def __init__(self, bbox):
        """Initialize with bbox [x1, y1, x2, y2]"""
        from filterpy.kalman import KalmanFilter
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1]
        ], dtype=np.float32)
        self.kf.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0]
        ], dtype=np.float32)
        self.kf.R[2:,2:] *= 10.
        self.kf.P[4:,4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01
        self.kf.x[:4] = self._convert_bbox_to_z(bbox)

        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.hits = 1
        self.no_losses = 0
        self.age = 0
        self.history = []

    def _convert_bbox_to_z(self, bbox):
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.
        y = bbox[1] + h / 2.
        s = w * h
        r = w / float(h) if h > 0 else 1.0
        return np.array([x, y, s, r]).reshape((4, 1))

    def _convert_x_to_bbox(self, x, score=None):
        w = np.sqrt(abs(x[2] * x[3]))
        h = x[2] / w if w > 0 else 0
        if score is None:
            return np.array([
                x[0] - w/2., x[1] - h/2.,
                x[0] + w/2., x[1] + h/2.
            ]).reshape((1, 4))
        else:
            return np.array([
                x[0] - w/2., x[1] - h/2.,
                x[0] + w/2., x[1] + h/2., score
            ]).reshape((1, 5))

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.no_losses > 0:
            self.hits = 0
        self.no_losses += 1
        self.history.append(self._convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def update(self, bbox):
        self.no_losses = 0
        self.hits += 1
        self.history = []
        self.kf.update(self._convert_bbox_to_z(bbox))

    def get_state(self):
        return self._convert_x_to_bbox(self.kf.x)


def iou_batch(bb_test, bb_gt):
    """Compute IoU between two sets of boxes."""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area_t = (bb_test[..., 2]-bb_test[..., 0]) * (bb_test[..., 3]-bb_test[..., 1])
    area_g = (bb_gt[..., 2]-bb_gt[..., 0]) * (bb_gt[..., 3]-bb_gt[..., 1])
    union = area_t + area_g - inter
    return inter / np.maximum(union, 1e-10)


def linear_assignment(cost_matrix):
    try:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))
    except ImportError:
        # Simple greedy fallback
        assignments = []
        used_rows, used_cols = set(), set()
        indices = np.argsort(cost_matrix.ravel())
        for idx in indices:
            r, c = divmod(idx, cost_matrix.shape[1])
            if r not in used_rows and c not in used_cols:
                assignments.append([r, c])
                used_rows.add(r)
                used_cols.add(c)
        return np.array(assignments) if assignments else np.empty((0, 2), dtype=int)


class SimpleTracker:
    """
    Simple IoU-based tracker (no external deep_sort required).
    Tracks persons and assigns stable Worker IDs.
    """

    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age        # frames to keep lost track
        self.min_hits = min_hits      # hits before track is confirmed
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self._next_id = 1
        self.active_tracks = {}  # track_id -> worker display info

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        self._next_id = 1
        self.active_tracks = {}
        try:
            from filterpy.kalman import KalmanFilter
            KalmanBoxTracker.count = 0
        except:
            pass

    def update(self, detections):
        """
        Update tracker with new detections.
        
        Args:
            detections: list of [x1, y1, x2, y2, conf] for PERSON class only
        
        Returns:
            list of [x1, y1, x2, y2, track_id]
        """
        self.frame_count += 1
        dets = np.array(detections) if len(detections) > 0 else np.empty((0, 5))

        # Try Kalman filter if available
        try:
            return self._update_kalman(dets)
        except Exception:
            return self._update_simple_iou(dets)

    def _update_simple_iou(self, dets):
        """Pure IoU matching without Kalman - works without filterpy."""
        if len(self.trackers) == 0:
            # Initialize trackers for all detections
            results = []
            for det in dets:
                tid = self._next_id
                self._next_id += 1
                self.trackers.append({
                    'id': tid,
                    'bbox': det[:4],
                    'age': 0,
                    'hits': 1,
                    'no_loss': 0
                })
                results.append(np.append(det[:4], tid))
            return results

        # Predict new locations (just keep same bbox)
        for t in self.trackers:
            t['age'] += 1
            t['no_loss'] += 1

        if len(dets) == 0:
            # Remove old trackers
            self.trackers = [t for t in self.trackers if t['no_loss'] <= self.max_age]
            return []

        # Compute IoU between dets and trackers
        tracker_boxes = np.array([t['bbox'] for t in self.trackers])
        det_boxes = dets[:, :4]
        iou_mat = iou_batch(det_boxes, tracker_boxes)

        # Hungarian matching
        matched_indices = linear_assignment(-iou_mat)

        unmatched_dets = set(range(len(dets)))
        matched = []
        for m in matched_indices:
            if iou_mat[m[0], m[1]] >= self.iou_threshold:
                matched.append(m)
                unmatched_dets.discard(m[0])

        # Update matched
        matched_tracker_ids = set()
        for m in matched:
            t = self.trackers[m[1]]
            t['bbox'] = dets[m[0], :4]
            t['no_loss'] = 0
            t['hits'] += 1
            matched_tracker_ids.add(m[1])

        # Create new trackers for unmatched dets
        for d in unmatched_dets:
            tid = self._next_id
            self._next_id += 1
            self.trackers.append({
                'id': tid,
                'bbox': dets[d, :4],
                'age': 0,
                'hits': 1,
                'no_loss': 0
            })

        # Remove dead trackers
        self.trackers = [t for t in self.trackers if t['no_loss'] <= self.max_age]

        # Return confirmed tracks
        results = []
        for t in self.trackers:
            if t['hits'] >= self.min_hits or self.frame_count <= self.min_hits:
                results.append(np.append(t['bbox'], t['id']))

        return results

    def _update_kalman(self, dets):
        """Kalman filter based tracking (requires filterpy)."""
        from filterpy.kalman import KalmanFilter

        # Predict existing trackers
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        for t_idx, t in enumerate(self.trackers):
            pos = t.predict()[0]
            trks[t_idx, :4] = pos[:4]
            if np.any(np.isnan(pos)):
                to_del.append(t_idx)
        for i in reversed(to_del):
            self.trackers.pop(i)
        trks = trks[:len(self.trackers)]

        if len(dets) == 0:
            self.trackers = [t for t in self.trackers if t.no_losses <= self.max_age]
            return []

        # Match detections to trackers
        if len(trks) > 0:
            iou_mat = iou_batch(dets[:, :4], trks[:, :4])
            matched_idx = linear_assignment(-iou_mat)
            unmatched_dets = set(range(len(dets)))
            matched = []
            for m in matched_idx:
                if iou_mat[m[0], m[1]] >= self.iou_threshold:
                    matched.append(m)
                    unmatched_dets.discard(m[0])
        else:
            unmatched_dets = set(range(len(dets)))
            matched = []

        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :4])

        # Create new trackers
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[d, :4]))

        # Remove dead trackers
        self.trackers = [t for t in self.trackers if t.no_losses <= self.max_age]

        # Return active tracks
        results = []
        for t in self.trackers:
            if t.hits >= self.min_hits or self.frame_count <= self.min_hits:
                d = t.get_state()[0]
                results.append(np.append(d[:4], t.id))

        return results
