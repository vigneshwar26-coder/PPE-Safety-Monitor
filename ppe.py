"""
ppe_detector.py
Core PPE detection engine with worker tracking and compliance scoring.
"""

import cv2
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO
from deep_sort_tracker import SimpleTracker

# ──────────────────────────────────────────────
# CLASS CONFIGURATION
# ──────────────────────────────────────────────
CLASS_CONFIG = {
    # class_name: { 'type': 'ppe'|'violation'|'person', 'pair': paired_class }
    'person':     {'type': 'person',    'color': (0, 255, 100)},
    'helmet':     {'type': 'ppe',       'color': (0, 255, 0),   'violation': 'no-helmet'},
    'no-helmet':  {'type': 'violation', 'color': (0, 0, 255),   'ppe': 'helmet'},
    'vest':       {'type': 'ppe',       'color': (0, 200, 255),  'violation': 'no-vest'},
    'no-vest':    {'type': 'violation', 'color': (0, 0, 255),    'ppe': 'vest'},
    'NO-vest':    {'type': 'violation', 'color': (0, 0, 255),    'ppe': 'vest'},
    'boots':      {'type': 'ppe',       'color': (50, 200, 50),  'violation': 'no-boot'},
    'no-boot':    {'type': 'violation', 'color': (0, 50, 255),   'ppe': 'boots'},
    'gloves':     {'type': 'ppe',       'color': (200, 200, 0),  'violation': 'NO-Gloves'},
    'NO-Gloves':  {'type': 'violation', 'color': (0, 50, 255),   'ppe': 'gloves'},
}

# PPE items that determine risk
PPE_ITEMS = ['helmet', 'vest', 'boots', 'gloves']
VIOLATION_MAP = {
    'helmet': 'no-helmet',
    'vest': ['no-vest', 'NO-vest'],
    'boots': 'no-boot',
    'gloves': 'NO-Gloves',
}
RISK_WEIGHTS = {
    'helmet': 0.40,   # Most critical
    'vest':   0.25,
    'boots':  0.20,
    'gloves': 0.15,
}

# Risk levels
RISK_LEVELS = {
    'HIGH':   {'min_score': 0,   'max_score': 50,  'color': (0, 0, 220),   'bg': '#C0392B'},
    'MEDIUM': {'min_score': 50,  'max_score': 75,  'color': (0, 140, 255), 'bg': '#E67E22'},
    'SAFE':   {'min_score': 75,  'max_score': 101, 'color': (0, 200, 80),  'bg': '#27AE60'},
}


def get_risk_level(score):
    for level, cfg in RISK_LEVELS.items():
        if cfg['min_score'] <= score < cfg['max_score']:
            return level
    return 'HIGH'


class WorkerState:
    """Tracks PPE compliance state for a single worker over time."""

    def __init__(self, worker_id):
        self.worker_id = worker_id
        self.display_id = f"Worker-{worker_id}"

        # Temporal smoothing: rolling window of observations
        self.ppe_history = {item: deque(maxlen=30) for item in PPE_ITEMS}
        self.bbox_history = deque(maxlen=5)
        self.last_seen_frame = 0

        # Current detection associations
        self.associated_detections = []

    def update_ppe(self, ppe_present: dict, frame_num: int):
        """Update PPE observations. ppe_present = {'helmet': True/False, ...}"""
        self.last_seen_frame = frame_num
        for item in PPE_ITEMS:
            if item in ppe_present:
                self.ppe_history[item].append(1 if ppe_present[item] else 0)

    def get_ppe_scores(self):
        """Get smoothed PPE compliance scores per item (0-100)."""
        scores = {}
        for item in PPE_ITEMS:
            hist = self.ppe_history[item]
            if len(hist) == 0:
                scores[item] = -1  # Unknown
            else:
                scores[item] = int(np.mean(hist) * 100)
        return scores

    def get_overall_score(self):
        """Weighted overall compliance score (0-100)."""
        scores = self.get_ppe_scores()
        total = 0.0
        weight_sum = 0.0
        for item, weight in RISK_WEIGHTS.items():
            s = scores.get(item, -1)
            if s >= 0:
                total += s * weight
                weight_sum += weight
        if weight_sum == 0:
            return 50  # Default unknown
        return int(total / weight_sum)

    def get_risk_level(self):
        return get_risk_level(self.get_overall_score())

    def get_missing_ppe(self):
        """Return list of PPE items that are missing."""
        scores = self.get_ppe_scores()
        missing = []
        for item in PPE_ITEMS:
            s = scores.get(item, -1)
            if s >= 0 and s < 50:
                missing.append(item)
        return missing

    def to_dict(self):
        ppe_scores = self.get_ppe_scores()
        overall = self.get_overall_score()
        missing = self.get_missing_ppe()
        risk = self.get_risk_level()
        return {
            'worker_id': self.worker_id,
            'display_id': self.display_id,
            'overall_score': overall,
            'risk_level': risk,
            'ppe_scores': ppe_scores,
            'missing_ppe': missing,
            'bbox': list(self.bbox_history[-1]) if self.bbox_history else None,
        }


class PPEDetector:
    """
    Main PPE detection + tracking engine.
    Input: video frame (numpy array)
    Output: annotated frame + worker states
    """

    def __init__(self, model_path, conf_thresh=0.35, iou_thresh=0.45,
                 tracker_max_age=40, tracker_min_hits=2):
        print(f'Loading YOLO model from: {model_path}')
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        # Get class names from model
        self.class_names = self.model.names  # {0: 'person', 1: 'helmet', ...}
        self.name_to_id = {v: k for k, v in self.class_names.items()}

        # Tracker
        self.tracker = SimpleTracker(
            max_age=tracker_max_age,
            min_hits=tracker_min_hits,
            iou_threshold=0.35
        )

        # Worker states
        self.workers = {}  # track_id -> WorkerState
        self.frame_count = 0

        # Assign proximity distance: how far a PPE detection can be from a person
        self.ppe_assign_margin = 0.15  # 15% of image size

        print(f'✅ PPE Detector ready | Classes: {list(self.class_names.values())}')

    def reset(self):
        """Reset tracker and worker states (for new video)."""
        self.tracker.reset()
        self.workers = {}
        self.frame_count = 0

    def _normalize_class_name(self, name):
        """Normalize class names to handle case/spelling variants."""
        name = name.strip()
        mapping = {
            'no_vest': 'no-vest',
            'no_helmet': 'no-helmet',
            'no_boot': 'no-boot',
            'no_gloves': 'NO-Gloves',
            'nohelmet': 'no-helmet',
            'novest': 'no-vest',
            'noboot': 'no-boot',
            'nogloves': 'NO-Gloves',
        }
        return mapping.get(name.lower(), name)

    def _boxes_overlap(self, box1, box2, margin=0.0):
        """Check if two boxes overlap (with optional margin)."""
        x1a, y1a, x2a, y2a = box1
        x1b, y1b, x2b, y2b = box2
        mw = (x2b - x1b) * margin
        mh = (y2b - y1b) * margin
        return not (x2a < x1b - mw or x1a > x2b + mw or
                    y2a < y1b - mh or y1a > y2b + mh)

    def _box_center(self, box):
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    def _assign_ppe_to_workers(self, person_tracks, all_detections, img_h, img_w):
        """
        Assign PPE/violation detections to the nearest worker.
        Uses expanded bounding box overlap.
        """
        # For each worker, collect what PPE is detected
        worker_ppe = {tid: {item: False for item in PPE_ITEMS}
                      for tid, _ in person_tracks}
        worker_violations = {tid: [] for tid, _ in person_tracks}

        if not person_tracks:
            return worker_ppe, worker_violations

        for det in all_detections:
            cls_name = self._normalize_class_name(det['class'])
            cfg = CLASS_CONFIG.get(cls_name)
            if cfg is None or cfg['type'] == 'person':
                continue

            det_box = det['bbox']
            best_tid = None
            best_overlap = -1

            for tid, p_box in person_tracks:
                # Expand person box slightly for PPE matching
                exp = [
                    p_box[0] - (p_box[2] - p_box[0]) * 0.1,
                    p_box[1] - (p_box[3] - p_box[1]) * 0.05,
                    p_box[2] + (p_box[2] - p_box[0]) * 0.1,
                    p_box[3] + (p_box[3] - p_box[1]) * 0.05,
                ]
                if self._boxes_overlap(det_box, exp):
                    # Score by center proximity
                    dc = self._box_center(det_box)
                    pc = self._box_center(p_box)
                    dist = ((dc[0]-pc[0])**2 + (dc[1]-pc[1])**2)**0.5
                    score = 1.0 / (1.0 + dist)
                    if score > best_overlap:
                        best_overlap = score
                        best_tid = tid

            if best_tid is None:
                # Assign to nearest worker by center distance
                dc = self._box_center(det_box)
                best_dist = float('inf')
                for tid, p_box in person_tracks:
                    pc = self._box_center(p_box)
                    d = ((dc[0]-pc[0])**2 + (dc[1]-pc[1])**2)**0.5
                    # Only assign if within reasonable range
                    person_h = p_box[3] - p_box[1]
                    if d < person_h * 1.5 and d < best_dist:
                        best_dist = d
                        best_tid = tid

            if best_tid is None:
                continue

            # Mark PPE or violation
            if cfg['type'] == 'ppe':
                # Find which PPE item this is
                for item in PPE_ITEMS:
                    if cls_name.lower() in item.lower() or item.lower() in cls_name.lower():
                        worker_ppe[best_tid][item] = True
                        break
                # Direct match
                if cls_name == 'helmet': worker_ppe[best_tid]['helmet'] = True
                elif cls_name == 'vest': worker_ppe[best_tid]['vest'] = True
                elif cls_name == 'boots': worker_ppe[best_tid]['boots'] = True
                elif cls_name == 'gloves': worker_ppe[best_tid]['gloves'] = True

            elif cfg['type'] == 'violation':
                if cls_name in ['no-helmet']: worker_ppe[best_tid]['helmet'] = False
                elif cls_name in ['no-vest', 'NO-vest']: worker_ppe[best_tid]['vest'] = False
                elif cls_name in ['no-boot']: worker_ppe[best_tid]['boots'] = False
                elif cls_name in ['NO-Gloves']: worker_ppe[best_tid]['gloves'] = False
                worker_violations[best_tid].append(cls_name)

        return worker_ppe, worker_violations

    def process_frame(self, frame):
        """
        Process a single frame.
        Returns: (annotated_frame, worker_states_dict, raw_detections)
        """
        self.frame_count += 1
        img_h, img_w = frame.shape[:2]

        # ── Run YOLO inference ──
        results = self.model.predict(
            source=frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            verbose=False,
            device='cuda' if self._has_gpu() else 'cpu',
        )[0]

        # ── Parse all detections ──
        all_detections = []
        person_dets = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.class_names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = [x1, y1, x2, y2]

            det = {
                'class': cls_name,
                'conf': conf,
                'bbox': bbox,
                'cls_id': cls_id,
            }
            all_detections.append(det)

            if cls_name == 'person':
                person_dets.append([x1, y1, x2, y2, conf])

        # ── Update tracker with person detections ──
        tracked = self.tracker.update(person_dets)
        person_tracks = []
        for t in tracked:
            x1, y1, x2, y2, tid = t
            tid = int(tid)
            person_tracks.append((tid, [x1, y1, x2, y2]))

            # Create worker state if new
            if tid not in self.workers:
                self.workers[tid] = WorkerState(tid)
            self.workers[tid].bbox_history.append([x1, y1, x2, y2])

        # ── Assign PPE to workers ──
        worker_ppe, worker_violations = self._assign_ppe_to_workers(
            person_tracks, all_detections, img_h, img_w
        )

        # ── Update worker states ──
        for tid, ppe_state in worker_ppe.items():
            if tid in self.workers:
                self.workers[tid].update_ppe(ppe_state, self.frame_count)

        # ── Draw annotated frame ──
        annotated = self._draw_frame(
            frame.copy(), person_tracks, all_detections,
            worker_violations, img_w, img_h
        )

        # Build worker summary
        worker_states = {
            tid: w.to_dict()
            for tid, w in self.workers.items()
            if abs(w.last_seen_frame - self.frame_count) <= 60
        }

        return annotated, worker_states, all_detections

    def _draw_frame(self, frame, person_tracks, all_detections, worker_violations,
                    img_w, img_h):
        """Draw all bounding boxes and labels on the frame."""

        # ── Draw PPE/violation boxes (non-person) ──
        for det in all_detections:
            cls_name = det['class']
            if cls_name == 'person':
                continue
            cfg = CLASS_CONFIG.get(self._normalize_class_name(cls_name))
            if cfg is None:
                color = (128, 128, 128)
            else:
                color = cfg['color']

            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            conf = det['conf']
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

            label = f"{cls_name} {conf:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (x1, y1-lh-4), (x1+lw+4, y1), color, -1)
            cv2.putText(frame, label, (x1+2, y1-2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

        # ── Draw person tracks with Worker IDs ──
        for tid, bbox in person_tracks:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            worker = self.workers.get(tid)

            if worker:
                risk = worker.get_risk_level()
                score = worker.get_overall_score()
                missing = worker.get_missing_ppe()
            else:
                risk = 'MEDIUM'
                score = 50
                missing = []

            # Color by risk
            if risk == 'HIGH':
                box_color = (30, 30, 220)
                text_color = (255, 255, 255)
            elif risk == 'MEDIUM':
                box_color = (30, 165, 255)
                text_color = (0, 0, 0)
            else:
                box_color = (50, 210, 80)
                text_color = (0, 0, 0)

            # Person bounding box (thicker)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

            # Corner accents
            corner_len = 15
            cv2.line(frame, (x1, y1), (x1+corner_len, y1), (255,255,255), 3)
            cv2.line(frame, (x1, y1), (x1, y1+corner_len), (255,255,255), 3)
            cv2.line(frame, (x2, y1), (x2-corner_len, y1), (255,255,255), 3)
            cv2.line(frame, (x2, y1), (x2, y1+corner_len), (255,255,255), 3)
            cv2.line(frame, (x1, y2), (x1+corner_len, y2), (255,255,255), 3)
            cv2.line(frame, (x1, y2), (x1, y2-corner_len), (255,255,255), 3)
            cv2.line(frame, (x2, y2), (x2-corner_len, y2), (255,255,255), 3)
            cv2.line(frame, (x2, y2), (x2, y2-corner_len), (255,255,255), 3)

            # Worker ID header
            header = f"Worker-{tid}"
            (hw, hh), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1-hh-20), (x1+hw+10, y1), box_color, -1)
            cv2.putText(frame, header, (x1+5, y1-5),
                       cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,255,255), 2)

            # Score + risk badge
            badge = f"{risk} {score}%"
            (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            badge_x = x1
            badge_y = y2 + bh + 8
            cv2.rectangle(frame, (badge_x, y2+2), (badge_x+bw+8, badge_y+4), box_color, -1)
            cv2.putText(frame, badge, (badge_x+4, badge_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

            # Missing PPE warning
            if missing:
                warn = f"Missing: {', '.join(missing)}"
                cv2.putText(frame, warn, (x1, badge_y+20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50, 50, 255), 1)

        return frame

    def _has_gpu(self):
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    def process_video(self, video_path, output_path=None, progress_callback=None):
        """
        Process entire video file.
        progress_callback(frame_num, total_frames) → optional
        Returns: (output_path, summary_stats)
        """
        self.reset()
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_results = []
        frame_num = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            annotated, worker_states, dets = self.process_frame(frame)

            if writer:
                writer.write(annotated)

            frame_results.append({
                'frame': frame_num,
                'workers': worker_states,
                'detections': len(dets),
            })

            if progress_callback:
                progress_callback(frame_num, total_frames)

        cap.release()
        if writer:
            writer.release()

        # Build final summary
        summary = self._build_summary()
        return output_path, summary

    def _build_summary(self):
        """Build final summary of all workers."""
        workers_summary = []
        for tid, w in self.workers.items():
            d = w.to_dict()
            workers_summary.append(d)

        # Sort by risk (HIGH first)
        risk_order = {'HIGH': 0, 'MEDIUM': 1, 'SAFE': 2}
        workers_summary.sort(key=lambda x: risk_order.get(x['risk_level'], 1))

        high_risk = [w for w in workers_summary if w['risk_level'] == 'HIGH']
        return {
            'total_workers': len(workers_summary),
            'high_risk_count': len(high_risk),
            'most_at_risk': workers_summary[0] if workers_summary else None,
            'workers': workers_summary,
        }
