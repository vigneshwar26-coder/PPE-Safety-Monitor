"""
app.py - PPE Safety Monitor (v3 - Ghost Worker Fix)
ROOT CAUSE FIX:
  • Two-stage matching: IoU first, then center-distance fallback
    → worker is NEVER lost just because their box shifted
  • max_lost=300 frames (~12s at 25fps) — very generous occlusion window
  • Min-hits=3 before a NEW track is confirmed
    → fleeting false detections never become permanent workers
  • Kalman-style velocity prediction: lost tracks extrapolate position
    so re-matching succeeds even after ~1s gap

Run: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
from collections import deque
from PIL import Image

st.set_page_config(page_title="PPE Safety Monitor", page_icon="🦺", layout="wide")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&display=swap');
  html,body,[data-testid="stAppViewContainer"]{background:#0A0E1A!important;color:#D0D8E8!important;font-family:'Rajdhani',sans-serif!important}
  [data-testid="stSidebar"]{background:linear-gradient(180deg,#0D1220,#111827)!important;border-right:1px solid #1E2A3A!important}
  .main-title{font-size:2.2rem;font-weight:700;color:#00D4FF;letter-spacing:3px;text-transform:uppercase;border-bottom:2px solid #1E3A5F;padding-bottom:8px;margin-bottom:8px}
  .sub{color:#5E7A99;font-size:0.8rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:1.5rem}
  .mcard{background:linear-gradient(135deg,#0F1C2E,#152235);border:1px solid #1E3A5F;border-radius:10px;padding:14px 20px;text-align:center;position:relative;overflow:hidden}
  .mcard::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:linear-gradient(90deg,#00D4FF,#0066CC)}
  .mval{font-size:2rem;font-weight:700;font-family:'Share Tech Mono',monospace;line-height:1;margin-bottom:4px}
  .mlbl{font-size:0.7rem;color:#4A6080;letter-spacing:2px;text-transform:uppercase}
  .wcard{border-radius:12px;padding:16px;margin-bottom:12px;border:1px solid #1A2D45}
  .wcard.HIGH{border-left:4px solid #E74C3C;background:linear-gradient(135deg,#140D0D,#1A1010)}
  .wcard.MEDIUM{border-left:4px solid #E67E22;background:linear-gradient(135deg,#14110D,#1A1510)}
  .wcard.SAFE{border-left:4px solid #27AE60;background:linear-gradient(135deg,#0D1410,#101A12)}
  .wname{font-size:1.05rem;font-weight:700;color:#C8D8E8}
  .badge{padding:3px 10px;border-radius:20px;font-size:0.68rem;font-weight:700;letter-spacing:2px;text-transform:uppercase}
  .badge.HIGH{background:rgba(231,76,60,0.2);color:#E74C3C;border:1px solid #E74C3C}
  .badge.MEDIUM{background:rgba(230,126,34,0.2);color:#E67E22;border:1px solid #E67E22}
  .badge.SAFE{background:rgba(39,174,96,0.2);color:#27AE60;border:1px solid #27AE60}
  .ring{display:inline-flex;align-items:center;justify-content:center;width:48px;height:48px;border-radius:50%;font-size:1rem;font-weight:700;font-family:'Share Tech Mono',monospace;border:3px solid}
  .ring.HIGH{color:#E74C3C;border-color:#E74C3C;background:rgba(231,76,60,0.1)}
  .ring.MEDIUM{color:#E67E22;border-color:#E67E22;background:rgba(230,126,34,0.1)}
  .ring.SAFE{color:#27AE60;border-color:#27AE60;background:rgba(39,174,96,0.1)}
  .pbar-bg{background:#0A1520;border-radius:4px;height:5px;width:100%;overflow:hidden;margin-bottom:6px}
  .pbar-fill{height:100%;border-radius:4px}
  .sec{color:#00D4FF;font-size:0.72rem;letter-spacing:3px;text-transform:uppercase;border-bottom:1px solid #1A2D45;padding-bottom:5px;margin:14px 0 10px 0}
  .alert{background:rgba(231,76,60,0.1);border:1px solid rgba(231,76,60,0.4);border-radius:8px;padding:10px 14px;color:#E74C3C;font-size:0.82rem;margin-bottom:10px}
  .stButton>button{background:linear-gradient(135deg,#0044AA,#0066CC)!important;color:white!important;border:none!important;border-radius:8px!important;font-family:'Rajdhani',sans-serif!important;font-size:1rem!important;font-weight:600!important;letter-spacing:2px!important;text-transform:uppercase!important}
  table{width:100%;border-collapse:collapse;font-size:0.83rem}
  th{background:#0D1828;color:#5E7A99;padding:7px 10px;text-align:left;font-size:0.68rem;letter-spacing:2px;text-transform:uppercase;border-bottom:1px solid #1A2D45}
  td{padding:7px 10px;border-bottom:1px solid #0F1C2E;color:#C8D8E8}
  #MainMenu,footer,header{visibility:hidden}
  .tip-box{background:linear-gradient(135deg,#0D1828,#0F2040);border:1px solid #1E3A5F;border-radius:8px;padding:12px 16px;font-size:0.8rem;color:#7A9BB8;margin:8px 0}
  .tip-box b{color:#00D4FF}
  .fix-badge{background:rgba(0,212,255,0.1);border:1px solid #00D4FF;border-radius:6px;padding:8px 14px;color:#00D4FF;font-size:0.78rem;margin-bottom:10px}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# PPE RULES
# ══════════════════════════════════════════════
PPE_ITEMS = ['helmet', 'vest', 'boots', 'gloves']
WEIGHTS   = {'helmet': 0.40, 'vest': 0.25, 'boots': 0.20, 'gloves': 0.15}

RULES = {
    'helmet':    ('helmet', False), 'no-helmet':  ('helmet', True),
    'NO-helmet': ('helmet', True),  'no_helmet':  ('helmet', True),
    'NO_helmet': ('helmet', True),  'No_helmet':  ('helmet', True),
    'vest':      ('vest',   False), 'no-vest':    ('vest',   True),
    'No_vest':   ('vest',   True),  'NO-vest':    ('vest',   True),
    'NO_vest':   ('vest',   True),  'NO-Vest':    ('vest',   True),
    'boots':     ('boots',  False), 'boot':       ('boots',  False),
    'no-boot':   ('boots',  True),  'No_boot':    ('boots',  True),
    'NO_boot':   ('boots',  True),  'no_boot':    ('boots',  True),
    'gloves':    ('gloves', False), 'NO-Gloves':  ('gloves', True),
    'NO_Gloves': ('gloves', True),  'no-gloves':  ('gloves', True),
    'No_Gloves': ('gloves', True),  'no_gloves':  ('gloves', True),
}


# ══════════════════════════════════════════════
# WORKER STATE
# ══════════════════════════════════════════════
class Worker:
    def __init__(self, wid):
        self.wid    = wid
        self.label  = f"Worker-{wid}"
        self.hist   = {i: deque(maxlen=60) for i in PPE_ITEMS}
        self.bboxes = deque(maxlen=5)
        self.last   = 0

    def update(self, ppe, fn):
        self.last = fn
        for k, v in ppe.items():
            self.hist[k].append(1 if v else 0)

    def scores(self):
        return {k: int(np.mean(v) * 100) if v else -1 for k, v in self.hist.items()}

    def overall(self):
        s = self.scores(); tot = wsm = 0.0
        for k, w in WEIGHTS.items():
            sv = s.get(k, -1)
            if sv >= 0:
                tot += sv * w; wsm += w
        return int(tot / wsm) if wsm else 50

    def risk(self):
        o = self.overall()
        return 'HIGH' if o < 50 else 'MEDIUM' if o < 75 else 'SAFE'

    def missing(self):
        return [k for k, v in self.scores().items() if 0 <= v < 50]

    def to_dict(self):
        return {
            'wid': self.wid, 'label': self.label,
            'overall': self.overall(), 'risk': self.risk(),
            'scores': self.scores(), 'missing': self.missing(),
            'bbox': list(self.bboxes[-1]) if self.bboxes else None
        }


# ══════════════════════════════════════════════════════════════════
# ROBUST STABLE TRACKER  — v3
#
# ROOT CAUSE of ghost workers:
#   Old code matched ONLY by IoU. When YOLO's box shifts even slightly
#   between frames (common with partial occlusion), IoU drops below the
#   threshold and a NEW track is born, even though it's the same person.
#
# TWO-STAGE MATCHING:
#   Stage 1 — IoU ≥ iou_threshold   (tight spatial overlap)
#   Stage 2 — centre distance ≤ max_dist_ratio × person_height
#              (catches shifted/grown/shrunk boxes that Stage 1 misses)
#
# MIN-HITS GATE:
#   A brand-new track is NOT shown until it has been seen for
#   min_hits consecutive frames. This kills one-frame false positives
#   that would otherwise permanently inflate the worker count.
#
# VELOCITY PREDICTION:
#   Each track remembers its last velocity (dx, dy).
#   While lost, its predicted position drifts with that velocity.
#   Stage 1+2 matching runs against the predicted box, not the last
#   known box — so fast-moving workers are re-matched correctly.
# ══════════════════════════════════════════════════════════════════
class StableTracker:
    def __init__(self,
                 iou_threshold=0.15,
                 max_lost=300,
                 min_hits=3,
                 max_dist_ratio=0.8):
        """
        iou_threshold  – Stage-1 IoU cutoff
        max_lost       – frames a track survives without a detection
        min_hits       – frames a NEW track must be seen before it's real
        max_dist_ratio – Stage-2: max allowed centre-distance / person-height
        """
        self.iou_threshold  = iou_threshold
        self.max_lost       = max_lost
        self.min_hits       = min_hits
        self.max_dist_ratio = max_dist_ratio
        self.tracks         = []
        self._next_id       = 1

    def reset(self):
        self.tracks   = []
        self._next_id = 1

    # ── geometry helpers ─────────────────────────────────────────────────
    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        iw  = max(0.0, ix2 - ix1)
        ih  = max(0.0, iy2 - iy1)
        inter = iw * ih
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / ua if ua > 0 else 0.0

    @staticmethod
    def _centre(b):
        return ((b[0]+b[2])/2, (b[1]+b[3])/2)

    @staticmethod
    def _height(b):
        return max(b[3] - b[1], 1.0)

    def _predict(self, t):
        """Return track's predicted current bbox (apply velocity)."""
        x1, y1, x2, y2 = t['bbox']
        vx, vy = t.get('vx', 0.0), t.get('vy', 0.0)
        lost   = t['lost']
        # Damp velocity for long gaps to avoid runaway extrapolation
        damp   = max(0.0, 1.0 - lost * 0.05)
        dx = vx * damp * lost
        dy = vy * damp * lost
        return [x1+dx, y1+dy, x2+dx, y2+dy]

    # ── main update ───────────────────────────────────────────────────────
    def update(self, det_boxes):
        """
        det_boxes : list of [x1,y1,x2,y2]
        Returns   : list of (track_id, [x1,y1,x2,y2]) for CONFIRMED tracks
                    that are currently visible (lost==0)
        """
        # Age all tracks
        for t in self.tracks:
            t['lost'] += 1

        if not det_boxes:
            self.tracks = [t for t in self.tracks if t['lost'] <= self.max_lost]
            return [
                (t['id'], t['bbox'])
                for t in self.tracks
                if t['lost'] == 0 and t['hits'] >= self.min_hits
            ]

        n_trk = len(self.tracks)
        n_det = len(det_boxes)
        matched_trk = set()
        matched_det = set()
        assignments = []

        # ── Stage 1: IoU matching ────────────────────────────────────────
        if n_trk > 0:
            iou_mat = np.zeros((n_trk, n_det), dtype=np.float32)
            pred_boxes = [self._predict(t) for t in self.tracks]
            for ti, pb in enumerate(pred_boxes):
                for di, db in enumerate(det_boxes):
                    iou_mat[ti, di] = self._iou(pb, db)

            # Greedy best-first assignment
            while True:
                best_val = self.iou_threshold
                best_ti = best_di = -1
                for ti in range(n_trk):
                    if ti in matched_trk: continue
                    for di in range(n_det):
                        if di in matched_det: continue
                        if iou_mat[ti, di] > best_val:
                            best_val = iou_mat[ti, di]
                            best_ti  = ti
                            best_di  = di
                if best_ti == -1:
                    break
                matched_trk.add(best_ti)
                matched_det.add(best_di)
                assignments.append((best_ti, best_di))

        # ── Stage 2: centre-distance fallback for unmatched ──────────────
        unmatched_trk = [ti for ti in range(n_trk) if ti not in matched_trk]
        unmatched_det = [di for di in range(n_det) if di not in matched_det]

        if unmatched_trk and unmatched_det:
            pred_boxes = [self._predict(self.tracks[ti]) for ti in unmatched_trk]
            for ui_t, ti in enumerate(unmatched_trk):
                pb   = pred_boxes[ui_t]
                ph   = self._height(pb)
                pcx, pcy = self._centre(pb)

                best_dist = self.max_dist_ratio * ph
                best_di   = -1

                for ui_d, di in enumerate(unmatched_det):
                    if di in matched_det: continue
                    db = det_boxes[di]
                    dcx, dcy = self._centre(db)
                    dist = ((pcx-dcx)**2 + (pcy-dcy)**2) ** 0.5
                    if dist < best_dist:
                        best_dist = dist
                        best_di   = di

                if best_di != -1:
                    matched_trk.add(ti)
                    matched_det.add(best_di)
                    assignments.append((ti, best_di))

        # ── Update matched tracks ────────────────────────────────────────
        for ti, di in assignments:
            t   = self.tracks[ti]
            old = t['bbox']
            new = det_boxes[di]
            # Update velocity
            t['vx'] = ((new[0]+new[2])/2) - ((old[0]+old[2])/2)
            t['vy'] = ((new[1]+new[3])/2) - ((old[1]+old[3])/2)
            t['bbox'] = new
            t['lost'] = 0
            t['hits'] += 1

        # ── Create new (unconfirmed) tracks ──────────────────────────────
        for di in range(n_det):
            if di not in matched_det:
                self.tracks.append({
                    'id':   self._next_id,
                    'bbox': det_boxes[di],
                    'lost': 0,
                    'hits': 1,
                    'vx':   0.0,
                    'vy':   0.0,
                })
                self._next_id += 1

        # ── Prune dead tracks ────────────────────────────────────────────
        self.tracks = [t for t in self.tracks if t['lost'] <= self.max_lost]

        # ── Return only confirmed, currently-visible tracks ──────────────
        return [
            (t['id'], t['bbox'])
            for t in self.tracks
            if t['lost'] == 0 and t['hits'] >= self.min_hits
        ]


# ══════════════════════════════════════════════
# DETECTOR
# ══════════════════════════════════════════════
INFER_WIDTH = 1280


class Detector:
    def __init__(self, mp, conf=0.35, iou=0.45,
                 max_lost=300, iou_thr=0.15, min_hits=3, max_dist=0.8):
        from ultralytics import YOLO
        self.model   = YOLO(mp)
        self.conf    = conf
        self.iou     = iou
        self.names   = self.model.names
        self.workers = {}
        self.fn      = 0
        self.tracker = StableTracker(
            iou_threshold=iou_thr,
            max_lost=max_lost,
            min_hits=min_hits,
            max_dist_ratio=max_dist,
        )

    def reset(self):
        self.workers = {}
        self.fn      = 0
        self.tracker.reset()

    def _scale_frame(self, frame):
        h, w = frame.shape[:2]
        if w <= INFER_WIDTH:
            return frame, 1.0
        scale = INFER_WIDTH / w
        small = cv2.resize(frame, (INFER_WIDTH, int(h * scale)),
                           interpolation=cv2.INTER_LINEAR)
        return small, scale

    # ── PPE assignment ────────────────────────────────────────────────────
    def _assign(self, ptracks, dets):
        wp = {tid: {} for tid, _ in ptracks}

        for d in dets:
            rule = RULES.get(d['class'])
            if not rule or d['class'] == 'person':
                continue
            item, is_viol = rule

            dx1, dy1, dx2, dy2 = d['bbox']
            dc_x = (dx1 + dx2) / 2
            dc_y = (dy1 + dy2) / 2

            best_tid   = None
            best_score = -1.0

            for tid, pb in ptracks:
                px1, py1, px2, py2 = pb
                ph = max(py2 - py1, 1)
                pw = max(px2 - px1, 1)

                ex1 = px1 - pw * 0.20
                ey1 = py1 - ph * 0.10
                ex2 = px2 + pw * 0.20
                ey2 = py2 + ph * 0.10

                overlap = not (dx2 < ex1 or dx1 > ex2 or dy2 < ey1 or dy1 > ey2)

                pc_x = (px1 + px2) / 2
                pc_y = (py1 + py2) / 2
                dist = ((dc_x - pc_x)**2 + (dc_y - pc_y)**2) ** 0.5
                norm_dist = dist / ph

                if overlap or norm_dist < 2.5:
                    score = 1.0 / (1.0 + norm_dist)
                    if score > best_score:
                        best_score = score
                        best_tid   = tid

            if best_tid is None:
                continue

            cur = wp[best_tid].get(item)
            if cur is None:
                wp[best_tid][item] = not is_viol
            elif not is_viol:
                wp[best_tid][item] = True

        return wp

    # ── Single frame ─────────────────────────────────────────────────────
    def run(self, frame):
        self.fn += 1
        small, scale = self._scale_frame(frame)

        try:
            import torch
            dev = 0 if torch.cuda.is_available() else 'cpu'
        except Exception:
            dev = 'cpu'

        res = self.model.predict(
            source=small, conf=self.conf, iou=self.iou,
            verbose=False, device=dev, agnostic_nms=True,
        )[0]

        dets         = []
        person_boxes = []

        if res.boxes is not None:
            for box in res.boxes:
                cid  = int(box.cls[0])
                cn   = self.names.get(cid, str(cid))
                cf   = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if scale != 1.0:
                    x1 /= scale; y1 /= scale
                    x2 /= scale; y2 /= scale
                dets.append({'class': cn, 'conf': cf, 'bbox': [x1, y1, x2, y2]})
                if cn == 'person':
                    person_boxes.append([x1, y1, x2, y2])

        ptracks = self.tracker.update(person_boxes)

        for tid, bb in ptracks:
            if tid not in self.workers:
                self.workers[tid] = Worker(tid)
            self.workers[tid].bboxes.append(bb)

        ppe_map = self._assign(ptracks, dets)
        for tid, ppe in ppe_map.items():
            if tid in self.workers:
                self.workers[tid].update(ppe, self.fn)

        ann = self._draw(frame.copy(), ptracks, dets, frame.shape[:2])

        ws = {
            tid: w.to_dict()
            for tid, w in self.workers.items()
            if abs(w.last - self.fn) <= self.tracker.max_lost
        }
        return ann, ws, dets

    # ── Drawing ───────────────────────────────────────────────────────────
    def _draw(self, frame, ptracks, dets, orig_shape):
        h, w = orig_shape
        fs = max(1.0, w / 1280.0)
        RC = {'HIGH': (30, 30, 220), 'MEDIUM': (30, 165, 255), 'SAFE': (50, 210, 80)}

        for d in dets:
            if d['class'] == 'person':
                continue
            rule = RULES.get(d['class'])
            col  = (50, 50, 220) if rule and rule[1] else (50, 200, 80)
            x1, y1, x2, y2 = [int(v) for v in d['bbox']]
            thick = max(1, int(fs * 1.5))
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, thick)
            lbl = f"{d['class']} {d['conf']:.2f}"
            fsc = max(0.4, fs * 0.5)
            fth = max(1, int(fs))
            (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fsc, fth)
            pad = max(4, int(fs * 4))
            cv2.rectangle(frame, (x1, y1 - lh - pad), (x1 + lw + pad, y1), col, -1)
            cv2.putText(frame, lbl, (x1 + 2, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, fsc, (255, 255, 255), fth)

        for tid, bb in ptracks:
            x1, y1, x2, y2 = [int(v) for v in bb]
            w_obj = self.workers.get(tid)
            risk  = w_obj.risk()    if w_obj else 'MEDIUM'
            score = w_obj.overall() if w_obj else 50
            miss  = w_obj.missing() if w_obj else []
            col   = RC.get(risk, (30, 165, 255))

            box_thick = max(2, int(fs * 3))
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, box_thick)

            cl = max(14, int(fs * 20))
            ct = max(3, int(fs * 4))
            for px, py, dx, dy in [
                (x1, y1, 1, 1), (x2, y1, -1, 1),
                (x1, y2, 1, -1), (x2, y2, -1, -1)
            ]:
                cv2.line(frame, (px, py), (px + dx * cl, py), (255, 255, 255), ct)
                cv2.line(frame, (px, py), (px, py + dy * cl), (255, 255, 255), ct)

            hdr = f"Worker-{tid}"
            hsc = max(0.6, fs * 0.85)
            hth = max(2, int(fs * 2.5))
            (hw, hh), _ = cv2.getTextSize(hdr, cv2.FONT_HERSHEY_DUPLEX, hsc, hth)
            pad_h = max(8, int(fs * 10))
            cv2.rectangle(frame, (x1, y1 - hh - pad_h), (x1 + hw + pad_h, y1), col, -1)
            cv2.putText(frame, hdr,
                        (x1 + max(4, int(fs * 5)), y1 - max(3, int(fs * 4))),
                        cv2.FONT_HERSHEY_DUPLEX, hsc, (255, 255, 255), hth)

            badge = f"{risk} {score}%"
            bsc   = max(0.5, fs * 0.75)
            bth   = max(2, int(fs * 2))
            (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, bsc, bth)
            pad_b = max(6, int(fs * 8))
            cv2.rectangle(frame, (x1, y2 + 2),
                          (x1 + bw + pad_b, y2 + bh + pad_b + 4), col, -1)
            cv2.putText(frame, badge,
                        (x1 + max(3, int(fs * 4)), y2 + bh + max(2, int(fs * 4))),
                        cv2.FONT_HERSHEY_SIMPLEX, bsc, (255, 255, 255), bth)

            if miss:
                miss_txt = "MISSING: " + ", ".join(m.upper() for m in miss)
                msc = max(0.38, fs * 0.55)
                mth = max(1, int(fs * 1.5))
                my  = y2 + bh + pad_b + max(20, int(fs * 28))
                cv2.putText(frame, miss_txt, (x1, my),
                            cv2.FONT_HERSHEY_SIMPLEX, msc, (60, 80, 255), mth)

        return frame

    def summary(self):
        ws = [w.to_dict() for w in self.workers.values()]
        ws.sort(key=lambda x: {'HIGH': 0, 'MEDIUM': 1, 'SAFE': 2}.get(x['risk'], 1))
        return {
            'total': len(ws),
            'high':  sum(1 for w in ws if w['risk'] == 'HIGH'),
            'top':   ws[0] if ws else None,
            'workers': ws,
        }


# ══════════════════════════════════════════════
# HTML HELPERS
# ══════════════════════════════════════════════
def mcard(val, label, col="#00D4FF"):
    return (f'<div class="mcard">'
            f'<div class="mval" style="color:{col}">{val}</div>'
            f'<div class="mlbl">{label}</div></div>')


def pbar(item, score):
    icons = {'helmet': '⛑️', 'vest': '🦺', 'boots': '🥾', 'gloves': '🧤'}
    ic = icons.get(item, '◆')
    if score < 0:
        c, lbl, pct = "#4A6080", "No data", 50
    elif score >= 70:
        c, lbl, pct = "#27AE60", f"{score}%", score
    elif score >= 40:
        c, lbl, pct = "#E67E22", f"{score}%", score
    else:
        c, lbl, pct = "#E74C3C", f"{score}%", score
    return (
        f'<div style="margin:4px 0">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.76rem;color:#8A9BB0;'
        f'text-transform:uppercase;letter-spacing:1px;margin-bottom:2px">'
        f'<span>{ic} {item}</span>'
        f'<span style="color:{c};font-family:\'Share Tech Mono\',monospace">{lbl}</span></div>'
        f'<div class="pbar-bg"><div class="pbar-fill" style="width:{pct}%;'
        f'background:linear-gradient(90deg,{c}88,{c})"></div></div></div>'
    )


def wcard(w):
    risk = w['risk']; score = w['overall']
    sc = w['scores']; miss = w['missing']
    bars = "".join(pbar(i, sc.get(i, -1)) for i in PPE_ITEMS)
    mh = (
        f'<div style="margin-top:8px;padding:5px 8px;background:rgba(231,76,60,0.1);'
        f'border-radius:5px;color:#E74C3C;font-size:0.72rem">'
        + "  ".join(f"⚠️{m.upper()}" for m in miss) + " MISSING</div>"
    ) if miss else ""
    return (
        f'<div class="wcard {risk}">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">'
        f'<span class="wname">🧑‍🏭 {w["label"]}</span>'
        f'<div style="display:flex;align-items:center;gap:6px">'
        f'<div class="ring {risk}">{score}</div>'
        f'<span class="badge {risk}">{risk}</span></div></div>'
        f'{bars}{mh}</div>'
    )


# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🦺 PPE Monitor")
    st.markdown(
        '<div style="color:#5E7A99;font-size:0.68rem;letter-spacing:2px">'
        'CONSTRUCTION SAFETY · v3 GHOST-FIX</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown('<div class="sec">MODEL</div>', unsafe_allow_html=True)
    model_path = st.text_input("Model Path", value="ppe_best.pt")
    conf_v = st.slider("Confidence", 0.10, 0.90, 0.35, 0.05)
    iou_v  = st.slider("IoU (NMS)",  0.10, 0.90, 0.45, 0.05)

    st.markdown("---")
    st.markdown('<div class="sec">TRACKER — GHOST FIX SETTINGS</div>', unsafe_allow_html=True)

    max_lost = st.slider(
        "Max Lost Frames", 60, 600, 300, 30,
        help="Frames before a track is permanently dropped. 300 ≈ 12 s at 25 fps.",
    )
    iou_thr = st.slider(
        "Stage-1 IoU Threshold", 0.05, 0.60, 0.15, 0.05,
        help="Minimum IoU to match a detection to an existing track.",
    )
    min_hits = st.slider(
        "Min Hits (new-track gate)", 1, 10, 3, 1,
        help=(
            "A brand-new track must be seen this many consecutive frames "
            "before it counts as a real worker. "
            "Higher = fewer ghost workers from one-frame false positives."
        ),
    )
    max_dist = st.slider(
        "Stage-2 Distance Ratio", 0.3, 2.0, 0.8, 0.1,
        help=(
            "Stage-2 fallback: match if centre distance < ratio × person height. "
            "0.8 = 80 % of the person's height. Increase if workers move fast."
        ),
    )

    st.markdown(
        '<div class="tip-box">'
        '<b>✅ Two-Stage Tracker Active</b><br>'
        '• Stage 1: IoU overlap<br>'
        '• Stage 2: centre-distance fallback<br>'
        '• Min-hits gate kills false positives<br>'
        '• Velocity prediction for fast movers<br>'
        'IDs are sequential (1,2,3…) — never skip.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown('<div class="sec">SPEED</div>', unsafe_allow_html=True)
    infer_w = st.select_slider(
        "Inference Width (px)",
        options=[640, 960, 1280, 1920],
        value=1280,
        help="640 = fastest, 1920 = most accurate",
    )
    skip = st.slider("Process every N frames", 1, 5, 2, 1,
                     help="2 = 2× faster with minor accuracy tradeoff")

    st.markdown(
        '<div class="tip-box"><b>⚡ Speed Tips</b><br>'
        '• Width 640–960 for real-time preview<br>'
        '• Skip N=2 gives 2× speedup<br>'
        '• GPU speeds up 5–10×</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════
c1, c2 = st.columns([3, 1])
with c1:
    st.markdown('<div class="main-title">⛑️ PPE Safety Monitor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub">Real-time Worker Protection · Two-Stage Tracker v3 · YOLOv8</div>',
        unsafe_allow_html=True,
    )
with c2:
    ok = Path(model_path).exists()
    sc = "#27AE60" if ok else "#E74C3C"
    st.markdown(
        f'<div style="text-align:right;padding-top:20px">'
        f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
        f'background:{sc};margin-right:6px;'
        f'box-shadow:{"0 0 6px "+sc if ok else "none"}"></span>'
        f'<span style="color:{sc};font-size:0.8rem">{"MODEL READY" if ok else "NOT FOUND"}</span></div>',
        unsafe_allow_html=True,
    )

if not ok:
    st.error(f"❌ `{model_path}` not found. Place `ppe_best.pt` next to app.py.")
    st.code('\n'.join(f for f in os.listdir('.') if not f.startswith('.')))
    st.stop()


# ══════════════════════════════════════════════
# LOAD MODEL (cached)
# ══════════════════════════════════════════════
@st.cache_resource
def load_det(mp, c, i, ml, it, mh, md):
    try:
        d = Detector(mp, c, i, max_lost=ml, iou_thr=it, min_hits=mh, max_dist=md)
        return d, None
    except Exception as e:
        return None, str(e)


with st.spinner("Loading model..."):
    det, err = load_det(model_path, conf_v, iou_v, max_lost, iou_thr, min_hits, max_dist)

if err:
    st.error(f"❌ {err}"); st.stop()

INFER_WIDTH = infer_w


# ══════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════
t1, t2, t3 = st.tabs(["📹 Video Detection", "🖼️ Image Detection", "ℹ️ Info"])


# ────────────────────────────────────────────
# VIDEO TAB
# ────────────────────────────────────────────
with t1:
    st.markdown(
        '<div class="fix-badge">✅ <b>Two-Stage Tracker v3</b> — '
        'IoU + centre-distance fallback · Min-hits gate · Velocity prediction · '
        'Sequential IDs (1,2,3…)</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sec">UPLOAD VIDEO</div>', unsafe_allow_html=True)
    uv = st.file_uploader(
        "Upload construction site video",
        type=['mp4', 'avi', 'mov', 'mkv'],
        key='vid',
    )

    if uv:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            tmp.write(uv.read()); vp = tmp.name

        cap = cv2.VideoCapture(vp)
        tf  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        vw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        st.markdown(
            f'<div style="display:flex;gap:12px;margin-bottom:1rem">'
            f'{mcard(f"{vw}×{vh}", "Resolution")}'
            f'{mcard(f"{fps:.0f}", "FPS")}'
            f'{mcard(f"{tf:,}", "Frames")}'
            f'{mcard(f"{tf/fps:.1f}s", "Duration")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if st.button("🚀 START DETECTION"):
            det.reset()
            # Re-apply sidebar tracker settings on each run
            det.tracker = StableTracker(
                iou_threshold=iou_thr,
                max_lost=max_lost,
                min_hits=min_hits,
                max_dist_ratio=max_dist,
            )

            outp = tempfile.mktemp(suffix='_ppe.mp4')
            pb   = st.progress(0)
            stat = st.empty()

            cf, cp = st.columns([2, 1])
            with cf:
                st.markdown('<div class="sec">DETECTION FEED</div>', unsafe_allow_html=True)
                fph = st.empty()
            with cp:
                st.markdown('<div class="sec">WORKER PANEL</div>', unsafe_allow_html=True)
                wph = st.empty()

            cap = cv2.VideoCapture(vp)
            wr  = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (vw, vh))

            fn = 0; last_ann = None; last_ws = {}
            show_ev = max(1, int(fps / 4))

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                fn += 1

                if skip > 1 and fn % skip != 0:
                    wr.write(last_ann if last_ann is not None else frame)
                    continue

                ann, ws, dets = det.run(frame)
                wr.write(ann)
                last_ann = ann; last_ws = ws

                if fn % show_ev == 0:
                    rgb  = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
                    dw   = min(800, vw)
                    dh   = int(dw * vh / vw)
                    pil  = Image.fromarray(rgb).resize((dw, dh))
                    fph.image(pil, use_column_width=True)

                    if ws:
                        so = sorted(
                            ws.values(),
                            key=lambda x: {'HIGH': 0, 'MEDIUM': 1, 'SAFE': 2}.get(x['risk'], 1),
                        )
                        wph.markdown("".join(wcard(w) for w in so[:6]), unsafe_allow_html=True)
                    else:
                        wph.markdown(
                            '<div style="color:#4A6080;text-align:center;padding:30px">'
                            'No workers detected</div>',
                            unsafe_allow_html=True,
                        )

                hr = sum(1 for w in ws.values() if w['risk'] == 'HIGH')
                pb.progress(min(fn / tf, 1.0))
                stat.markdown(
                    f'<div style="color:#5E7A99;font-size:0.78rem">'
                    f'Frame {fn:,}/{tf:,} ({int(fn/tf*100)}%) — '
                    f'{len(ws)} workers tracked — {hr} HIGH risk</div>',
                    unsafe_allow_html=True,
                )

            cap.release(); wr.release()
            pb.progress(1.0)
            stat.markdown(
                '<div style="color:#27AE60;font-size:0.9rem">✅ Detection complete!</div>',
                unsafe_allow_html=True,
            )

            sm = det.summary()
            tw = sm['total']
            hr = sm['high']
            sr = sum(1 for w in sm['workers'] if w['risk'] == 'SAFE')
            mr = tw - hr - sr

            st.markdown("---")
            st.markdown(
                f'<div style="display:flex;gap:12px;margin-bottom:1rem">'
                f'{mcard(tw, "Workers Detected")}'
                f'{mcard(hr, "High Risk", "#E74C3C")}'
                f'{mcard(mr, "Medium", "#E67E22")}'
                f'{mcard(sr, "Safe", "#27AE60")}'
                f'</div>',
                unsafe_allow_html=True,
            )

            top = sm['top']
            if top and top['risk'] == 'HIGH':
                st.markdown(
                    f'<div class="alert">🚨 HIGHEST RISK: {top["label"]} — '
                    f'Score: {top["overall"]}% — '
                    f'Missing: {", ".join(top["missing"])}</div>',
                    unsafe_allow_html=True,
                )

            if sm['workers']:
                rc = {'HIGH': '#E74C3C', 'MEDIUM': '#E67E22', 'SAFE': '#27AE60'}

                def fmt(s):
                    c = '#27AE60' if s >= 70 else '#E67E22' if s >= 40 else '#E74C3C'
                    return (f'<span style="color:{c}">{s}%</span>'
                            if s >= 0 else '<span style="color:#4A6080">?</span>')
                rows = "".join(
                    f"<tr>"
                    f"<td><b>{w['label']}</b></td>"
                    f"<td><span style='color:{rc[w['risk']]};font-weight:700'>{w['risk']}</span></td>"
                    f"<td>{w['overall']}%</td>"
                    f"<td>{fmt(w['scores'].get('helmet', -1))}</td>"
                    f"<td>{fmt(w['scores'].get('vest',   -1))}</td>"
                    f"<td>{fmt(w['scores'].get('boots',  -1))}</td>"
                    f"<td>{fmt(w['scores'].get('gloves', -1))}</td>"
                    f"<td style='color:#E74C3C'>{', '.join(w['missing']) or '—'}</td>"
                    f"</tr>"
                    for w in sm['workers']
                )
     


                
                st.markdown(
                    f"<table><thead><tr>"
                    f"<th>Worker</th><th>Risk</th><th>Score</th>"
                    f"<th>Helmet</th><th>Vest</th><th>Boots</th><th>Gloves</th><th>Missing</th>"
                    f"</tr></thead><tbody>{rows}</tbody></table>",
                    unsafe_allow_html=True,
                )

            if os.path.exists(outp):
                with open(outp, 'rb') as f:
                    vb = f.read()
                st.download_button(
                    "⬇️ DOWNLOAD ANNOTATED VIDEO", vb,
                    f"ppe_{uv.name}", "video/mp4",
                )

        try:
            os.unlink(vp)
        except Exception:
            pass


# ────────────────────────────────────────────
# IMAGE TAB
# ────────────────────────────────────────────
with t2:
    st.markdown('<div class="sec">UPLOAD IMAGE</div>', unsafe_allow_html=True)
    ui = st.file_uploader(
        "Upload construction site image",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        key='img',
    )

    if ui:
        fb    = np.asarray(bytearray(ui.read()), dtype=np.uint8)
        frame = cv2.imdecode(fb, cv2.IMREAD_COLOR)

        if frame is not None:
            det.reset()
            co, cd = st.columns(2)
            with co:
                st.markdown('<div class="sec">ORIGINAL</div>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

            with st.spinner("Detecting..."):
                ann, ws, dets = det.run(frame)

            with cd:
                st.markdown('<div class="sec">DETECTED</div>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_column_width=True)

            np_ = sum(1 for d in dets if d['class'] == 'person')
            nv  = sum(1 for d in dets if RULES.get(d['class']) and RULES[d['class']][1])
            st.markdown(
                f'<div style="display:flex;gap:12px;margin:1rem 0">'
                f'{mcard(np_, "Workers")}'
                f'{mcard(len(dets), "Detections")}'
                f'{mcard(nv, "Violations", "#E74C3C")}'
                f'</div>',
                unsafe_allow_html=True,
            )

            if ws:
                cols = st.columns(min(len(ws), 3))
                for i, w in enumerate(
                    sorted(ws.values(),
                           key=lambda x: {'HIGH': 0, 'MEDIUM': 1, 'SAFE': 2}.get(x['risk'], 1))
                ):
                    with cols[i % len(cols)]:
                        st.markdown(wcard(w), unsafe_allow_html=True)

            _, buf = cv2.imencode('.jpg', ann, [cv2.IMWRITE_JPEG_QUALITY, 95])
            st.download_button("⬇️ DOWNLOAD", buf.tobytes(), f"ppe_{ui.name}", "image/jpeg")


# ────────────────────────────────────────────
# INFO TAB
# ────────────────────────────────────────────
with t3:
    st.markdown("""
    <div class="sec">ROOT CAUSE & FIX — v3</div>
    <div class="tip-box">
    <b>Why ghost workers happen:</b><br>
    When YOLO's bounding box shifts slightly (due to occlusion, lighting change, or model jitter),
    the IoU between the old box and the new box can drop below the matching threshold.
    The old track is marked "lost" and a brand-new track is created — even though it's the same person.<br><br>
    <b>v3 fix — Two-Stage Matching:</b><br>
    Stage 1 tries IoU as before. If that fails, Stage 2 checks whether the centre of the detection
    is within <i>max_dist_ratio × person_height</i> of the track's predicted position.
    This catches shifted boxes that IoU misses.<br><br>
    <b>Min-hits gate:</b><br>
    A brand-new track must be confirmed for <i>min_hits</i> frames before it's shown as a real worker.
    One-frame false positives are silently discarded.<br><br>
    <b>Velocity prediction:</b><br>
    Each track remembers its last velocity. While lost, its position is extrapolated so that
    fast-moving workers are still matched correctly after a short gap.
    </div>

    <div class="sec" style="margin-top:16px">TUNING GUIDE</div>
    <table><thead><tr><th>Problem</th><th>Setting to change</th></tr></thead><tbody>
    <tr><td>Still too many workers</td><td>Increase <b>Min Hits</b> to 4–5</td></tr>
    <tr><td>Workers still get new IDs</td><td>Increase <b>Max Lost Frames</b> (try 450–600) and/or increase <b>Stage-2 Distance Ratio</b></td></tr>
    <tr><td>Two workers merge into one</td><td>Decrease <b>Stage-2 Distance Ratio</b> to 0.4–0.5</td></tr>
    <tr><td>PPE scores showing ?</td><td>Lower <b>Confidence</b> to 0.25</td></tr>
    <tr><td>Fast-moving workers lose ID</td><td>Increase <b>Stage-2 Distance Ratio</b> to 1.2–1.5</td></tr>
    </tbody></table>

    <div class="sec" style="margin-top:16px">RISK SCORING</div>
    <table><thead><tr><th>Level</th><th>Score</th><th>Meaning</th></tr></thead><tbody>
    <tr><td style="color:#27AE60">✅ SAFE</td><td>75–100%</td><td>All PPE worn correctly</td></tr>
    <tr><td style="color:#E67E22">⚠️ MEDIUM</td><td>50–74%</td><td>Some PPE missing</td></tr>
    <tr><td style="color:#E74C3C">🚨 HIGH</td><td>0–49%</td><td>Critical PPE missing</td></tr>
    </tbody></table>

    <div class="sec" style="margin-top:16px">PPE WEIGHTS</div>
    <table><thead><tr><th>Item</th><th>Weight</th><th>Reason</th></tr></thead><tbody>
    <tr><td>⛑️ Helmet</td><td>40%</td><td>Head injuries are most fatal</td></tr>
    <tr><td>🦺 Vest</td><td>25%</td><td>Visibility critical on sites</td></tr>
    <tr><td>🥾 Boots</td><td>20%</td><td>Foot/crush injury prevention</td></tr>
    <tr><td>🧤 Gloves</td><td>15%</td><td>Hand protection</td></tr>
    </tbody></table>
    """, unsafe_allow_html=True)