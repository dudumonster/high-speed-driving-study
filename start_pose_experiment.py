#!/usr/bin/env python3
"""Serve the driving experiment and DMS head-pose estimator on loopback only.

The landmarks and head-pose geometry come from the supplied DMS-YOLOv8 project,
DMS-YOLOv8-main/dms_core/fatigue.py (see dms-model/LICENSE).
"""

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import asin, degrees, isfinite, radians, sin
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
import webbrowser
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "dms-model" / "shape_predictor_68_face_landmarks.dat"
VIDEO_DIR = ROOT / "视频"
EXCEL_FILE = ROOT / "数据" / "接管制动试次.xlsx"
SCENARIO_NAMES = {"brake": "前车急刹", "fog": "能见度突降", "workzone": "前方施工"}
TRIAL_ID_PATTERN = r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"
RESULT_LABELS = {"taken": "刹停未碰撞", "collision": "模拟碰撞", "aborted": "中止"}
EXCEL_COLUMNS = (
    ("trial_id", "试次编号"),
    ("participant", "参与者"),
    ("scenario_name", "工况"),
    ("status", "结果"),
    ("simulated_collision", "碰撞（1 是 / 0 否）"),
    ("planned_minutes", "设定沉浸时长 (min)"),
    ("immersion_ms", "实际沉浸时长 (ms)"),
    ("trigger_schedule", "时长选择方式"),
    ("audio_to_raise_ms", "语音至抬头 (ms)"),
    ("audio_to_brake_ms", "语音至刹车 (ms)"),
    ("reaction_ms", "工况提示至刹车 (ms)"),
    ("raise_to_takeover_ms", "抬头至刹车 (ms)"),
    ("start_to_takeover_ms", "试次开始至刹车 (ms)"),
    ("braking_distance_m", "累计主动制动距离 (m)"),
    ("brake_to_end_distance_m", "首次刹车至结束距离 (m)"),
    ("ego_deceleration_mps2", "本车设定减速度 (m/s²)"),
    ("target_deceleration_mps2", "前车减速度 (m/s²)"),
    ("cue_gap_m", "工况触发时净距 (m)"),
    ("brake_gap_m", "首次刹车时净距 (m)"),
    ("min_gap_m", "触发后最小净距 (m)"),
    ("final_gap_m", "结束时净距 (m)"),
    ("brake_start_speed_kph", "首次刹车时本车车速 (km/h)"),
    ("final_speed_kph", "结束时本车车速 (km/h)"),
    ("impact_relative_speed_kph", "撞击相对速度 (km/h)"),
    ("held_brake_ms", "累计按住刹车 (ms)"),
    ("brake_to_end_ms", "首次刹车至结束 (ms)"),
    ("trial_start_iso", "试次开始 (UTC)"),
    ("hazard_iso", "工况触发 (UTC)"),
    ("audio_onset_estimate_iso", "语音起始估计 (UTC)"),
    ("raise_estimate_iso", "抬头时刻 (UTC)"),
    ("takeover_input_iso", "首次刹车 (UTC)"),
    ("end_iso", "停车 / 碰撞 / 中止 (UTC)"),
    ("scenario_duration_ms", "工况触发至结束 (ms)"),
    ("audio_onset_clock", "语音计时来源"),
    ("pose_status", "头姿检测状态"),
    ("pose_calibration_forward_deg", "正视参考角 (°)"),
    ("pose_calibration_game_deg", "低头参考角 (°)"),
    ("pose_down_threshold_deg", "低头阈值 (°)"),
    ("pose_forward_tolerance_deg", "正视容许偏差 (°)"),
    ("pose_raise_delta_deg", "抬头最小变化量 (°)"),
    ("pose_event_baseline_deg", "提示前低头基线 (°)"),
    ("early_presses", "提前按键次数"),
    ("reason", "中止原因"),
    ("video_filename", "录像文件名"),
    ("braking_model", "制动模型版本"),
)
METHOD = "dms-dlib68-pnp-v1"
LANDMARK_IDS = (17, 21, 22, 26, 36, 39, 42, 45, 31, 35, 48, 54, 57, 8)
LANDMARK_3D = (
    (6.825897, 6.760612, 4.402142), (1.330353, 7.122144, 6.903745),
    (-1.330353, 7.122144, 6.903745), (-6.825897, 6.760612, 4.402142),
    (5.311432, 5.485328, 3.987654), (1.789930, 5.393625, 4.413414),
    (-1.789930, 5.393625, 4.413414), (-5.311432, 5.485328, 3.987654),
    (2.005628, 1.409845, 6.165652), (-2.005628, 1.409845, 6.165652),
    (2.774015, -2.080775, 5.048531), (-2.774015, -2.080775, 5.048531),
    (0, -3.116408, 6.097667), (0, -7.415691, 4.070434),
)
DISTORTION = (0.0708346336844071, 0.06914019373717535, 0, 0, -1.307346032)
NOSE_AXES_3D = ((0, 2.8, 6.2), (6, 2.8, 6.2), (0, 8.8, 6.2), (0, 2.8, 12.2))


class HeadPoseEstimator:
    def __init__(self):
        import cv2
        import dlib
        import numpy as np

        self.cv2 = cv2
        self.np = np
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(MODEL))
        self.object_points = np.array(LANDMARK_3D, dtype=np.float32)
        self.nose_axes = np.array(NOSE_AXES_3D, dtype=np.float32)
        self.distortion = np.array(DISTORTION, dtype=np.float32)

    def estimate(self, jpeg):
        cv2, np = self.cv2, self.np
        gray = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or max(gray.shape) > 1280:
            raise ValueError("Invalid camera frame")
        faces = self.detector(gray, 0)
        if len(faces) != 1:
            return {"quality": "no_face" if not faces else "multiple_faces"}
        shape = self.predictor(gray, faces[0])
        points = [(shape.part(i).x, shape.part(i).y) for i in LANDMARK_IDS]
        nose = shape.part(30)
        return self.pose(points, (nose.x, nose.y), *gray.shape[::-1])

    def pose(self, points, nose, width, height):
        cv2, np = self.cv2, self.np
        # Match the DMS intrinsics at 640×480. Scale the focal length with width.
        focal = 653.0839199346667 * width / 640
        camera = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]], dtype=np.float32)
        ok, rotation, translation = cv2.solvePnP(
            self.object_points, np.array(points, dtype=np.float32), camera, self.distortion, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or not np.isfinite(translation).all():
            return {"quality": "invalid_pose"}
        matrix, _ = cv2.Rodrigues(rotation)
        *_, euler = cv2.decomposeProjectionMatrix(cv2.hconcat((matrix, translation)))
        angles = [degrees(asin(sin(radians(float(v))))) for v in euler.ravel()]
        angles[2] *= -1  # DMS roll convention.
        if not all(isfinite(v) for v in angles):
            return {"quality": "invalid_pose"}
        pitch, yaw, roll = angles
        result = dict(quality="ok", pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)
        axes, _ = cv2.projectPoints(self.nose_axes, rotation, translation, camera, self.distortion)
        axes = axes.reshape(4, 2).astype(float)
        offsets = axes[1:] - axes[0]
        longest = np.linalg.norm(offsets, axis=1).max()
        if isfinite(longest) and longest > 0:
            scale = min(1.0, 0.22 * min(width, height) / longest)
            result["head_axes"] = [list(nose), *(nose + offsets * scale).round(1).tolist()]
        return result


def video_filename(trial_id, metadata):
    participant = re.sub(r"[^\w-]", "_", metadata["participant"]).strip("_")[:28] or "participant"
    started = datetime.fromisoformat(metadata["started_at"].replace("Z", "+00:00"))
    if started.tzinfo is None:
        raise ValueError("Missing timezone")
    stamp = started.astimezone().strftime("%Y%m%d_%H%M%S")
    scenario = SCENARIO_NAMES[metadata["scenario"]]
    minutes = metadata["planned_minutes"]
    if type(minutes) is not int or minutes not in (1, 5, 10, 20, 30):
        raise ValueError("Invalid planned minutes")
    duration_ms, hazard_ms = metadata["recording_ms"], metadata["scenario_ms"]
    if type(duration_ms) is not int or not 0 <= duration_ms <= 2_000_000:
        raise ValueError("Invalid duration")
    if hazard_ms is not None and (type(hazard_ms) is not int or not 0 <= hazard_ms <= duration_ms):
        raise ValueError("Invalid scenario duration")
    event_time = "未触发" if hazard_ms is None else f"工况{hazard_ms / 1000:.3f}s"
    return f"{participant}_{stamp}_{scenario}_{minutes}min_录像{duration_ms / 1000:.3f}s_{event_time}_{trial_id}.webm"


def write_trial_workbook(trial_id=None, record=None):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill

    headers = tuple(title for _, title in EXCEL_COLUMNS)
    if EXCEL_FILE.exists():
        if trial_id is None:
            return
        book = load_workbook(EXCEL_FILE)
        sheet = book["制动试次"]
        if tuple(cell.value for cell in sheet[1]) != headers:
            raise ValueError("Workbook columns changed")
    else:
        if trial_id and record is None:
            return
        book = Workbook()
        sheet = book.active
        sheet.title = "制动试次"
        sheet.freeze_panes = "D2"
        sheet.append(headers)
        for cell in sheet[1]:
            cell.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="23434A")
            sheet.column_dimensions[cell.column_letter].width = min(38, max(14, len(cell.value)*1.8+2))
        sheet.column_dimensions["A"].width = 39
    if trial_id:
        row = next((row[0].row for row in sheet.iter_rows(min_row=2,max_col=1)
                    if row[0].value == trial_id), None)
        if record is None:
            if row is None:
                return
            sheet.delete_rows(row)
        else:
            row = row or sheet.max_row+1
            for column, (key, _) in enumerate(EXCEL_COLUMNS, 1):
                value = record.get(key)
                if isinstance(value, float) and not isfinite(value):
                    raise ValueError("Non-finite trial data")
                if key == "status":
                    value = RESULT_LABELS[value]
                cell = sheet.cell(row, column)
                cell.value = value
                if isinstance(value, str):
                    cell.data_type = "s"
    sheet.auto_filter.ref = sheet.dimensions
    with NamedTemporaryFile(dir=EXCEL_FILE.parent, suffix=".xlsx", delete=False) as tmp:
        draft = Path(tmp.name)
    try:
        book.save(draft)
        draft.replace(EXCEL_FILE)
    finally:
        draft.unlink(missing_ok=True)


def make_handler(estimator, port):
    allowed_host = f"127.0.0.1:{port}"
    origin = "http://" + allowed_host
    lock = Lock()
    video_lock = Lock()
    excel_lock = Lock()
    pages = {
        "/": (ROOT / "高速驾驶沉浸实验.html", "text/html; charset=utf-8"),
        "/head-pose.js": (ROOT / "head-pose.js", "text/javascript; charset=utf-8"),
        "/pose-avatar.js": (ROOT / "pose-avatar.js", "text/javascript; charset=utf-8"),
        "/trial-video.js": (ROOT / "trial-video.js", "text/javascript; charset=utf-8"),
        "/braking.js": (ROOT / "braking.js", "text/javascript; charset=utf-8"),
    }
    for name in ("mountain-sky", "roadside-trees", "traffic-cars"):
        url = f"/scene-assets/{name}.webp"
        pages[url] = (ROOT / url[1:], "image/webp")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json(self, status, data):
            self.reply(status, "application/json", json.dumps(data, allow_nan=False).encode())

        def trusted(self):
            return self.headers.get("Host") == allowed_host and self.headers.get("Origin", origin) == origin

        def do_GET(self):
            if not self.trusted():
                self.send_error(403)
            elif self.path == "/api/pose/health":
                self.json(200, {"method": METHOD, "recording": VIDEO_DIR.is_dir()})
            elif self.path == "/participants.json":
                roster = ROOT / "数据" / "参与者名单.json"
                self.reply(200, "application/json", roster.read_bytes() if roster.is_file() else b"{}")
            elif self.path in pages:
                path, content_type = pages[self.path]
                self.reply(200, content_type, path.read_bytes())
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.trusted():
                self.send_error(403)
                return
            trial = re.fullmatch(rf"/api/trials/({TRIAL_ID_PATTERN})", self.path)
            if trial:
                self.receive_trial(trial[1])
                return
            pose_excel = re.fullmatch(rf"/api/trials/({TRIAL_ID_PATTERN})/pose-workbook", self.path)
            if pose_excel:
                self.receive_pose_workbook(pose_excel[1])
                return
            video = re.fullmatch(rf"/api/video/({TRIAL_ID_PATTERN})", self.path)
            if video:
                self.receive_video(video[1])
                return
            if self.path != "/api/pose/frame":
                self.send_error(404)
                return
            size = self.headers.get("Content-Length", "")
            if self.headers.get_content_type() != "image/jpeg" or not size.isdecimal() or not 0 < int(size) <= 400_000:
                self.json(400, {"quality": "invalid_frame"})
                return
            self.connection.settimeout(3)
            try:
                jpeg = self.rfile.read(int(size))
                with lock:
                    result = estimator.estimate(jpeg)
            except (TimeoutError, ValueError, estimator.cv2.error):
                self.json(422, {"quality": "invalid_frame"})
                return
            self.json(200, result)

        def do_DELETE(self):
            trial = re.fullmatch(rf"/api/trials/({TRIAL_ID_PATTERN})", self.path)
            if not trial:
                self.send_error(404)
                return
            self.receive_trial(trial[1])

        def receive_trial(self, trial_id):
            if not self.trusted() or self.headers.get("Origin") != origin:
                self.send_error(403)
                return
            record = None
            if self.command == "POST":
                size = self.headers.get("Content-Length", "")
                if self.headers.get_content_type() != "application/json" or not re.fullmatch(r"[0-9]{1,5}", size) or not 0 < int(size) <= 8192:
                    self.send_error(400)
                    return
                self.connection.settimeout(5)
                try:
                    record = json.loads(self.rfile.read(int(size)))
                    if not isinstance(record, dict) or record.get("trial_id") != trial_id or record.get("mode") != "formal":
                        raise ValueError("Invalid trial")
                except (ValueError, OSError):
                    self.send_error(400)
                    return
            try:
                with excel_lock:
                    write_trial_workbook(trial_id, record)
            except (OSError, BadZipFile):
                self.json(503, {"error": "excel_write_failed"})
                return
            except (ValueError, KeyError, TypeError):
                self.json(400, {"error": "invalid_trial_or_workbook"})
                return
            self.json(200, {"saved": record is not None})

        def receive_pose_workbook(self, trial_id):
            from trial_workbook import write_pose_workbook

            if self.headers.get("Origin") != origin:
                self.send_error(403)
                return
            size = self.headers.get("Content-Length", "")
            if (self.headers.get_content_type() != "application/json"
                    or not re.fullmatch(r"[0-9]{1,8}", size) or not 0 < int(size) <= 12 * 1024 * 1024):
                self.send_error(400)
                return
            self.connection.settimeout(10)
            try:
                body = self.rfile.read(int(size))
                if len(body) != int(size):
                    raise ValueError("Incomplete workbook data")
                payload = json.loads(body)
                record, frames = payload["record"], payload["frames"]
                if (record["trial_id"] != trial_id or record["mode"] != "formal"
                        or not isinstance(frames, list) or len(frames) > 40_000):
                    raise ValueError("Invalid pose data")
                video = record.get("video_filename")
                if video:
                    if (not re.fullmatch(r"[\w.-]+_" + trial_id + r"\.webm", video)
                            or not (VIDEO_DIR / video).is_file()):
                        raise ValueError("Invalid video filename")
                    filename = Path(video).with_suffix(".xlsx").name
                else:
                    filename = f"试次_{trial_id}.xlsx"
                values = {**record, "status": RESULT_LABELS[record["status"]]}
                write_pose_workbook(EXCEL_FILE.parent / "逐试次" / filename, values, frames, EXCEL_COLUMNS)
            except OSError:
                self.json(503, {"error": "pose_workbook_write_failed"})
                return
            except (ValueError, KeyError, TypeError, AttributeError):
                self.json(400, {"error": "invalid_pose_data"})
                return
            self.json(200, {"filename": filename})

        def receive_video(self, trial_id):
            if self.headers.get("Origin") != origin:
                self.send_error(403)
                return
            kind = self.headers.get_content_type()
            max_bytes = {"video/webm": 8 * 1024 * 1024, "application/json": 4096}.get(kind, 0)
            size = self.headers.get("Content-Length", "")
            if not size.isascii() or not size.isdecimal() or len(size) > 8 or not 0 < int(size) <= max_bytes:
                self.send_error(400)
                return
            self.connection.settimeout(10)
            part = VIDEO_DIR / f".{trial_id}.webm.part"
            try:
                body = self.rfile.read(int(size))
                if len(body) != int(size):
                    raise ValueError("Incomplete body")
                with video_lock:
                    if kind == "application/json":
                        name = video_filename(trial_id, json.loads(body))
                        target = VIDEO_DIR / name
                        if part.is_file() and not target.exists():
                            part.rename(target)
                        if not target.is_file():
                            self.json(409, {"error": "no_video"})
                            return
                        result = {"filename": name}
                    else:
                        offset = int(self.headers["X-Video-Offset"])
                        length = part.stat().st_size if part.exists() else 0
                        if 0 <= offset < length and offset + len(body) == length:
                            with part.open("rb") as saved:
                                saved.seek(offset)
                                if saved.read(len(body)) != body:
                                    raise ValueError("Mismatched retry")
                        elif offset == length:
                            with part.open("ab") as saved:
                                try:
                                    saved.write(body)
                                    saved.flush()
                                except OSError:
                                    saved.seek(length)
                                    saved.truncate()
                                    raise
                        else:
                            self.json(409, {"error": "invalid_offset"})
                            return
                        result = {"offset": offset + len(body)}
                self.json(200, result)
            except (ValueError, TypeError, KeyError, AttributeError):
                self.send_error(400)
            except OSError:
                self.json(503, {"error": "video_write_failed"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="启动高速驾驶实验与本地 DMS 头姿检测")
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        VIDEO_DIR.mkdir(exist_ok=True)
        EXCEL_FILE.parent.mkdir(exist_ok=True)
        write_trial_workbook()
    except ImportError:
        parser.exit(1, "缺少 Excel 依赖。请执行 conda env update -n l3-driving -f environment.yml。\n")
    except OSError as error:
        parser.exit(1, f"无法创建本地视频或 Excel 输出：{error}\n")
    try:
        estimator = HeadPoseEstimator()
    except ImportError as error:
        parser.exit(1, f"请用已安装 dlib、OpenCV 和 NumPy 的 DMS Python 环境启动。{error}\n")
    except RuntimeError as error:
        parser.exit(1, f"无法加载 dms-model 中的头姿模型。Windows 上可将实验文件夹放在纯英文路径后重试。{error}\n")
    address = f"http://127.0.0.1:{args.port}/"
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(estimator, args.port)) as server:
            print(f"高速驾驶头姿实验：{address}  用 Chrome 或 Edge 打开。按 Ctrl+C 结束。", flush=True)
            if not args.no_browser:
                webbrowser.open(address)
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
