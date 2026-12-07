"""Save the calibrated pose history for one formal driving trial."""

from collections import Counter, deque
from datetime import datetime
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


AXES = ("pitch", "yaw", "roll")
MAX_GAP_MS = 250
MOTION_DEG = 3
QUALITY_LABELS = {
    "ok": "有效", "no_face": "未检出人脸", "multiple_faces": "多张人脸",
    "invalid_pose": "姿态无效", "error": "检测连接中断",
}
POSTURES = ("接近看路", "低头", "过渡")
FRAME_HEADERS = (
    "采样序号", "试次时间 (ms)", "相对工况触发 (ms)", "跟踪质量",
    "原始俯仰 (°)", "原始偏航 (°)", "原始横滚 (°)",
    "滤波俯仰 (°)", "滤波偏航 (°)", "滤波横滚 (°)",
    "相对低头指数", "姿态", "角度变化趋势", "与上次采样间隔 (ms)", "时间来源", "检测用时 (ms)",
)
SECOND_HEADERS = (
    "秒区间起点 (s)", "区间终点 (s)", "采样数", "有效样本数",
    "俯仰中位数 (°)", "偏航中位数 (°)", "横滚中位数 (°)", "低头指数中位数",
    "主要姿态", "看路样本数", "低头样本数", "过渡样本数", "检测到的变化趋势", "事件",
)


def number(value):
    if type(value) in (int, float) and isfinite(value):
        return value
    return None


def trial_timeline(record):
    started = datetime.fromisoformat(record["trial_start_iso"].replace("Z", "+00:00"))
    ended = datetime.fromisoformat(record["end_iso"].replace("Z", "+00:00"))
    duration = round((ended - started).total_seconds() * 1000)
    if not 0 <= duration <= 2_000_000:
        raise ValueError("Invalid trial duration")
    events = [(0, "试次开始"), (duration, "试次结束")]
    for key, label in (
        ("immersion_ms", "工况触发"), ("audio_onset_from_start_ms", "语音起始（估计）"),
        ("raise_from_start_ms", "抬头（估计）"), ("forward_from_start_ms", "回到看路（估计）"),
        ("start_to_takeover_ms", "首次刹车"),
    ):
        value = number(record.get(key))
        if value is not None and 0 <= value <= duration + 1:
            events.append((value, label))
    return duration, sorted(events, key=lambda event: event[0])


def add_row(sheet, values):
    sheet.append(values)
    for column, value in enumerate(values, 1):
        if isinstance(value, str) and value.startswith("="):
            sheet.cell(sheet.max_row, column).data_type = "s"


def header(sheet, values):
    add_row(sheet, values)
    sheet.row_dimensions[sheet.max_row].height = 23
    for cell in sheet[sheet.max_row]:
        cell.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="23434A")


def table(sheet, headings, widths):
    header(sheet, headings)
    sheet.freeze_panes = "C2"
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width


def median_value(values):
    return round(median(values), 3) if values else None


def write_pose_workbook(path, record, frames, summary_columns):
    duration, events = trial_timeline(record)
    cue = number(record.get("immersion_ms"))
    forward = number(record.get("pose_calibration_forward_deg"))
    down = number(record.get("pose_calibration_game_deg"))
    span = down - forward if forward is not None and down is not None else 0
    sign = -1 if span < 0 else 1

    book = Workbook()
    meta = book.active
    meta.title = "试次与标定"
    by_second = book.create_sheet("逐秒头姿")
    raw = book.create_sheet("逐帧头姿")
    book.active = by_second
    table(raw, FRAME_HEADERS, (13, 18, 23, 20, 18, 18, 18, 18, 18, 18, 16, 18, 36, 26, 23, 19))
    table(by_second, SECOND_HEADERS, (19, 18, 13, 17, 21, 21, 21, 22, 20, 17, 17, 17, 45, 52))

    groups = [[] for _ in range(int(max(stamp for stamp, _ in events) // 1000) + 1)]
    markers = [[] for _ in groups]
    for stamp, label in events:
        markers[int(stamp // 1000)].append(f"{label} {stamp / 1000:.3f}s")

    angles_window = deque(maxlen=3)
    recent = deque()
    last = None
    valid_count = 0
    for index, frame in enumerate(frames, 1):
        stamp = number(frame["ms"])
        if stamp is None or stamp < 0 or stamp > duration + 1 or (last is not None and stamp < last):
            raise ValueError("Invalid frame timestamp")
        gap = None if last is None else round(stamp - last, 2)
        last = stamp
        angles = tuple(number(frame.get(axis)) for axis in AXES)
        quality = frame.get("quality")
        valid = quality == "ok" and None not in angles
        if not valid or gap is None or gap > MAX_GAP_MS:
            angles_window.clear()
            recent.clear()

        filtered = (None, None, None)
        depth = None
        posture = "无有效头姿"
        motion = []
        if valid:
            valid_count += 1
            angles_window.append(angles)
            if len(angles_window) == 3:
                filtered = tuple(median_value(values) for values in zip(*angles_window))
                while recent and stamp - recent[0][0] > MAX_GAP_MS:
                    recent.popleft()
                if recent and stamp - recent[0][0] >= 100:
                    pitch_delta, yaw_delta, roll_delta = [a-b for a, b in zip(filtered, recent[0][1])]
                    if span and abs(pitch_delta) >= MOTION_DEG:
                        motion.append("向看路方向抬头" if pitch_delta * sign < 0 else "向低头方向移动")
                    if abs(yaw_delta) >= MOTION_DEG:
                        motion.append("转头")
                    if abs(roll_delta) >= MOTION_DEG:
                        motion.append("侧倾")
                recent.append((stamp, filtered))
            posture = "未标定"
            if span:
                pitch = filtered[0] if filtered[0] is not None else angles[0]
                depth = round((pitch-forward)/span, 3)
                signed_depth = (pitch-forward)*sign
                posture = "接近看路" if abs(signed_depth)<=.30*abs(span) else "低头" if signed_depth>=.55*abs(span) else "过渡"
        else:
            angles = (None, None, None)
            if quality == "ok":
                quality = "invalid_pose"

        add_row(raw, (index, stamp, None if cue is None else round(stamp-cue, 2),
                      QUALITY_LABELS.get(quality, "未知检测状态"), *angles, *filtered, depth, posture,
                      "、".join(motion) or None, gap, frame.get("clock"), number(frame.get("inference_ms"))))
        if int(stamp // 1000) >= len(groups):
            groups.append([])
            markers.append([])
        groups[int(stamp // 1000)].append((angles, depth, posture, motion))

    for second, samples in enumerate(groups):
        valid = [sample for sample in samples if sample[0][0] is not None]
        counts = Counter(sample[2] for sample in valid)
        motions = Counter(label for sample in valid for label in sample[3])
        if valid:
            dominant = max(counts, key=counts.get)
            if sum(count == counts[dominant] for count in counts.values()) > 1:
                dominant = "并列"
        else:
            dominant = "无有效头姿" if samples else "无采样"
        medians = [median_value([sample[0][axis] for sample in valid]) for axis in range(3)]
        depth = median_value([sample[1] for sample in valid if sample[1] is not None])
        add_row(by_second, (second, max(second, min(second+1, duration/1000)), len(samples), len(valid),
                            *medians, depth, dominant, *(counts[p] for p in POSTURES),
                            "、".join(f"{label} {count}帧" for label, count in motions.items()) or None,
                            "；".join(markers[second]) or None))

    for sheet in (by_second, raw):
        sheet.auto_filter.ref = sheet.dimensions

    for column, width in zip("ABCDEF", (31, 29, 19, 19, 20, 20)):
        meta.column_dimensions[column].width = width
    meta.freeze_panes = "B2"
    header(meta, ("试次", "数值"))
    add_row(meta, ("记录结束于试次后 (ms)", duration))
    add_row(meta, ("头姿采样数", len(frames)))
    add_row(meta, ("有效样本数", valid_count))
    for key, title in summary_columns:
        value = record.get(key)
        add_row(meta, (title, value))
        if isinstance(value, str) and len(value) > 29:
            meta.merge_cells(start_row=meta.max_row, start_column=2, end_row=meta.max_row, end_column=6)
    meta.append(())
    header(meta, ("标定姿态", "俯仰中位数 (°)", "偏航中位数 (°)", "横滚中位数 (°)", "采样数", "有效样本数"))
    for key, label, pitch in (("forward", "正视路面", forward), ("down", "低头玩手机", down)):
        ref = (record.get("pose_references") or {}).get(key) or {}
        add_row(meta, (label, pitch, *(number(ref.get(k)) for k in ("yaw", "roll", "samples", "valid"))))
    meta.append(())
    header(meta, ("事件", "试次起点后 (ms)"))
    for stamp, label in events:
        add_row(meta, (label, stamp))
    meta.append(())
    header(meta, ("读表说明",))
    for label, description in (
        ("时间与采样", "时间从试次开始算起。逐秒区间左闭右开，末段可能不足 1 秒；逐帧仅含实际送检的摄像头采样。"),
        ("三轴与缺测", "角度单位为度。未检出或采样中断时留空，不插值；旧试次未保存的标定分量保持空白。"),
        ("滤波与姿态", "连续三帧取中位数，缺测或间隔超过 250 ms 后重新起算。滤波不足三帧时用原始俯仰判断姿态。"),
        ("相对低头指数", "正视标定为 0，低头标定为 1。姿态按俯仰与正视的偏差判定，指数允许超出 0 至 1。"),
        ("逐秒汇总", "角度为有效原始角度的中位数。主要姿态按帧数统计。事件时间沿用试次时钟和已有抬头判定。"),
        ("角度变化趋势", "以 100–250 ms 内滤波角度变化达到 3° 为趋势，可同时出现；趋势可用于回看动作，未进行点头手势识别。"),
    ):
        add_row(meta, (label, description))
        meta.merge_cells(start_row=meta.max_row, start_column=2, end_row=meta.max_row, end_column=6)

    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as temp:
        draft = Path(temp.name)
    try:
        book.save(draft)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
