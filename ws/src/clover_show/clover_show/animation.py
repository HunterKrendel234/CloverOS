"""Clever Show CSV animation parser and Clover frame preparation math."""

from __future__ import annotations

import copy
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Frame:
    number: int
    x: float
    y: float
    z: float
    yaw: float
    red: int
    green: int
    blue: int
    delay: float
    action: str = "fly"

    def pose_is_valid(self) -> bool:
        return all(math.isfinite(value) for value in (self.x, self.y, self.z)) and not math.isinf(self.yaw)

    def get_color(self) -> tuple[int, int, int]:
        return self.red, self.green, self.blue


def moving(first: Frame, second: Frame, delta: float = 0.01,
           x: bool = True, y: bool = True, z: bool = True) -> bool:
    return ((abs(first.x - second.x) > delta and x)
            or (abs(first.y - second.y) > delta and y)
            or (abs(first.z - second.z) > delta and z))


def _bool(config: Any, key: str, default: bool) -> bool:
    return bool(getattr(config, key, default))


class Animation:
    """Load the original 8-column CSV and derive takeoff/route/landing frames."""

    def __init__(self, filepath: str | Path, config: Any):
        self.filepath = Path(filepath)
        self.config = config
        self.id: str | None = None
        self.state = "Not loaded"
        self.original_frames: list[Frame] = []
        self.transformed_frames: list[Frame] = []
        self.output_frames: list[Frame] = []
        self.output_frames_takeoff: list[Frame] = []
        self.start_frame_index = 0
        self.start_time = 0.0
        self.output_frames_min_z = math.nan
        self.output_frames_takeoff_min_z = math.nan
        self.load()

    def load(self) -> None:
        self.original_frames = []
        self.transformed_frames = []
        self.output_frames = []
        self.output_frames_takeoff = []
        self.id = None
        delay = float(getattr(self.config, "animation_frame_delay", 0.1))
        try:
            with self.filepath.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = csv.reader(stream, delimiter=",", quotechar="|")
                first = next(rows, None)
                if first is None:
                    self.state = "Animation file is empty"
                    return
                if len(first) == 1:
                    self.id = first[0]
                elif len(first) == 2:
                    delay = float(first[1])
                else:
                    self.original_frames.append(self._parse_row(first, delay))
                for row in rows:
                    if not row or all(not item.strip() for item in row):
                        continue
                    if len(row) == 2:
                        delay = float(row[1])
                    else:
                        self.original_frames.append(self._parse_row(row, delay))
        except OSError as exc:
            self.state = f"File {self.filepath} can't be opened: {exc}"
            return
        except (csv.Error, ValueError, TypeError) as exc:
            self.state = f"Can't parse animation CSV: {exc}"
            return
        if not self.original_frames:
            self.state = "No frames loaded!"
            return
        if self.id is None:
            self.id = "No animation id"
        self.state = "OK"
        try:
            self._prepare()
        except (ValueError, TypeError, OverflowError) as exc:
            self.state = f"Can't prepare animation: {exc}"

    @staticmethod
    def _parse_row(row: list[str], delay: float) -> Frame:
        if len(row) != 8:
            raise ValueError(f"frame needs 8 columns, got {len(row)}")
        number, x, y, z, yaw, red, green, blue = row
        frame = Frame(int(number), float(x), float(y), float(z), float(yaw),
                      int(red), int(green), int(blue), float(delay))
        if not frame.pose_is_valid() or not math.isfinite(delay) or delay <= 0:
            raise ValueError(f"Invalid pose or delay at frame {number}")
        return frame

    def _prepare(self) -> None:
        yaw_mode = str(getattr(self.config, "animation_yaw", "nan"))
        for frame in self.original_frames:
            if yaw_mode != "animation":
                frame.yaw = math.radians(float(yaw_mode))
                if math.isinf(frame.yaw):
                    raise ValueError("Animation yaw must be finite or NaN")
        ratios = list(getattr(self.config, "animation_ratio", [1.0, 1.0, 1.0]))
        common = list(getattr(self.config, "animation_common_offset", [0.0, 0.0, 0.0]))
        private = list(getattr(self.config, "animation_private_offset", [0.0, 0.0, 0.0]))
        if not (len(ratios) == len(common) == len(private) == 3):
            self.state = "Animation ratio or offsets must contain three values"
            return
        offsets = [common[index] + private[index] for index in range(3)]
        self.transformed_frames = copy.deepcopy(self.original_frames)
        for frame in self.transformed_frames:
            frame.x = ratios[0] * frame.x + offsets[0]
            frame.y = ratios[1] * frame.y + offsets[1]
            frame.z = ratios[2] * frame.z + offsets[2]
            if not frame.pose_is_valid():
                raise ValueError(f"Invalid transformed pose at frame {frame.number}")

        # Clever Show detects motion in the CSV before scaling it into the flight frame.
        frames = self.original_frames
        count = len(frames)
        self.takeoff_index = 0
        for index in range(count - 1):
            if moving(frames[index], frames[index + 1]):
                self.takeoff_index = index + 1 if index > 0 else 0
                break
        else:
            self.takeoff_index = count

        self.route_index = self.takeoff_index
        index = self.takeoff_index
        while index < count - 1:
            current, following = frames[index], frames[index + 1]
            if moving(current, following, z=False) or following.z - current.z <= 0:
                break
            index += 1
        if index - self.route_index > 0:
            self.route_index = index + 1

        self.static_end_index = count - 1
        index = count - 1
        while index > 0:
            if moving(frames[index], frames[index - 1]):
                break
            index -= 1
        if self.static_end_index - index > 0:
            self.static_end_index = index

        self.land_index = self.static_end_index
        while index > 0:
            current, previous = frames[index], frames[index - 1]
            if moving(current, previous, z=False) or previous.z - current.z <= 0:
                break
            index -= 1
        if self.land_index - index > 0:
            self.land_index = index

        self.static_end_index = max(self.route_index, self.static_end_index)
        self.land_index = max(self.route_index, self.land_index)
        frames = self.transformed_frames
        takeoff_level = float(getattr(self.config, "animation_takeoff_level", 0.5))
        if frames[0].z < takeoff_level:
            for frame in frames[:self.takeoff_index]:
                frame.action = "stand"
        if frames[-1].z < takeoff_level:
            for frame in frames[self.static_end_index:]:
                frame.action = "stand"

        static_begin = _bool(self.config, "animation_output_static_begin", True)
        takeoff = _bool(self.config, "animation_output_takeoff", True)
        route = _bool(self.config, "animation_output_route", True)
        land = _bool(self.config, "animation_output_land", True)
        static_end = _bool(self.config, "animation_output_static_end", True)
        self.output_frames = []
        self.output_frames_takeoff = []
        if static_begin:
            self.output_frames += copy.deepcopy(frames[:self.takeoff_index])
            self.output_frames_takeoff += copy.deepcopy(frames[:self.takeoff_index])
        if takeoff:
            self.output_frames += copy.deepcopy(frames[self.takeoff_index:self.route_index])
            if self.takeoff_index < count and frames[self.takeoff_index].z >= takeoff_level:
                self.output_frames_takeoff += copy.deepcopy(frames[self.takeoff_index:self.route_index])
        if route:
            self.output_frames += copy.deepcopy(frames[self.route_index:self.land_index])
            self.output_frames_takeoff += copy.deepcopy(frames[self.route_index:self.land_index])
        if land:
            self.output_frames += copy.deepcopy(frames[self.land_index:self.static_end_index])
            self.output_frames_takeoff += copy.deepcopy(frames[self.land_index:self.static_end_index])
        if static_end:
            self.output_frames += copy.deepcopy(frames[self.static_end_index:])
            self.output_frames_takeoff += copy.deepcopy(frames[self.static_end_index:])

        self._mark_flight(self.output_frames, include_takeoff=False)
        self._mark_flight(self.output_frames_takeoff, include_takeoff=True)
        self.output_frames_min_z = min((frame.z for frame in self.output_frames), default=math.nan)
        self.output_frames_takeoff_min_z = min((frame.z for frame in self.output_frames_takeoff), default=math.nan)
        self.start_frame_index = 0
        while self.start_frame_index < len(self.output_frames) and self.output_frames[self.start_frame_index].action == "stand":
            self.start_frame_index += 1
        self.start_time = sum(frame.delay for frame in self.output_frames[:self.start_frame_index])

    def _mark_flight(self, frames: list[Frame], include_takeoff: bool) -> None:
        if not frames:
            return
        arm_time = float(getattr(self.config, "flight_arming_time", 0.5))
        takeoff_time = float(getattr(self.config, "flight_takeoff_time", 5.0))
        reach_time = float(getattr(self.config, "flight_reach_first_point_time", 5.0))
        land_delay = float(getattr(self.config, "flight_land_delay", 1.0))
        first_fly = next((i for i, frame in enumerate(frames) if frame.action == "fly"), None)
        if first_fly is not None:
            if include_takeoff:
                frames[first_fly].action = "reach"
                frames[first_fly].delay = reach_time
                takeoff_frame = copy.deepcopy(frames[first_fly])
                takeoff_frame.action = "takeoff"
                takeoff_frame.delay = takeoff_time
                frames.insert(first_fly, takeoff_frame)
            else:
                arm_frame = copy.deepcopy(frames[first_fly])
                arm_frame.action = "arm"
                arm_frame.delay = arm_time
                frames.insert(first_fly, arm_frame)
        for index in range(len(frames) - 1, -1, -1):
            if frames[index].action == "fly":
                land_frame = copy.deepcopy(frames[index])
                land_frame.delay = land_delay
                frames[index].action = "land"
                frames.insert(index, land_frame)
                break
        else:
            if first_fly is not None and include_takeoff:
                land_frame = copy.deepcopy(frames[first_fly + 1])
                land_frame.action = "land"
                frames.insert(first_fly + 2, land_frame)

    def get_output_frames(self, action: str) -> list[Frame]:
        if action == "fly":
            return self.output_frames
        if action == "takeoff":
            return self.output_frames_takeoff
        return []

    def get_start_frame(self, action: str) -> Frame | None:
        frames = self.get_output_frames(action)
        return next((frame for frame in frames if frame.action != "stand"), None)

    def get_start_action(self, current_height: float = 0.0, state: str = "STANDBY") -> str:
        if not self.output_frames:
            return "error: empty output frames"
        if _bool(self.config, "animation_check_ground", True) and not math.isfinite(current_height):
            return "error: bad copter height"
        configured = str(getattr(self.config, "animation_start_action", "auto"))
        if configured == "auto":
            configured = "takeoff" if self.output_frames[0].z > float(
                getattr(self.config, "animation_takeoff_level", 0.5)) else "fly"
        if configured not in ("takeoff", "fly"):
            return "error in [ANIMATION] start_action parameter"
        if _bool(self.config, "animation_check_ground", True):
            ground = getattr(self.config, "animation_ground_level", "current")
            try:
                ground_height = current_height if ground == "current" else float(ground)
            except (ValueError, TypeError):
                return "error in [ANIMATION] ground_level parameter"
            if not math.isfinite(ground_height):
                return "error in [ANIMATION] ground_level parameter"
            min_z = self.output_frames_min_z if configured == "fly" else self.output_frames_takeoff_min_z
            if state != "ACTIVE" and ground_height - 0.2 > min_z:
                return f"error: animation is lower than ground level for {ground_height - min_z:.2f}m"
        return configured
