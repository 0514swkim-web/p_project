"""팀 /hand/state v0.1.1 다리(team_bridge) 시나리오 테스트 (30 FPS, 가짜 손)."""
import numpy as np

from src.gesture.state_machine import ControlOutput, Gripper, Mode
from src.gesture.synthetic import make_hand
from src.gesture.team_bridge import (
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    HANDEDNESS_LEFT,
    HANDEDNESS_RIGHT,
    MODE_HEIGHT,
    MODE_HOLD,
    MODE_IDLE,
    MODE_MOVE,
    TeamGestureBridge,
    to_mirrored,
    to_team_mode,
)

DT = 1 / 30
ASPECT = 4 / 3


def team_hand(gesture, side="Right"):
    """팀 노드가 넘기는 모양: 반전 안 한 영상 좌표 + 실제 손 라벨."""
    mirrored = make_hand(gesture, handedness=side, aspect=ASPECT, rng=np.random.default_rng(0))
    pts = mirrored.copy()
    pts[:, 0] = 1.0 - pts[:, 0]
    return pts, HANDEDNESS_RIGHT if side == "Right" else HANDEDNESS_LEFT


class Sim:
    def __init__(self):
        self.b = TeamGestureBridge(ASPECT)
        self.t = 0.0
        self.activations = 0

    def run(self, gesture, seconds, side="Right", jumped=False):
        r = None
        for _ in range(round(seconds / DT)):
            if gesture is None:
                r = self.b.update(self.t, None, 0, jumped)
            else:
                lm, h = team_hand(gesture, side)
                r = self.b.update(self.t, lm, h, jumped)
            self.activations += r.activated
            self.t += DT
        return r


def test_mode_mapping():
    assert to_team_mode(ControlOutput(Mode.IDLE, True, 0.0, Gripper.UNKNOWN)) == MODE_IDLE
    assert to_team_mode(ControlOutput(Mode.PAUSED, True, 0.0, Gripper.OPEN)) == MODE_IDLE
    assert to_team_mode(ControlOutput(Mode.PLANAR, False, 0.0, Gripper.OPEN)) == MODE_MOVE
    assert to_team_mode(ControlOutput(Mode.PLANAR, True, 0.0, Gripper.OPEN)) == MODE_HOLD
    assert to_team_mode(ControlOutput(Mode.HEIGHT, False, 0.1, Gripper.OPEN)) == MODE_HEIGHT


def test_unmirror_round_trip():
    lm, h = team_hand("call", "Left")
    pts, side = to_mirrored(lm, h)
    assert side == "Left"
    assert np.allclose(pts, make_hand("call", handedness="Left", aspect=ASPECT, rng=np.random.default_rng(0)))


def test_gestures_recognized_from_team_coordinates():
    b = TeamGestureBridge(ASPECT)
    for side in ("Right", "Left"):
        for g in ("palm", "fist", "peace", "call"):
            lm, h = team_hand(g, side)
            assert b.update(0.0, lm, h).gesture == g, (side, g)


def test_clutch_activates_and_signals_arm():
    s = Sim()
    assert s.run("palm", 1.0).mode == MODE_IDLE
    r = s.run("call", 0.6)
    assert s.activations == 1
    assert r.mode == MODE_HOLD  # 클러치를 아직 쥐고 있으면 위치 고정
    assert s.run("palm", 0.5).mode == MODE_MOVE
    assert s.run("peace", 0.5).mode == MODE_HEIGHT


def test_gripper_needs_five_frames_and_starts_open():
    s = Sim()
    s.run("call", 0.6)
    assert s.run("palm", 0.3).gripper == GRIPPER_OPEN
    s.run("fist", 4 * DT)
    assert s.b.machine.gripper != Gripper.CLOSED  # 4프레임으로는 안 바뀜
    assert s.run("fist", 2 * DT).gripper == GRIPPER_CLOSE


def test_hand_lost_goes_idle_immediately_and_needs_clutch():
    s = Sim()
    s.run("call", 0.6)
    s.run("palm", 0.5)
    assert s.run(None, DT).mode == MODE_IDLE  # 한 프레임만 놓쳐도 IDLE (팀 재개 보호 규칙)
    assert s.run("palm", 1.0).mode == MODE_IDLE  # 손이 돌아와도 클러치 전에는 IDLE
    s.run("call", 0.6)
    assert s.run("palm", 0.5).mode == MODE_MOVE
    assert s.activations == 2


def test_jump_frame_is_treated_as_lost():
    s = Sim()
    s.run("call", 0.6)
    s.run("palm", 0.5)
    assert s.run("palm", DT, jumped=True).mode == MODE_IDLE
    assert s.run("palm", 0.5).mode == MODE_IDLE


def test_activate_service_starts_move_without_clutch():
    s = Sim()
    s.run("palm", 0.3)
    assert s.b.activate() is True
    assert s.run("palm", 0.3).mode == MODE_MOVE
    assert s.b.activate() is False  # 이미 조작 중
