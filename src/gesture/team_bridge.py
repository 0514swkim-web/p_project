"""팀 인식 노드(`hand_teleop.ros_node`)에 제스처 판별을 붙이기 위한 다리.

팀 저장소의 `/hand/state` v0.1.1(`hand_teleop_msgs/HandState`, 11/14 확정·11/26 설명 보강)에 맞춰
이 모듈의 판별·클러치 상태 머신 결과를 `mode`·`gripper` 정수로 바꾼다. ROS 없는 순수 Python
(팀 컨벤션: rclpy는 노드 파일에서만 import).

팀 노드에서 쓰는 모양 (tracker.Hand가 landmarks·handedness를 이미 갖고 있다):

    bridge = TeamGestureBridge(aspect=width / height)
    r = bridge.update(t, hand.landmarks if hand else None, hand.handedness if hand else 0, jumped)
    if r.activated:
        guard.arm(True)           # 클러치 제스처가 /hand/activate 서비스를 대신한다
    armed = guard.update(hand is not None, jumped)
    msg.mode = r.mode if armed else MODE_IDLE
    msg.gripper = r.gripper

좌표 규칙 차이 (중요):
- 팀 노드는 영상을 좌우 반전하지 않고, MediaPipe 좌우 라벨을 뒤집어 "실제 손" 기준으로 낸다.
- 이 모듈의 규칙·학습 데이터는 거울 모드(cv2.flip) 영상 + MediaPipe 라벨 그대로(= 실제 손)로 만들었다.
- 그래서 x를 1 - x로 뒤집어 거울 영상 좌표로 바꾸고, 좌우는 팀 값(실제 손)을 그대로 쓴다.

팀 규칙과 맞춘 점:
- 손 소실·위치 튐 → 그 프레임부터 IDLE, 재개는 활성화 제스처(클러치)로만 → lost_grace_s = 0
  (내 데모의 "0.3초 끊김 허용"은 안전 파트와 합의 전이라 팀 노드에서는 끈다)
- HOLD = 정지 제스처 확인 중·그리퍼 전환 중 (내 상태 머신의 hold_position)
- gripper는 5프레임 연속일 때만 바뀌고 모드와 상관없이 마지막 목표 유지, 처음 값은 OPEN
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pipeline import GestureRecognizer
from .rules import RuleConfig
from .state_machine import ControlConfig, ControlOutput, Gripper, Mode

# hand_teleop_msgs/msg/HandState.msg 상수 (v0.1.1)
MODE_IDLE, MODE_MOVE, MODE_HEIGHT, MODE_HOLD = 0, 1, 2, 3
GRIPPER_OPEN, GRIPPER_CLOSE = 0, 1
HANDEDNESS_UNKNOWN, HANDEDNESS_LEFT, HANDEDNESS_RIGHT = 0, 1, 2


def to_team_mode(out: ControlOutput) -> int:
    """내 상태 머신 출력 → 팀 mode. PAUSED는 팀 정의상 IDLE(일시정지도 IDLE), 활성 중 위치 고정은 HOLD."""
    if out.control_mode in (Mode.IDLE, Mode.PAUSED):
        return MODE_IDLE
    if out.hold_position:
        return MODE_HOLD
    return MODE_MOVE if out.control_mode == Mode.PLANAR else MODE_HEIGHT


def to_team_gripper(g: Gripper) -> int:
    """UNKNOWN(아직 그리퍼 제스처를 본 적 없음)은 팀 노드 기본값과 같이 OPEN."""
    return GRIPPER_CLOSE if g == Gripper.CLOSED else GRIPPER_OPEN


def team_control_config(**overrides) -> ControlConfig:
    """팀 안전 규칙에 맞춘 상태 머신 설정: 손 소실 즉시 일시정지(lost_grace_s=0)."""
    return ControlConfig(**{"lost_grace_s": 0.0, **overrides})


def to_mirrored(landmarks, handedness: int):
    """팀 노드 좌표(반전 안 함, 실제 손 라벨) → 이 모듈 좌표(거울 영상, 실제 손 라벨)."""
    pts = np.array(landmarks, dtype=np.float64)
    pts[:, 0] = 1.0 - pts[:, 0]
    side = {HANDEDNESS_LEFT: "Left", HANDEDNESS_RIGHT: "Right"}.get(int(handedness), "")
    return pts, side


@dataclass
class TeamGestureResult:
    mode: int  # MODE_*
    gripper: int  # GRIPPER_*
    activated: bool  # 이번 프레임에 클러치로 조작이 켜졌다 → 노드가 ResumeGuard.arm() 호출
    gesture: str  # 디버그·로그용
    gesture_confidence: float


class TeamGestureBridge:
    def __init__(
        self,
        aspect: float,
        classifier=None,
        rule_cfg: RuleConfig | None = None,
        ctrl_cfg: ControlConfig | None = None,
        min_gesture_conf: float = 0.3,
    ):
        # 손 검출 신뢰도는 팀 노드(MediaPipe min_confidence)가 이미 걸렀으므로 여기서는 다시 보지 않는다.
        # (팀 메시지의 confidence는 좌우 판별 점수라 정지 판단에 쓰면 안 된다)
        self.rec = GestureRecognizer(
            aspect,
            classifier=classifier,
            rule_cfg=rule_cfg,
            ctrl_cfg=ctrl_cfg or team_control_config(),
            min_detection_conf=0.0,
            min_gesture_conf=min_gesture_conf,
        )

    @property
    def machine(self):
        return self.rec.machine

    def reset(self):
        self.rec.reset()

    def activate(self) -> bool:
        """/hand/activate 서비스용: 클러치 없이 조작을 켠다 (제어부 연동 시험용). 대기·일시정지일 때만."""
        if self.machine.mode in (Mode.IDLE, Mode.PAUSED):
            self.machine.mode = Mode.PLANAR
            return True
        return False

    def update(self, t: float, landmarks, handedness: int = HANDEDNESS_UNKNOWN, jumped: bool = False) -> TeamGestureResult:
        """t: 초, landmarks: 팀 tracker.Hand.landmarks (21,3) 또는 None, jumped: 노드의 max_jump 판정.

        위치가 튄 프레임은 손을 놓친 것과 똑같이 다룬다 (팀 규칙: 튐 → IDLE, 재개는 활성화로만).
        """
        before = self.machine.mode
        if landmarks is None or jumped:
            s = self.rec.process(t, None)
        else:
            pts, side = to_mirrored(landmarks, handedness)
            s = self.rec.process(t, pts, side, 1.0)
        out = ControlOutput(s.control_mode, s.hold_position, s.height_input, s.gripper_state)
        activated = before in (Mode.IDLE, Mode.PAUSED) and s.control_mode == Mode.PLANAR
        return TeamGestureResult(to_team_mode(out), to_team_gripper(s.gripper_state), activated,
                                 s.gesture, s.gesture_confidence)
