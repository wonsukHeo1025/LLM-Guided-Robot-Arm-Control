import rclpy
from rclpy.node import Node
import json
import os
import math

from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import MoveItErrorCodes, Constraints, JointConstraint


class SpatialCommanderNode(Node):
    def __init__(self):
        super().__init__('spatial_commander')
        self.get_logger().info('Spatial Commander (공간 좌표 제어 모드) 시작!')

        # JSON 파일 경로
        self.json_path = os.path.expanduser('~/ros2_ws/target_spatial_command.json')
        self.timer = self.create_timer(1.0, self.check_json_command)

        # 로봇 구동 퍼블리셔 (기존 방식 유지)
        self.arm_publisher = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10
        )
        self.arm_joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']

        # MoveIt IK 서비스 클라이언트
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')

        # seed용 joint_states
        self._joint_map = {}
        self._seed_ready = False
        self._last_js_time = None
        self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)

        # -------- 안정화 파라미터(필요시 조정) --------
        self.max_joint_jump_rad = 1.8      # 이보다 큰 점프면 실행하지 않고 재시도/실패
        self.max_ik_retries = 4            # IK 재시도 횟수 (try=0~4까지 총 5회 시도)
        self.exec_time_sec = 2.0           # 컨트롤러에 보낼 trajectory duration(time_from_start)
        self.exec_done_margin_sec = 0.6    # 완료로 치는 여유(타이머)

        # IK 재시도 정책(순서대로 시도)
        self.ik_policies = [
            {"avoid_collisions": True,  "timeout_sec": 0.05, "attempts": 10},
            {"avoid_collisions": True,  "timeout_sec": 0.20, "attempts": 30},
            {"avoid_collisions": False, "timeout_sec": 0.20, "attempts": 30},
            {"avoid_collisions": False, "timeout_sec": 0.50, "attempts": 60},
        ]

        # joint5 제약 정책(요청하신 3단계)
        # try=0: 0±0.2
        # try=1: 0±0.5
        # try>=2: 제약 해제
        self.joint5_constraint_phase = [
            {"enabled": True,  "tol": 0.2},
            {"enabled": True,  "tol": 0.5},
            {"enabled": False, "tol": None},
        ]

        # 내부 상태
        self._busy = False
        self._active_data = None
        self._active_target = None
        self._ik_try = 0
        self._done_timer = None

    def joint_state_callback(self, msg: JointState):
        if len(msg.name) != len(msg.position):
            return
        self._joint_map = {n: p for n, p in zip(msg.name, msg.position)}
        self._seed_ready = all(j in self._joint_map for j in self.arm_joint_names)
        self._last_js_time = self.get_clock().now()

    def check_json_command(self):
        if self._busy:
            return

        if not os.path.exists(self.json_path):
            return

        try:
            with open(self.json_path, 'r') as f:
                data = json.load(f)

            if data.get('status') != 'pending':
                return

            target = data.get('target_pose', {})
            if not all(k in target for k in ['x', 'y', 'z']):
                self._write_status(data, 'failed')
                self.get_logger().error('JSON target_pose에 x,y,z가 없습니다.')
                return

            if (not self._seed_ready) or (self._last_js_time is None):
                self._write_status(data, 'failed')
                self.get_logger().error('/joint_states seed가 아직 준비되지 않았습니다.')
                return

            self.get_logger().info(
                f"\n[새 명령 수신] X: {target['x']}, Y: {target['y']}, Z: {target['z']}"
            )

            # 중복 실행 방지
            data['status'] = 'calculating'
            with open(self.json_path, 'w') as f:
                json.dump(data, f, indent=4)

            self._busy = True
            self._active_data = data
            self._active_target = target
            self._ik_try = 0

            self._request_ik_once()

        except json.JSONDecodeError:
            return

    # ---------- joint5 제약 정책 ----------
    def _get_joint5_constraint_for_try(self, ik_try: int):
        if ik_try <= 0:
            return self.joint5_constraint_phase[0]  # 0±0.2
        if ik_try == 1:
            return self.joint5_constraint_phase[1]  # 0±0.5
        return self.joint5_constraint_phase[2]      # 해제

    def _apply_joint5_constraint(self, req: GetPositionIK.Request, tol: float):
        # joint5를 0±tol로 제한
        c = Constraints()
        jc = JointConstraint()
        jc.joint_name = 'joint5'
        jc.position = 0.0
        jc.tolerance_below = float(tol)
        jc.tolerance_above = float(tol)
        jc.weight = 1.0
        c.joint_constraints.append(jc)
        req.ik_request.constraints = c

    # ---------- IK 핵심 ----------
    def _request_ik_once(self):
        if not self.ik_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error('MoveIt(/compute_ik) 서비스가 없습니다. moveit launch를 확인하세요.')
            self._fail_active()
            return

        policy = self.ik_policies[min(self._ik_try, len(self.ik_policies) - 1)]
        avoid_collisions = policy["avoid_collisions"]
        timeout_sec = policy["timeout_sec"]
        attempts = policy["attempts"]

        # seed snapshot (요청-응답 사이 seed가 바뀌어도 비교 기준 고정)
        seed_snapshot = [self._joint_map[j] for j in self.arm_joint_names]

        req = GetPositionIK.Request()
        req.ik_request.group_name = 'arm'
        req.ik_request.avoid_collisions = avoid_collisions
        req.ik_request.ik_link_name = 'end_effector_link'

        req.ik_request.pose_stamped.header.frame_id = 'world'
        req.ik_request.pose_stamped.header.stamp = self.get_clock().now().to_msg()

        req.ik_request.pose_stamped.pose.position.x = float(self._active_target['x'])
        req.ik_request.pose_stamped.pose.position.y = float(self._active_target['y'])
        req.ik_request.pose_stamped.pose.position.z = float(self._active_target['z'])
        req.ik_request.pose_stamped.pose.orientation.w = 1.0

        # seed 주입
        req.ik_request.robot_state.joint_state.name = list(self.arm_joint_names)
        req.ik_request.robot_state.joint_state.position = list(seed_snapshot)

        # timeout/attempts (버전에 따라 없을 수도 있어 guard)
        if hasattr(req.ik_request, "timeout"):
            sec_i = int(timeout_sec)
            nsec_i = int((timeout_sec - sec_i) * 1e9)
            req.ik_request.timeout.sec = sec_i
            req.ik_request.timeout.nanosec = nsec_i

        if hasattr(req.ik_request, "attempts"):
            req.ik_request.attempts = int(attempts)

        # joint5 제약 적용(요청하신 3단계)
        j5_policy = self._get_joint5_constraint_for_try(self._ik_try)
        j5_text = "OFF"
        if j5_policy["enabled"]:
            self._apply_joint5_constraint(req, j5_policy["tol"])
            j5_text = f"0±{j5_policy['tol']}"

        self.get_logger().info(
            f'역기구학(IK) 계산 요청... '
            f'(try={self._ik_try}, avoid_collisions={avoid_collisions}, timeout={timeout_sec}s, attempts={attempts}, joint5={j5_text})'
        )

        future = self.ik_client.call_async(req)
        future.add_done_callback(lambda f: self._ik_response_callback(f, seed_snapshot))

    def _ik_response_callback(self, future, seed_snapshot):
        response = future.result()
        if response is None:
            self.get_logger().error('IK 응답이 None 입니다.')
            self._retry_or_fail()
            return

        code = response.error_code.val

        if code == MoveItErrorCodes.SUCCESS:
            sol = self._extract_solution(response)
            if sol is None:
                self._retry_or_fail()
                return

            # 각도 wrap(2π 감긴 값 방지: seed에 가장 가까운 동치각 선택)
            sol_wrapped = [self._wrap_to_near(sol[i], seed_snapshot[i]) for i in range(len(sol))]

            max_jump = max(abs(a - b) for a, b in zip(seed_snapshot, sol_wrapped))
            self.get_logger().info(f'계산 성공! 목표 각도: {sol_wrapped}')
            self.get_logger().info(f'현재 대비 최대 관절 변화량(rad): {max_jump:.3f}')

            # 너무 큰 점프면 실행 금지 + 재시도
            if max_jump > self.max_joint_jump_rad:
                self.get_logger().error(
                    f'IK 해가 너무 크게 튑니다(max_jump={max_jump:.3f}rad). 실행하지 않고 재시도합니다.'
                )
                self._retry_or_fail()
                return

            # 실행
            self._publish_trajectory(sol_wrapped)

            # 완료 타이머(블로킹 sleep 제거)
            self._start_done_timer()
            return

        # 실패 처리
        if code == MoveItErrorCodes.NO_IK_SOLUTION:
            self.get_logger().error('IK 실패: NO_IK_SOLUTION(-31). 재시도합니다.')
            self._retry_or_fail()
        else:
            self.get_logger().error(f'IK 실패! (에러코드: {code})')
            self._fail_active(error_code=code)

    def _extract_solution(self, response):
        names = response.solution.joint_state.name
        pos = response.solution.joint_state.position
        sol = []
        for j in self.arm_joint_names:
            if j not in names:
                self.get_logger().error(f'IK solution에 {j}이(가) 없습니다.')
                return None
            idx = names.index(j)
            sol.append(pos[idx])
        return sol

    def _retry_or_fail(self):
        self._ik_try += 1
        if self._ik_try <= self.max_ik_retries:
            self._request_ik_once()
        else:
            self.get_logger().error('IK 재시도 횟수 초과. 이번 명령은 실패 처리합니다.')
            self._fail_active()

    # ---------- 실행 ----------
    def _publish_trajectory(self, joint_positions):
        msg = JointTrajectory()
        msg.joint_names = self.arm_joint_names
        msg.header.stamp = self.get_clock().now().to_msg()

        p = JointTrajectoryPoint()
        p.positions = joint_positions
        p.time_from_start.sec = int(self.exec_time_sec)
        p.time_from_start.nanosec = int((self.exec_time_sec - int(self.exec_time_sec)) * 1e9)
        msg.points.append(p)

        self.arm_publisher.publish(msg)

    def _start_done_timer(self):
        if self._done_timer is not None:
            self._done_timer.cancel()
            self.destroy_timer(self._done_timer)
            self._done_timer = None

        wait = self.exec_time_sec + self.exec_done_margin_sec
        self._done_timer = self.create_timer(wait, self._finish_motion_once)

    def _finish_motion_once(self):
        if self._done_timer is not None:
            self._done_timer.cancel()
            self.destroy_timer(self._done_timer)
            self._done_timer = None

        self._write_status(self._active_data, 'completed')
        self.get_logger().info('이동 완료!\n')

        self._busy = False
        self._active_data = None
        self._active_target = None

    # ---------- 유틸 ----------
    def _fail_active(self, error_code=None):
        if self._active_data is not None:
            self._active_data['error_code'] = int(error_code) if error_code is not None else None
            self._write_status(self._active_data, 'failed')
        self._busy = False
        self._active_data = None
        self._active_target = None

    def _write_status(self, data, status: str):
        data['status'] = status
        with open(self.json_path, 'w') as f:
            json.dump(data, f, indent=4)

    @staticmethod
    def _wrap_to_near(angle, ref):
        two_pi = 2.0 * math.pi
        while angle - ref > math.pi:
            angle -= two_pi
        while angle - ref < -math.pi:
            angle += two_pi
        return angle


def main(args=None):
    rclpy.init(args=args)
    node = SpatialCommanderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()