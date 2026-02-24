import rclpy
from rclpy.node import Node
import json
import os
import time

# 원석님이 찾은 정답! ROS 2 표준 메시지 사용 (에러 확률 0%)
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

class JsonCommanderNode(Node):
    def __init__(self):
        super().__init__('json_commander')
        self.get_logger().info('JSON Commander 노드 시작! (관절 직접 제어 모드 🚀)')
        
        self.json_path = os.path.expanduser('~/ros2_ws/target_command.json')
        self.timer = self.create_timer(1.0, self.check_json_command)

        # 텔레옵 코드에서 훔쳐온(?) 핵심 Publisher!
        self.arm_publisher = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10
        )
        
        self.arm_joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']

    def check_json_command(self):
        if not os.path.exists(self.json_path):
            return

        try:
            with open(self.json_path, 'r') as f:
                data = json.load(f)

            if data.get('status') == 'pending':
                target = data['target_joints']
                self.get_logger().info(f"\n[명령 수신] ID: {data['command_id']}")
                self.get_logger().info(f"목표 관절 각도 -> {target}")

                success = self.execute_real_robot(target)

                if success:
                    data['status'] = 'completed'
                    with open(self.json_path, 'w') as f:
                        json.dump(data, f, indent=4)
                    self.get_logger().info("명령 수행 완료 및 상태 변경됨(completed).\n")

        except json.JSONDecodeError:
            pass

    def execute_real_robot(self, target):
        self.get_logger().info("OpenMANIPULATOR-X 모터로 관절 구동 명령 전송 🚀")
        
        arm_msg = JointTrajectory()
        arm_msg.joint_names = self.arm_joint_names
        
        arm_point = JointTrajectoryPoint()
        # JSON에서 5개 관절의 목표 각도(라디안)를 읽어옵니다.
        arm_point.positions = [
            float(target['joint1']),
            float(target['joint2']),
            float(target['joint3']),
            float(target['joint4']),
            float(target['joint5'])
        ]
        
        # 2초 동안 부드럽게 이동하도록 설정
        arm_point.time_from_start.sec = 2
        arm_msg.points.append(arm_point)
        
        # 텔레옵처럼 명령을 퍼블리시!
        self.arm_publisher.publish(arm_msg)
        
        time.sleep(2.5) 
        return True

def main(args=None):
    rclpy.init(args=args)
    node = JsonCommanderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("노드를 종료합니다.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()