# ROS 2 OpenManipulator-X 자연어 제어 워크스페이스

## 개요

이 저장소는 OpenManipulator-X 기반 로봇팔 시스템에서 제가 구현한 자연어 명령 해석 및 로봇 구동 모듈을 정리한 ROS 2 워크스페이스입니다.

제 담당 범위는 다음 두 가지 기능에 집중되어 있습니다.

- 자연어 텍스트를 안전한 로봇팔 목표 좌표(`target_pose`) JSON으로 변환
- 목표 좌표를 MoveIt IK와 trajectory command로 실제 로봇팔에 전달

이 README는 제가 직접 구현한 패키지를 포트폴리오 관점에서 설명하기 위한 문서입니다. `open_manipulator`, `dynamixel`, `realsense-ros`, `rmw_zenoh` 계열 패키지는 전체 시스템 구성에는 포함되지만, 여기서는 직접 구현 범위와 구분해서 정리했습니다.

## 담당 범위

| 영역 | 패키지 | 구현한 내용 |
|---|---|---|
| AI / Command Generation | [`omx_ai`](omx_ai) | Ollama 기반 자연어 해석, pose history 반영, schema/safety validation, `target_pose` JSON 생성 |
| Execution / Motion Interface | [`llm_robot_agent`](llm_robot_agent) | JSON 명령 감시, MoveIt IK 요청, joint seed 기반 안전 실행, `JointTrajectory` 발행 |

## 담당 범위 제외

아래 모듈들은 이 워크스페이스에 포함되어 있지만 직접 구현 범위는 아니었습니다.

- `open_manipulator/*`
- `dynamixel_hardware_interface`
- `dynamixel_interfaces`
- `DynamixelSDK`
- `realsense-ros/*`
- `rmw_zenoh/*`

## 시스템 목표

이 시스템은 OpenManipulator-X를 대상으로, 사람이 입력한 자연어 명령을 안전한 좌표 명령으로 해석하고 실제 로봇팔 동작까지 연결하는 것을 목표로 설계되었습니다.

- 자연어 명령을 `x, y, z` 기준의 절대 목표 좌표로 변환
- 작업공간 제한과 각도 제한을 만족하는 안전한 명령만 통과
- 생성된 목표 좌표를 MoveIt IK로 관절 해로 변환
- 최종 trajectory를 ROS 2 제어 스택으로 전달해 실제 로봇팔 구동

## End-To-End 파이프라인

```mermaid
flowchart LR
    A[사용자 자연어 명령] --> B[omx_ai]
    C[config/rules/*.yaml<br/>config/schemas/*.json] --> B
    B --> D[sLLMEngine / Ollama]
    D --> B
    B --> E["/root/ros2_ws/target_spatial_command.json"]
    F["/joint_states"] --> G[llm_robot_agent/spatial_commander]
    H["/compute_ik"] --> G
    E --> G
    G --> I["/arm_controller/joint_trajectory"]
    I --> J[OpenManipulator-X]
    K["/root/ros2_ws/target_command.json"] --> L[llm_robot_agent/json_commander]
    L --> I
```

## 주요 기능

### 1. 자연어 기반 목표 좌표 생성

- Ollama 기반 sLLM을 사용해 자연어를 `target_pose` JSON으로 변환
- 최근 pose history를 함께 반영해 상대적 명령 해석 보강
- JSON Schema 검증과 YAML safety rule 검증을 통한 인터페이스 안정성 확보
- 작업공간 `x, y, z` 범위와 전방 각도 조건을 만족하는 명령만 허용
- 결과를 원자적(atomic) 방식으로 저장해 중간 파일 손상 방지

### 2. 공간 좌표 기반 로봇팔 실행

- `target_spatial_command.json`의 `pending` 명령을 주기적으로 감시
- `/joint_states`를 seed로 사용해 현재 자세 기반 IK 요청 수행
- `/compute_ik` 결과에 대해 재시도 정책과 joint5 제약 정책 적용
- 관절 점프가 과도한 해는 실행하지 않고 재시도 또는 실패 처리
- 최종 해를 `/arm_controller/joint_trajectory`로 발행

### 3. 관절 직접 제어용 보조 인터페이스

- `json_commander`를 통해 joint space JSON을 바로 trajectory command로 변환
- MoveIt IK 없이 빠르게 관절 명령을 테스트할 수 있는 fallback 경로 제공

## 패키지별 요약

### `omx_ai`

이 패키지는 자연어 텍스트를 로봇팔이 실행할 수 있는 안전한 좌표 명령으로 변환합니다.

- 입력:
  - 자연어 텍스트 명령
  - 기존 명령 JSON의 pose history
- 내부 구성:
  - `config/rules/sllm_rules.yaml`
  - `config/rules/safety_rules.yaml`
  - `config/schemas/command_request.schema.json`
- 주요 출력:
  - `/root/ros2_ws/target_spatial_command.json`
  - JSON 필드: `command_id`, `status`, `target_pose`, `pose_id`, `history`

### `llm_robot_agent`

이 패키지는 생성된 JSON 명령을 읽어 실제 로봇팔 제어 명령으로 변환합니다.

- `spatial_commander`
  - 입력:
    - `/root/ros2_ws/target_spatial_command.json`
    - `/joint_states`
    - `/compute_ik`
  - 주요 출력:
    - `/arm_controller/joint_trajectory`
- `json_commander`
  - 입력:
    - `/root/ros2_ws/target_command.json`
  - 주요 출력:
    - `/arm_controller/joint_trajectory`

## 저장소 구조

```text
.
├── llm_robot_agent
├── omx_ai
├── open_manipulator
├── dynamixel_hardware_interface
├── dynamixel_interfaces
├── realsense-ros
├── rmw_zenoh
└── DynamixelSDK
```

## 기술 스택

- ROS 2
- Python
- MoveIt 2
- OpenManipulator-X
- Dynamixel
- Ollama / sLLM
- YAML
- JSON Schema

## 기본 실행 흐름

```bash
ros2 launch open_manipulator_bringup omx_f.launch.py
ros2 launch open_manipulator_moveit_config omx_f_moveit.launch.py
ollama serve
ros2 run llm_robot_agent spatial_commander
ros2 run omx_ai omx_ai
```

관절 직접 제어 테스트 시에는 아래 노드를 사용할 수 있습니다.

```bash
ros2 run llm_robot_agent json_commander
```

## 요약

이 프로젝트에서 저는 OpenManipulator-X 제어를 위해 필요한 자연어 명령 해석과 실행 인터페이스를 담당했습니다.

- 자연어 명령을 안전한 `target_pose` JSON으로 변환
- pose history, schema, safety rule을 반영한 명령 생성
- MoveIt IK 기반 좌표 실행
- 관절 직접 제어용 fallback JSON 인터페이스 제공
