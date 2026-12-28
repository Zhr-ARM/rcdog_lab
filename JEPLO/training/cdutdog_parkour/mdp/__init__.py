"""CDUT Dog 的训练逻辑。

调用顺序：
1. curriculum.sample → tracker.reset → commands.reset → commands.step，生成初始指令。
2. 策略读取 commands.observation。每个物理步用最新接触调用 tracker.observe。
3. 控制步结束时 tracker.finish 结算比赛，compute_rewards 用本步指令计算官方奖励。
4. 保存终止观测，curriculum.record 后只重置结束的环境，再为所有环境更新一次指令。
"""

from .commands import Commands, joystick, limit_command
from .curriculums import DIRECT, OPERATOR, WAYPOINT, Curriculum
from .rewards import compute_rewards, update_reward_weights
from .terminations import Contacts, CourseTracker, Failure, Result, TerrainTable, read_contacts

__all__ = [
    "DIRECT",
    "OPERATOR",
    "WAYPOINT",
    "Commands",
    "Contacts",
    "CourseTracker",
    "Curriculum",
    "Failure",
    "Result",
    "TerrainTable",
    "compute_rewards",
    "joystick",
    "limit_command",
    "read_contacts",
    "update_reward_weights",
]
