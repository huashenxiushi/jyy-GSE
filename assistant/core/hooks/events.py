"""Hook 生命周期事件枚举。"""

from __future__ import annotations

from enum import StrEnum


class LifecycleEvent(StrEnum):
    """Agent 运行期间可挂载 Hook 的生命周期节点。"""

    # 会话级
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    # 轮次级
    TURN_START = "turn_start"
    TURN_END = "turn_end"
    # 消息级
    PRE_SEND = "pre_send"
    POST_RECEIVE = "post_receive"
    # 工具级
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE = "post_tool_use"
    # 系统级
    STARTUP = "startup"
    SHUTDOWN = "shutdown"
    ERROR = "error"
    COMPACT = "compact"
    PERMISSION_REQUEST = "permission_request"
