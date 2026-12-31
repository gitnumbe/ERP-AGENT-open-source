"""
全局配置模块
LLM、Store、Checkpointer、沙箱连接参数
"""
import os
from langchain_deepseek import ChatDeepSeek
from .env_utils import get_env, get_env_int
from .mcp_tools_bean import build_interrupt_on

# ============ LLM 配置 ============
LLM_PROVIDER = get_env("LLM_PROVIDER", "deepseek").strip().lower()
LLM_MODEL = get_env("LLM_MODEL", "deepseek-flash")
LLM_BASE_URL = get_env("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = get_env("DEEPSEEK_API_KEY", "")
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 4096
LLM_REASONING_EFFORT = get_env("LLM_REASONING_EFFORT", "high")


_GATEWAY_INSTANCE = None


def env_flag(key: str, default: bool = False) -> bool:
    """读取布尔环境变量。未设置时使用 default，空字符串不当成 true。"""
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def get_llm_gateway(*, reset: bool = False):
    """获取进程级多供应商熔断网关单例（按需初始化）。"""
    global _GATEWAY_INSTANCE
    if reset or _GATEWAY_INSTANCE is None:
        from .llm_gateway import MultiProviderLLMGateway

        _GATEWAY_INSTANCE = MultiProviderLLMGateway.from_env()
    return _GATEWAY_INSTANCE


def get_tiered_llm(tier: str = "reasoning"):
    """按任务层级获取网关代理模型：reasoning（深推理）或 fast（快路由/评审）。"""
    return get_llm_gateway().get_model(tier=tier)


def get_llm(*, thinking: bool = True, timeout: float | None = None,
            max_retries: int = 2, max_tokens: int = LLM_MAX_TOKENS):
    """获取模型实例。

    默认保持 100% 向后兼容返回 ChatDeepSeek；当 LLM_GATEWAY_ENABLED=true 时
    透明切换为多供应商熔断网关（支持主备切换与三态熔断）。
    """
    if env_flag("LLM_GATEWAY_ENABLED", False):
        return get_tiered_llm(tier="reasoning" if thinking else "fast")
    provider = get_env("LLM_PROVIDER", LLM_PROVIDER).strip().lower()
    if provider == "openai_compat":
        from langchain_openai import ChatOpenAI
        from .llm_gateway import build_compat_default_headers

        base_url = get_env(
            "LLM_BASE_URL",
            get_env("RAG_EMBEDDING_API_BASE", get_env("EMBEDDING_API_BASE", "")),
        )
        effective_max_tokens = (
            max(max_tokens, 8192)
            if "opencode.ai" in (base_url or "").lower() and max_tokens <= 4096
            else max_tokens
        )
        compat_kwargs = {
            "model": get_env("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
            "base_url": base_url,
            "api_key": get_env(
                "LLM_API_KEY",
                get_env(
                    "OPENAI_API_KEY",
                    get_env("RAG_EMBEDDING_API_KEY", get_env("EMBEDDING_API_KEY", "")),
                ),
            ),
            "temperature": LLM_TEMPERATURE,
            "max_tokens": effective_max_tokens,
            "max_retries": max_retries,
        }
        default_headers = build_compat_default_headers(base_url)
        if default_headers:
            compat_kwargs["default_headers"] = default_headers
        if timeout is not None:
            compat_kwargs["timeout"] = timeout
        return ChatOpenAI(**compat_kwargs)
    common_kwargs = {
        "model": LLM_MODEL,
        "base_url": LLM_BASE_URL,
        "api_key": LLM_API_KEY,
        "max_tokens": max_tokens,
        "max_retries": max_retries,
    }
    if timeout is not None:
        common_kwargs["timeout"] = timeout
    if thinking:
        return ChatDeepSeek(
            **common_kwargs,
            reasoning_effort=LLM_REASONING_EFFORT,
            extra_body={"thinking": {"type": "enabled"}},
        )
    return ChatDeepSeek(
        **common_kwargs,
        temperature=LLM_TEMPERATURE,
        extra_body={"thinking": {"type": "disabled"}},
    )


# ============ MongoDB 配置 ============
MONGODB_URI = get_env("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB_NAME = get_env("MONGODB_DB_NAME", "erp_agent")

# ============ MCP Server 配置 ============
MCP_SERVER_URL = get_env("MCP_SERVER_URL", "http://localhost:9000")
MCP_SSE_URL = f"{MCP_SERVER_URL}/sse"

# ============ 沙箱配置 ============
SANDBOX_IMAGE = get_env("SANDBOX_IMAGE", "python:3.11-slim")#Docker 镜像名称，具体是 Python 3.11 的 slim（精简）版本
SANDBOX_WORK_DIR = "/workspace"
SANDBOX_SKILLS_DIR = "/skills"
SANDBOX_MEMORIES_DIR = "/memories"
SANDBOX_WARM_POOL_SIZE = get_env_int("SANDBOX_WARM_POOL_SIZE", 1)
SANDBOX_IDLE_TIMEOUT_MINUTES = get_env_int("SANDBOX_IDLE_TIMEOUT_MINUTES", 30)
SANDBOX_MAINTENANCE_INTERVAL_SECONDS = get_env_int(
    "SANDBOX_MAINTENANCE_INTERVAL_SECONDS", 60
)
SANDBOX_HEALTH_CHECK_INTERVAL_SECONDS = get_env_int(
    "SANDBOX_HEALTH_CHECK_INTERVAL_SECONDS", 30
)


def sandbox_backend_mode() -> str:
    """docker：本地容器沙箱；e2b：云端 MicroVM 沙箱；state：内存 StateBackend（CI / 无隔离依赖）。"""
    mode = (os.getenv("SANDBOX_BACKEND") or "docker").strip().lower()
    if mode not in {"docker", "state", "e2b"}:
        return "docker"
    return mode


def sandbox_allow_local_fallback() -> bool:
    """默认禁止在 Docker 不可用时退回宿主机 Shell。"""
    return env_flag("SANDBOX_ALLOW_LOCAL_FALLBACK", False)

# ============ Store 命名空间 ============
SKILLS_STORE_NAMESPACE = ("persisted-skills",)
PREFERENCES_STORE_NAMESPACE = ("user-preferences",)


def skills_store_namespace(user_id: str) -> tuple[str, str]:
    """Return the isolated Store namespace for one user's custom Skills."""
    return (*SKILLS_STORE_NAMESPACE, user_id)

# ============ Agent 配置 ============
MAX_MODEL_CALLS = get_env_int("MAX_MODEL_CALLS", 50)
MAX_TOOL_CALLS = get_env_int("MAX_TOOL_CALLS", 30)
SUMMARIZATION_THRESHOLD = 0.85  # 85% 上下文窗口时触发摘要

# ============ 中断配置 ============
# 写工具只在 mcp_tools_bean.WRITE_TOOLS 声明一次，主 Agent 和子 Agent 都从那里生成。
INTERRUPT_ON_TOOLS = build_interrupt_on()
