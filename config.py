"""全局配置 — 所有 API Key 和默认参数集中管理"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ───
PROJECT_ROOT = Path(__file__).parent
OUTPUT_DIR = PROJECT_ROOT / "output"
MUSIC_DIR = PROJECT_ROOT / "music"
LUTS_DIR = PROJECT_ROOT / "luts"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# ─── 火山引擎 Ark (统一平台) ───
ARK_API_KEY = os.getenv("ARK_API_KEY")                    # 共享 Key，同时调用 LLM 和视频生成
ARK_API_KEY_SEEDANCE = os.getenv("ARK_API_KEY_SEEDANCE", ARK_API_KEY)  # 可选的独立凭据
ARK_BASE_URL = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/plan/v3")  # LLM
# 共享 Key 必须复用对应的网关，不能把 Agent Plan Key 隐式发送到按量计费接口。
# 已显式配置独立视频 Key 的部署保留原有数据面默认值；显式 URL 始终优先。
ARK_BASE_URL_SEEDANCE = os.getenv(
    "ARK_BASE_URL_SEEDANCE",
    "https://ark.cn-beijing.volces.com/api/v3"
    if os.getenv("ARK_API_KEY_SEEDANCE") else ARK_BASE_URL,
)

# 视频生成模型
SEEDANCE_MODEL = os.getenv(
    "SEEDANCE_MODEL", "doubao-seedance-2-0-mini-260615"
)

# 豆包 Seed 多模态模型 (分镜生成 + 五点跨镜头语义验收)
LLM_MODEL = os.getenv("LLM_MODEL", "doubao-seed-2.0-lite")
SEMANTIC_REVIEW_MODEL = os.getenv("SEMANTIC_REVIEW_MODEL", LLM_MODEL)
SEMANTIC_REVIEW_ENABLED = os.getenv("SEMANTIC_REVIEW_ENABLED", "true").lower() == "true"
SEMANTIC_REVIEW_IMAGE_DETAIL = os.getenv(
    "SEMANTIC_REVIEW_IMAGE_DETAIL", "high"
).lower()
SEMANTIC_REVIEW_MAX_FRAMES = max(
    2, int(os.getenv("SEMANTIC_REVIEW_MAX_FRAMES", "64"))
)
SEMANTIC_REVIEW_VERIFY_SUPPORT = (
    os.getenv("SEMANTIC_REVIEW_VERIFY_SUPPORT", "true").lower() == "true"
)
# 本地零成本 L1 视觉初筛（黑帧/冻结/意外切镜检测），开启后在调用 VLM 前淘汰明显坏片
SEMANTIC_REVIEW_PRESCREEN_ENABLED = (
    os.getenv("SEMANTIC_REVIEW_PRESCREEN_ENABLED", "false").lower() == "true"
)
# 续拍预演模式: auto(按模型名兼容旧行为) / off(禁用 2D 骨骼动画与隧道) / animatic(强制启用)
CONTINUATION_PREVIS_MODE = os.getenv("CONTINUATION_PREVIS_MODE", "auto").lower()

# ─── Stage 1.5 前置关键帧锚图 & DAG 波次并行调度 ───
ANCHOR_PREGEN_ENABLED = os.getenv("ANCHOR_PREGEN_ENABLED", "false").lower() == "true"
IMAGE_ANCHOR_MODEL = os.getenv("IMAGE_ANCHOR_MODEL", "doubao-seedream-3-0-t2i-250415")
IMAGE_ANCHOR_API_KEY = os.getenv("IMAGE_ANCHOR_API_KEY", ARK_API_KEY)
IMAGE_ANCHOR_BASE_URL = os.getenv("IMAGE_ANCHOR_BASE_URL", ARK_BASE_URL)
PARALLEL_WAVE_EXECUTION = os.getenv("PARALLEL_WAVE_EXECUTION", "true").lower() == "true"

# ─── TTS ───
# macOS 默认 macos；Linux/Windows 默认 edge（跨平台神经语音，需 pip install edge-tts）
TTS_ENGINE = os.getenv(
    "TTS_ENGINE", "macos" if sys.platform == "darwin" else "edge"
).lower()
TTS_VOICE = os.getenv("TTS_VOICE", "Tingting")
EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "zh-CN-XiaoxiaoNeural")
VOLCANO_TTS_API_KEY = os.getenv("VOLCANO_TTS_API_KEY")
VOLCANO_TTS_RESOURCE_ID = "seed-tts-1.0"
VOLCANO_TTS_ENDPOINT = "wss://openspeech.bytedance.com/api/v3/tts/unidirectional/stream"

# ─── 默认生成参数 ───
DEFAULT_RESOLUTION = "480p"
DEFAULT_RATIO = "16:9"
DEFAULT_DURATION = 5          # 秒 (每镜头)
MIN_SHOT_DURATION = 4
MAX_SHOT_DURATION = 15
DEFAULT_FPS = 24
DEFAULT_GENERATE_AUDIO = True

# ─── Seedance 2.0 Mini 官方输出规格 ───
SUPPORTED_RESOLUTIONS = ("480p", "720p")
SUPPORTED_ASPECT_RATIOS = ("16:9", "9:16", "4:3", "1:1", "3:4", "21:9")
SUPPORTED_PLATFORMS = (
    "youtube",
    "tiktok",
    "bilibili",
    "instagram_reels",
    "instagram_feed",
)

SEEDANCE_OUTPUT_DIMENSIONS = {
    "480p": {
        "16:9": "864:496",
        "4:3": "752:560",
        "1:1": "640:640",
        "3:4": "560:752",
        "9:16": "496:864",
        "21:9": "992:432",
    },
    "720p": {
        "16:9": "1280:720",
        "4:3": "1112:834",
        "1:1": "960:960",
        "3:4": "834:1112",
        "9:16": "720:1280",
        "21:9": "1470:630",
    },
}

# 默认只生成 480p；显式选择 720p 时才允许同模型降级到 480p。
GENERATION_CHAINS = {
    "480p": [
        {"model": SEEDANCE_MODEL, "resolution": "480p", "max_duration": 15},
    ],
    "720p": [
        {"model": SEEDANCE_MODEL, "resolution": "720p", "max_duration": 15},
        {"model": SEEDANCE_MODEL, "resolution": "480p", "max_duration": 15},
    ],
}

# Consecutive accepted output-tail handoffs before the plan schedules an
# intentional canonical identity re-anchor. The provider adapter only resets
# when an eligible canonical reference actually exists.
MAX_REFERENCE_CHAIN_DEPTH = 2

# ─── 调色 LUT 映射 ───
# Seedance 输出为 Rec709 (标准色彩空间)，统一使用 Standard / BMDFilm LUT（避免 SLog3/LOG 导致画面发灰过曝）
MOOD_LUT_MAP = {
    "cinematic": "IWLTBAP Coronado - Standard.cube",      # 电影感 (Kodak 风格)
    "premium": "IWLTBAP Coronado - Standard.cube",        # 高端质感
    "energetic": "Cliff-BMDFilm.cube",                    # 活力 (高对比)
    "dramatic": "Bat-BMDFilm.cube",                       # 戏剧化 (暗调)
    "warm": "Arrakis-BMDFilm.cube",                       # 暖色调
    "cold": "Cliff-BMDFilm.cube",                         # 冷色调
    "futuristic": "Bat-BMDFilm.cube",                     # 未来感
    "documentary": "IWLTBAP Coronado - Standard.cube",    # 纪录片
    "vintage": "Arrakis-BMDFilm.cube",                    # 复古
    "modern_tech": "Cliff-BMDFilm.cube",                  # 科技感
}

# ─── 音乐库映射 ───
MUSIC_LIBRARY = {
    "cinematic": "tunetank-inspiring-cinematic-music-409347.mp3",
    "epic": "the_mountain-epic-508009.mp3",
    "upbeat": "jonasblakewood-upbeat-corporate-533853.mp3",
    "energetic": "jonasblakewood-upbeat-rock-524145.mp3",
    "ambient": "paulyudin-ambient-ambient-music-482398.mp3",
    "calm": "paulyudin-ambient-ambient-music-482398.mp3",
    "corporate": "jonasblakewood-upbeat-corporate-533853.mp3",
}

# ─── 并发/调度 ───
MAX_CONCURRENT_GENERATIONS = 3
GENERATION_TIMEOUT = 600       # 单个镜头最长等待 10 分钟 (I2V 比 T2V 慢, 需更多时间)
MAX_RETRIES_PER_SHOT = 3
DOWNLOAD_IMMEDIATELY = True    # 生成后立即下载 (URL 24h 过期)
