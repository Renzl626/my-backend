import os
import uuid
import json
import asyncio
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv


# =========================
# 加载环境变量
# =========================
load_dotenv()

# 禁用系统代理，避免服务器环境代理干扰
for key in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"]:
    os.environ.pop(key, None)
os.environ["NO_PROXY"] = "*"


# =========================
# 配置
# =========================
AGENT_APP_KEY = os.getenv("AGENT_APP_KEY", "")
AGENT_SSE_URL = os.getenv(
    "AGENT_SSE_URL",
    "https://wss.lke.cloud.tencent.com/v1/qbot/chat/sse"
)
PORT = int(os.getenv("PORT", "8000"))

if not AGENT_APP_KEY:
    raise RuntimeError("请在 .env 文件中设置 AGENT_APP_KEY")


# =========================
# 请求模型
# =========================
class ChatRequest(BaseModel):
    message: str
    sessionId: Optional[str] = None


# =========================
# 生命周期：创建全局 HTTP 客户端
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 对 SSE 长连接，read timeout 要足够长
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=10.0,
            read=300.0,
            write=30.0,
            pool=10.0
        ),
        follow_redirects=True,
        trust_env=False
    )
    yield
    await app.state.client.aclose()


app = FastAPI(lifespan=lifespan)


# =========================
# CORS
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# 健康检查
# =========================
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "port": PORT
    }


# =========================
# SSE 工具函数
# =========================
def parse_sse_event(event_text: str):
    """
    解析一段 SSE 事件文本。

    输入类似：
    event:reply
    data:{...}

    返回：
    event_name, data_str
    """
    event_name = ""
    data_lines = []

    for line in event_text.split("\n"):
        line = line.strip("\r")

        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())

    if not data_lines:
        return event_name, ""

    return event_name, "\n".join(data_lines)


def make_sse(event_name: str, data: dict) -> str:
    """
    生成标准 SSE 文本
    """
    return f"event:{event_name}\ndata:{json.dumps(data, ensure_ascii=False)}\n\n"


def should_ignore_reply(payload_data: dict) -> bool:
    """
    判断是否是用户自己的输入回显。
    腾讯云第一条 reply 经常是用户输入本身，不应该展示给用户。
    """
    return (
        payload_data.get("is_from_self") is True
        and payload_data.get("is_llm_generated") is False
    )


def extract_reply_content(data: dict) -> str:
    """
    提取腾讯云 reply 里的最终回复内容
    """
    payload_data = data.get("payload") or {}

    content = (
        payload_data.get("content")
        or data.get("content")
        or ""
    )

    if not isinstance(content, str):
        content = str(content)

    return content


# =========================
# 聊天接口：后端过滤腾讯云 SSE，只转发最终结果
# =========================
@app.post("/chat")
async def chat_proxy(req: ChatRequest):
    session_id = req.sessionId or str(uuid.uuid4())
    visitor_biz_id = session_id

    payload = {
        "content": req.message,
        "bot_app_key": AGENT_APP_KEY,
        "session_id": session_id,
        "visitor_biz_id": visitor_biz_id,
        "streaming_throttle": 5,
        "incremental": True
    }

    async def generate():
        buffer = ""

        try:
            async with app.state.client.stream(
                "POST",
                AGENT_SSE_URL,
                json=payload,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream"
                }
            ) as resp:
                if resp.status_code != 200:
                    error_detail = await resp.aread()
                    error_text = error_detail.decode("utf-8", errors="ignore")

                    yield make_sse("error", {
                        "type": "error",
                        "message": f"上游服务错误：{resp.status_code}",
                        "detail": error_text
                    })
                    return

                # 告诉前端：已经开始处理
                yield make_sse("status", {
                    "type": "status",
                    "message": "智能体正在分析，请稍候..."
                })

                async for chunk in resp.aiter_text():
                    if not chunk:
                        continue

                    # 统一换行符
                    buffer += chunk.replace("\r\n", "\n")

                    # 按 SSE 空行分隔完整事件
                    while "\n\n" in buffer:
                        event_text, buffer = buffer.split("\n\n", 1)
                        event_text = event_text.strip()

                        if not event_text:
                            continue

                        event_name, data_str = parse_sse_event(event_text)

                        if not data_str or data_str == "[DONE]":
                            continue

                        try:
                            data = json.loads(data_str)
                        except Exception:
                            # 非 JSON 数据直接忽略，避免污染前端
                            continue

                        data_type = data.get("type") or event_name
                        payload_data = data.get("payload") or {}

                        # 1. 忽略用户自己的输入回显
                        if data_type == "reply" and should_ignore_reply(payload_data):
                            continue

                        # 2. 忽略思考过程，避免小程序端卡顿
                        if data_type == "thought":
                            continue

                        # 3. 忽略 token 统计
                        if data_type == "token_stat":
                            continue

                        # 4. 只转发真正的 reply 内容
                        if data_type == "reply":
                            content = extract_reply_content(data)

                            if content:
                                yield make_sse("final", {
                                    "type": "final",
                                    "content": content
                                })

                # 流结束后，处理 buffer 残留
                if buffer.strip():
                    event_name, data_str = parse_sse_event(buffer.strip())

                    if data_str and data_str != "[DONE]":
                        try:
                            data = json.loads(data_str)
                            data_type = data.get("type") or event_name
                            payload_data = data.get("payload") or {}

                            if (
                                data_type == "reply"
                                and not should_ignore_reply(payload_data)
                            ):
                                content = extract_reply_content(data)

                                if content:
                                    yield make_sse("final", {
                                        "type": "final",
                                        "content": content
                                    })
                        except Exception:
                            pass

                yield make_sse("done", {
                    "type": "done"
                })

        except asyncio.CancelledError:
            # 小程序端主动断开时会进入这里，不需要继续处理
            return

        except Exception as e:
            yield make_sse("error", {
                "type": "error",
                "message": f"连接智能体失败：{str(e)}"
            })

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        }
    )


# =========================
# 直接运行
# =========================
if __name__ == "__main__":
    import uvicorn

    print(f"本地后端启动，监听端口 {PORT}")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=PORT,
        reload=True
    )