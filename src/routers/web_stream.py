import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.config import settings
from src.utils.network import is_loopback_host
from src.utils.security import api_key_matches

router = APIRouter(prefix="/ws", tags=["streaming"])


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def _send(self, connection: WebSocket, method: str, payload) -> None:
        try:
            await asyncio.wait_for(
                getattr(connection, method)(payload),
                timeout=settings.STREAM_SEND_TIMEOUT_SECONDS,
            )
        except Exception:  # noqa: BLE001 - a failed peer must not stall the camera
            self.disconnect(connection)

    async def _broadcast(self, method: str, payload) -> None:
        await asyncio.gather(
            *(
                self._send(peer, method, payload)
                for peer in tuple(self.active_connections)
            )
        )

    async def broadcast_video(self, frame_bytes: bytes):
        await self._broadcast("send_bytes", frame_bytes)

    async def broadcast_notification(self, data: dict):
        await self._broadcast("send_json", data)


manager = ConnectionManager()


def _is_loopback_client(websocket: WebSocket) -> bool:
    return is_loopback_host(websocket.client.host if websocket.client else None)


def _can_connect(websocket: WebSocket) -> bool:
    if _is_loopback_client(websocket):
        return True
    if settings.LOCAL_ONLY:
        return False
    return not settings.API_KEY or api_key_matches(websocket.headers.get("x-api-key"))


@router.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    if not _can_connect(websocket):
        await websocket.close(code=1008)
        return

    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(websocket)


@router.websocket("/video-input")
async def video_input_endpoint(websocket: WebSocket):
    """
    to process gpu frames by camera_client.py
    """
    if not _can_connect(websocket):
        await websocket.close(code=1008)
        return

    """Receive frames from camera client and fan out to viewers."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) > settings.MAX_VIDEO_FRAME_BYTES:
                await websocket.close(code=1009)
                return
            await manager.broadcast_video(data)
    except WebSocketDisconnect:
        print("Camera Client Disconnected")
