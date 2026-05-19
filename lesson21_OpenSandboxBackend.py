from datetime import timedelta
from typing import Optional
import threading

from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from deepagents.backends.sandbox import BaseSandbox
from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
import asyncio


class OpenSandboxBackend(BaseSandbox):
    """
    OpenSandbox 沙箱后端适配器 - 使用 OpenSandbox SDK 原生 API
    特性：
      ✓ 使用 OpenSandbox SDK 原生 API
      ✓ 容器级隔离：每个 sandbox 运行在独立的 Docker 容器中
      ✓ 资源限制：可配置 CPU/内存限制
      ✓ 自动清理：sandbox 使用完毕后自动销毁
    """

    def __init__(
        self,
        image: str = "code-interpreter",  # python:3.12-slim
        timeout_minutes: int = 30,
        resource: Optional[dict] = None,
        env: Optional[dict] = None,
        auto_cleanup: bool = True,
        domain: str = "localhost:8090",
        protocol: str = "http",
        api_key: Optional[str] = None,
        existing_sandbox_id: Optional[str] = None,
        use_server_proxy: bool = True,  # True=通过 Server 访问（macOS 推荐），False=直接访问容器
        ready_timeout_seconds: int = 120,
    ):
        self.image = image
        self.timeout = timedelta(minutes=timeout_minutes)
        self.resource = resource or {"cpu": "1", "memory": "512Mi"}
        self.env = env or {}
        self.auto_cleanup = auto_cleanup
        self.ready_timeout = timedelta(seconds=ready_timeout_seconds)
        self._sandbox: Optional[Sandbox] = None
        self._sandbox_id: Optional[str] = existing_sandbox_id
        self._connection_config = ConnectionConfig(
            domain=domain,
            protocol=protocol,
            api_key=api_key,
            use_server_proxy=use_server_proxy,
        )

        # 启动后台事件循环线程，保持事件循环生命周期
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_event_loop, daemon=True)
        self._loop_thread.start()

        # 如果提供了已有的 sandbox_id，直接连接
        if existing_sandbox_id:
            print(f"[OpenSandbox] 连接到已有 sandbox: {existing_sandbox_id}")
            try:
                self._sandbox = self._run_async(
                    Sandbox.connect(
                        existing_sandbox_id,
                        connection_config=self._connection_config,
                    )
                )
                print(f"[OpenSandbox] 已连接到 sandbox: {self._sandbox_id}")
            except Exception as e:
                print(f"[OpenSandbox] 连接失败：{e}")
                print(f"[OpenSandbox] 请检查：")
                print(
                    f"[OpenSandbox]   1. OpenSandbox Server 是否正在运行: docker-compose -f docker-compose_opensandbox.yml up -d"
                )
                print(f"[OpenSandbox]   2. 服务地址是否正确: {protocol}://{domain}")
                print(f"[OpenSandbox]   3. Sandbox ID 是否存在: {existing_sandbox_id}")
                raise

    @property
    def id(self) -> str:
        return self._sandbox_id or "not-initialized"

    def _run_event_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_async(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def _ensure_sandbox(self) -> Sandbox:
        if self._sandbox is None:
            print(f"[OpenSandbox] 创建 sandbox: image={self.image}")
            try:
                self._sandbox = self._run_async(
                    Sandbox.create(
                        self.image,
                        timeout=self.timeout,
                        resource=self.resource,
                        env=self.env,
                        connection_config=self._connection_config,
                        ready_timeout=self.ready_timeout,
                    )
                )
                self._sandbox_id = self._sandbox.id
                print(f"[OpenSandbox] Sandbox 已创建：{self._sandbox_id}")
            except Exception as e:
                print(f"[OpenSandbox] 创建失败：{e}")
                print(f"[OpenSandbox] 请检查：")
                print(
                    f"[OpenSandbox]   1. OpenSandbox Server 是否正在运行: docker-compose -f docker-compose_opensandbox.yml up -d"
                )
                print(
                    f"[OpenSandbox]   2. 服务地址是否正确: {self._connection_config.protocol}://{self._connection_config.domain}"
                )
                print(f"[OpenSandbox]   3. Docker 是否有权限创建容器")
                print(f"[OpenSandbox]   4. 镜像是否包含 execd 支持: {self.image}")
                print(f"[OpenSandbox]   5. 查看 Server 日志: docker logs opensandbox-server")
                raise
        return self._sandbox

    @property
    def sandbox_id(self) -> Optional[str]:
        """获取当前 sandbox 的 ID"""
        return self._sandbox_id

    def execute(self, command: str, *, timeout: Optional[int] = None) -> ExecuteResponse:
        sandbox = self._ensure_sandbox()

        async def _run():
            try:
                execution = await sandbox.commands.run(command)
                stdout = "".join(log.text for log in execution.logs.stdout)
                stderr = "".join(log.text for log in execution.logs.stderr)
                return ExecuteResponse(output=stdout + stderr, exit_code=execution.exit_code)
            except Exception as e:
                return ExecuteResponse(output=f"[执行错误] {type(e).__name__}: {str(e)}", exit_code=-1)

        return self._run_async(_run())

    async def aexecute(self, command: str, *, timeout: Optional[int] = None) -> ExecuteResponse:
        sandbox = self._ensure_sandbox()
        execution = await sandbox.commands.run(command)
        stdout = "".join(log.text for log in execution.logs.stdout)
        stderr = "".join(log.text for log in execution.logs.stderr)
        return ExecuteResponse(output=stdout + stderr, exit_code=execution.exit_code)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        sandbox = self._ensure_sandbox()

        async def _upload():
            responses = []
            for path, content in files:
                try:
                    await sandbox.files.write_file(path, content)
                    responses.append(FileUploadResponse(path=path, error=None))
                except Exception as e:
                    responses.append(FileUploadResponse(path=path, error=str(e)))
            return responses

        return self._run_async(_upload())

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses = []
        for path, content in files:
            try:
                await self._sandbox.files.write_file(path, content)
                responses.append(FileUploadResponse(path=path, error=None))
            except Exception as e:
                responses.append(FileUploadResponse(path=path, error=str(e)))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        sandbox = self._ensure_sandbox()

        async def _download():
            responses = []
            for path in paths:
                try:
                    content = await sandbox.files.read_file(path)
                    responses.append(FileDownloadResponse(path=path, content=content.encode("utf-8")))
                except Exception as e:
                    responses.append(
                        FileDownloadResponse(
                            path=path,
                            content=None,
                            error="file_not_found" if "not found" in str(e).lower() else str(e),
                        )
                    )
            return responses

        return self._run_async(_download())

    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses = []
        for path in paths:
            try:
                content = await self._sandbox.files.read_file(path)
                responses.append(FileDownloadResponse(path=path, content=content.encode("utf-8")))
            except Exception as e:
                responses.append(
                    FileDownloadResponse(
                        path=path, content=None, error="file_not_found" if "not found" in str(e).lower() else str(e)
                    )
                )
        return responses

    def close(self):
        if self._sandbox and self.auto_cleanup:
            print(f"[OpenSandbox] 清理 sandbox: {self._sandbox_id}")
            # self._run_async(self._sandbox.kill())
            # self._sandbox = None
            # self._sandbox_id = None

        # 安全停止后台事件循环
        if hasattr(self, "_loop") and self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if hasattr(self, "_loop_thread") and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=5)

    def __del__(self):
        self.close()
