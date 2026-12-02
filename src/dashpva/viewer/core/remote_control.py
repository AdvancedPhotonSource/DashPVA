"""Local-socket command server that lets the DashPVA MCP server drive an open viewer."""

import inspect
import json
import logging
import os

from PyQt5.QtCore import QCoreApplication, QObject
from PyQt5.QtNetwork import QLocalServer

import dashpva.settings as app_settings


def _jsonable(value):
    return value.tolist() if hasattr(value, "tolist") else str(value)


class RemoteControlServer(QObject):
    """Serve newline-delimited JSON commands to a viewer over a user-only local socket.

    A request is ``{"cmd": name, "args": {...}}``; the reply is ``{"ok": true, "result": ...}``
    or ``{"ok": false, "error": "..."}``. Commands run on the GUI thread. ``commands`` is always
    available and lists every command with its docstring.

    Example::

        server = RemoteControlServer("WorkbenchWindow", {"ping": lambda: "pong"}, parent=window)
        server.start()                      # REMOTE_CONTROL_DIR / "WorkbenchWindow-<pid>.sock"
        server.handle(b'{"cmd": "ping"}')   # {"ok": True, "result": "pong"}
        server.stop()
    """

    def __init__(self, name, commands, parent=None):
        super().__init__(parent)
        self.commands = {"commands": self._list_commands, **commands}
        self.path = app_settings.REMOTE_CONTROL_DIR / f"{name}-{os.getpid()}.sock"
        self._buffers = {}
        self._server = QLocalServer(self)
        self._server.setSocketOptions(QLocalServer.UserAccessOption)
        self._server.newConnection.connect(self._on_new_connection)

    def start(self) -> bool:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        QLocalServer.removeServer(str(self.path))
        if self._server.listen(str(self.path)):
            return True
        logging.getLogger(__name__).warning(
            f"Remote control socket failed at {self.path} ({len(str(self.path))} chars, Unix limit ~104): "
            f"{self._server.errorString()}")
        return False

    def stop(self) -> None:
        self._server.close()
        QLocalServer.removeServer(str(self.path))

    def handle(self, line: bytes) -> dict:
        try:
            request = json.loads(line)
            command = self.commands.get(request.get("cmd"))
            if command is None:
                return {"ok": False, "error": f"unknown command {request.get('cmd')!r}; call 'commands'"}
            return {"ok": True, "result": command(**request.get("args", {}))}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _list_commands(self):
        """List the commands this viewer accepts, with their arguments and descriptions."""
        return {name: {"signature": f"{name}{inspect.signature(fn)}", "doc": (fn.__doc__ or "").strip()}
                for name, fn in self.commands.items()}

    def _on_new_connection(self):
        while self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()
            self._buffers[socket] = b""
            socket.readyRead.connect(lambda s=socket: self._on_ready_read(s))
            socket.disconnected.connect(lambda s=socket: self._on_disconnected(s))

    def _on_ready_read(self, socket):
        self._buffers[socket] += bytes(socket.readAll())
        while b"\n" in self._buffers[socket]:
            line, self._buffers[socket] = self._buffers[socket].split(b"\n", 1)
            socket.write(json.dumps(self.handle(line), default=_jsonable).encode() + b"\n")
            socket.flush()

    def _on_disconnected(self, socket):
        self._buffers.pop(socket, None)
        socket.deleteLater()


def attach_remote_control(window, commands):
    """Serve ``commands`` for ``window`` until the app quits; returns the server, or None if the socket failed.

    BaseWindow viewers override ``remote_commands()`` instead. Other windows call this at the end of ``__init__``.

    Example::

        self._remote_control = attach_remote_control(self, {"get_state": self.get_state})
    """
    server = RemoteControlServer(type(window).__name__, commands, parent=window)
    if not server.start():
        return None
    QCoreApplication.instance().aboutToQuit.connect(server.stop)
    return server
