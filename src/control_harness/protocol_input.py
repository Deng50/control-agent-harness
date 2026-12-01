"""Read the worker request and poll the same pipe at cooperative cancellation points."""
import json
import os


def _poll_reader(fd):
    if os.name == "nt":
        import ctypes
        import msvcrt
        import stat
        from ctypes import wintypes

        if stat.S_ISREG(os.fstat(fd).st_mode):
            return lambda: os.read(fd, 65536)
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
        peek.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                         ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                         ctypes.POINTER(wintypes.DWORD)]
        peek.restype = wintypes.BOOL

        def read_available():
            size = wintypes.DWORD()
            if not peek(handle, None, 0, None, ctypes.byref(size), None):
                error = ctypes.get_last_error()
                if error in (109, 233):  # ERROR_BROKEN_PIPE / ERROR_PIPE_NOT_CONNECTED
                    return b""
                raise ctypes.WinError(error)
            return os.read(fd, min(size.value, 65536)) if size.value else None
    else:
        import select

        def read_available():
            return os.read(fd, 65536) if select.select([fd], [], [], 0)[0] else None

    return read_available


class ProtocolInput:
    """The Host holds stdin open throughout model imports, simulation and training."""
    def __init__(self, fd):
        self.fd = fd
        self.pending = bytearray()
        self.read_available = _poll_reader(fd)
        self.stopped = False

    def request(self):
        # Keep any cancellation received in the same native read as the request.
        header = bytearray()
        while True:
            chunk = os.read(self.fd, 65536)
            if not chunk:
                break
            prefix, separator, suffix = chunk.partition(b"\n")
            header.extend(prefix)
            if separator:
                self.pending.extend(suffix)
                break
        return header.decode("utf-8")

    def cancelled(self):
        # A blocked background stdin read during a lazy native-library import
        # can hang the Windows worker. No other thread reads this handle.
        while not self.stopped:
            while b"\n" in self.pending:
                line, _, self.pending = self.pending.partition(b"\n")
                try:
                    command = json.loads(line)
                except ValueError:
                    self.stopped = True
                    return True
                if not isinstance(command, dict) or command.get("command") == "cancel":
                    self.stopped = True
                    return True
            chunk = self.read_available()
            if chunk is None:
                break
            if not chunk:
                self.stopped = True  # The owning Host closed its pipe.
                break
            self.pending.extend(chunk)
        return self.stopped
