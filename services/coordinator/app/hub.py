"""FL data plane: a TCP server that long-lived client services connect to (and reconnect to after a crash).

Wire format: see flcore.wire. Reader threads push client updates into one queue; the session runner
(session.py) consumes it. When a client (re)connects while a session is running, it is immediately
handed the current session description so that a restarted container rejoins without any manual step.
"""
import logging
import queue
import socket
import threading
import time
from collections import deque

from flcore import wire

log = logging.getLogger("hub")


class Hub:
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.conns, self.inbox = {}, queue.Queue()
        self.events = deque(maxlen=300)         # connected / disconnected, with the session round
        self.session_msg = None                 # dict of arrays describing the running session
        self.round = 0
        self._t0 = time.time()
        self._lock = threading.Lock()
        self._sock = None

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self):
        self._sock = socket.create_server((self.host, self.port), reuse_port=False)
        threading.Thread(target=self._acceptor, daemon=True, name="hub-acceptor").start()
        log.info("FL hub listening on %s:%d", self.host, self.port)

    def _note(self, kind, cid):
        self.events.append({"t": round(time.time() - self._t0, 2), "round": self.round, "event": kind, "client": cid})

    def _acceptor(self):
        while True:
            try:
                sock, addr = self._sock.accept()
                sock.settimeout(5)
                hello, _ = wire.recv(sock)
                sock.settimeout(None)
                cid = int(hello["id"])
                assert str(hello["type"]) == "hello"
            except (OSError, ConnectionError, KeyError, AssertionError, ValueError) as e:
                log.warning("rejected a connection: %s", e)
                continue
            with self._lock:
                old = self.conns.get(cid)
                self.conns[cid] = sock
                msg = self.session_msg
            if old is not None:
                try:
                    old.close()
                except OSError:
                    pass
            self._note("connected", cid)
            log.info("client %d connected from %s (round %d)", cid, addr[0], self.round)
            if msg is not None:  # a session is running: bring the (re)started client up to date
                try:
                    wire.send(sock, "session", **msg)
                except OSError:
                    pass
            threading.Thread(target=self._reader, args=(cid, sock), daemon=True, name=f"hub-reader-{cid}").start()

    def _reader(self, cid, sock):
        try:
            while True:
                msg, size = wire.recv(sock)
                self.inbox.put((cid, msg, size))
        except (OSError, ConnectionError, ValueError):
            with self._lock:
                if self.conns.get(cid) is sock:
                    del self.conns[cid]
                    gone = True
                else:
                    gone = False
            if gone:
                self._note("disconnected", cid)
                log.warning("client %d disconnected (round %d)", cid, self.round)

    # ---- helpers for the session runner ----------------------------------------------------
    def connected(self):
        with self._lock:
            return sorted(self.conns)

    def send(self, cid, type, **arrays):
        with self._lock:
            sock = self.conns.get(cid)
        if sock is None:
            raise OSError("not connected")
        return wire.send(sock, type, **arrays)

    def broadcast(self, type, **arrays):
        sent = 0
        for cid in self.connected():
            try:
                sent += self.send(cid, type, **arrays)
            except OSError:
                pass
        return sent

    def drain(self):
        while True:
            try:
                self.inbox.get_nowait()
            except queue.Empty:
                return
