"""Ownership survives engine restarts. A live PEER command never joins the request FIFO."""
import json
import queue
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

UUID = "GPU-12345678-9abc-def0-1234-56789abcdef0"
BUS = "0000:0a:00.0"


class PeerRoute(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok")
        self.engine.peers = self.command
        self.engine.alive = lambda: self.running
        self.engine.restart = self.restart
        self.engine.close = self.engine.unload = self.unload
        self.restart()
        self.service = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).parents[1] / "chat_template.jinja"))
        httpd = serve(self.service, port=0)
        self.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/peers"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

    def restart(self, **kw):
        self.running, self.state, self.device = True, "active", 1

    def unload(self):
        self.running = False

    def command(self, action="status", target="*", reserve=None):
        self.last = (action, target, reserve)
        if target not in ("*", UUID, BUS, str(self.device)):
            raise ValueError("unknown peer")
        state = {"drain": "drained", "attach": "filling"}.get(action, self.state)
        changed = state != self.state
        self.state = state
        return {"changed": changed, "peers": [{"state": state, "device": self.device, "uuid": UUID, "pci_bus_id": BUS}]}

    def call(self, body=None, code=200):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=5)
        except urllib.error.HTTPError as error:
            resp = error
        with resp:
            self.assertEqual(resp.code, code)
            return json.load(resp)

    def test_mid_request_and_idempotence(self):
        with self.service.fifo:
            self.assertEqual(self.call(), self.call({"action": "status"}))
            self.assertTrue(self.call({"action": "drain", "uuid": UUID.upper()})["changed"])
            self.assertFalse(self.call({"action": "drain", "device": 1})["changed"])
            self.assertTrue(self.call({"action": "attach", "pci_bus_id": "0000" + BUS.upper(), "reserve_mib": 700})["changed"])
            self.assertEqual(self.last, ("attach", BUS, 700))
            self.assertFalse(self.call({"action": "attach", "device": None, "reserve_mib": None})["changed"])
            self.assertEqual(self.last, ("attach", "*", None))

    def test_reload_and_wake_use_physical_identity(self):
        self.device = 2
        self.call({"action": "drain", "device": 2})
        self.service.swap_out()
        self.assertEqual(self.call()["peers"], [])
        self.service.load()
        self.assertTrue(self.engine.peer_start_drained)
        self.assertEqual(self.last, ("drain", UUID, None))
        self.engine.asleep = True
        self.engine.restore_s = 0
        self.engine.wake = lambda **kw: setattr(self.engine, "asleep", False)
        self.call({"action": "attach", "pci_bus_id": BUS})
        self.service.load()
        self.assertEqual(self.state, "filling")
        self.service.swap_out()
        self.assertTrue(self.call({"action": "drain"})["changed"])
        self.assertFalse(self.call({"action": "drain"})["changed"])
        self.service.load()
        self.assertEqual(self.state, "drained")
        self.call({"action": "attach", "uuid": UUID})
        self.service.swap_out()
        self.service.load()
        self.assertEqual(self.state, "active")

    def test_owner_releases_while_the_process_starts(self):
        self.service.swap_out()
        self.call({"action": "drain", "uuid": UUID})

        def start(**kw):
            self.assertTrue(self.engine.peer_start_drained)
            self.call({"action": "attach", "uuid": UUID})
            self.restart()
            self.state = "drained"

        self.engine.restart = start
        self.service.load()
        self.assertEqual(self.state, "filling")

    def test_validation_never_widens_to_all(self):
        for bad in ({"device": False}, {"device": -1}, {"device": 1, "uuid": UUID}, {"uuid": UUID + "\nSTOP"},
                    {"pci_bus_id": ""}, {"gpu": 2}, {"reserve_mib": 5}):
            self.call({"action": "drain", **bad}, 400)
        for bad in (-1, 0.5, True, 2**64):
            self.call({"action": "attach", "reserve_mib": bad}, 400)
        self.call({}, 400)
        self.call({"action": "drain", "device": 2}, 409)
        self.assertEqual(self.state, "active")

    def test_no_peer_and_engine_errors(self):
        del self.engine.peers
        self.assertEqual(self.call()["peers"], [])
        self.call({"action": "drain"})
        for exc, code in ((ValueError("host full"), 409), (TimeoutError("timeout"), 504), (EngineDied("dead"), 503)):
            self.engine.peers = lambda *a: (_ for _ in ()).throw(exc)
            self.call({"action": "drain"}, code)
        self.service.swap_out()
        with self.assertRaises(EngineStartError):
            self.service.load()
        self.assertFalse(self.running)


class PeerPipe(unittest.TestCase):
    def test_interleaving_and_late_ticket(self):
        engine = ProcessEngine("no-process", [], lazy=True)
        sent = []
        engine.lines, engine.prompt_q, engine.trace_q = queue.Queue(), queue.Queue(), queue.Queue()
        engine.slot_q, engine.wlock, engine.ended = [], threading.Lock(), False
        engine.proc = SimpleNamespace(poll=lambda: None, stdin=SimpleNamespace(write=sent.append, flush=lambda: None),
                                      stdout=iter(["T 1\n", "PEER 1 ERR old\n", "TRACE path=ok\n",
                                                   'PEER 2 {"changed":true}\n', "T 2\n", "PEER 3 ERR host full\n"]))
        with self.assertRaises(TimeoutError):
            engine.peers(timeout=0.01)
        engine._pump()
        engine.ended = False
        self.assertTrue(engine.peers("drain", UUID)["changed"])
        self.assertEqual(sent[-1], f"PEER 2 drain {UUID} -1\n")
        self.assertEqual(engine.trace_q.get_nowait(), "TRACE path=ok\n")
        self.assertEqual([engine.lines.get_nowait() for _ in range(3)], ["T 1\n", "T 2\n", None])
        with self.assertRaisesRegex(ValueError, "host full"):
            engine.peers()
        with self.assertRaises(EngineDied):
            engine.peers()
