"""Live peer ownership. The router shares one policy across models and their process lifetimes."""
import re
import threading

from serve.engine.errors import EngineDied, EngineStartError


def peer_request(req):
    action = req.get("action")
    if action not in ("status", "drain", "attach"):
        raise ValueError("action must be status, drain or attach")
    if req.keys() - {"action", "device", "uuid", "pci_bus_id", "reserve_mib"}:
        raise ValueError("unknown peer request field")
    device, uuid, bus = req.get("device"), req.get("uuid"), req.get("pci_bus_id")
    if sum(x is not None for x in (device, uuid, bus)) > 1:
        raise ValueError("select one peer by device, uuid or pci_bus_id")
    if device is not None and (type(device) is not int or device < 0):
        raise ValueError("device must be a non-negative engine ordinal")
    if uuid is not None:
        if not isinstance(uuid, str) or not re.fullmatch(r"GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}", uuid, re.I | re.A):
            raise ValueError("invalid GPU uuid")
        uuid = "GPU-" + uuid[4:].lower()
    if bus is not None:
        if not isinstance(bus, str) or not re.fullmatch(r"(?:0000)?[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]", bus, re.I | re.A):
            raise ValueError("invalid pci_bus_id")
        bus = bus[-12:].lower()
    reserve = req.get("reserve_mib")
    if reserve is not None and (action != "attach" or type(reserve) is not int or not 0 <= reserve <= (2**64 - 1) >> 20):
        raise ValueError("reserve_mib must be a non-negative whole number of MiB for attach")
    return action, uuid or bus or (str(device) if device is not None else "*"), reserve


class PeerPolicy:
    def __init__(self):
        self.lock = threading.Lock()
        self.drained = False
        self.exceptions = set()
        self.aliases = {}
        self.controlled = False

    def _identify(self, peers):
        # Resolve ordinals only against the current engine. Remember physical identities across reloads.
        ids = {}
        for peer in peers:
            uuid = peer["uuid"]
            bus = peer["pci_bus_id"].lower()
            self.aliases[bus] = uuid
            ids[str(peer["device"])] = uuid
            for key in (bus, str(peer["device"])):
                if key in self.exceptions:
                    self.exceptions.remove(key)
                    self.exceptions.add(uuid)
        return ids

    def request(self, service, action, target, reserve):
        with self.lock:
            loaded = service is not None and service.loaded() and not getattr(service.engine, "asleep", False)
            answer = {"changed": False, "peers": []}
            if loaded and hasattr(service.engine, "peers"):
                answer = service.engine.peers(action, target, reserve)
            peers = answer["peers"]
            ids = self._identify(peers)
            if action != "status":
                self.controlled = True
                drain = action == "drain"
                if target == "*":
                    changed = self.drained != drain or bool(self.exceptions)
                    self.drained = drain
                    self.exceptions.clear()
                else:
                    key = ids.get(target, self.aliases.get(target, target))
                    changed = (key in self.exceptions) != (self.drained != drain)
                    if drain != self.drained:
                        self.exceptions.add(key)
                    else:
                        self.exceptions.discard(key)
                if not peers:
                    answer["changed"] = changed
            return {"model": service.model if service else None, "loaded": bool(loaded), **answer}

    def before_start(self, engine):
        if not hasattr(engine, "peers"):
            return False
        with self.lock:
            engine.peer_start_drained = self.drained or bool(self.exceptions)
            return engine.peer_start_drained

    def restore(self, engine, *, reconcile=False, wake=False):
        with self.lock:
            # When the last lease ended during sleep, a suspended peer still needs an attach.
            if not hasattr(engine, "peers") or not (reconcile or self.drained or self.exceptions or (wake and self.controlled)):
                return
            try:
                peers = engine.peers()["peers"]
                self._identify(peers)
                for peer in peers:
                    drain = self.drained != (peer["uuid"] in self.exceptions)
                    if drain != (peer["state"] == "drained"):
                        engine.peers("drain" if drain else "attach", peer["uuid"])
            except (EngineDied, ValueError, TimeoutError) as exc:
                engine.close()
                raise EngineStartError(f"cannot restore peer ownership ({exc})") from exc
