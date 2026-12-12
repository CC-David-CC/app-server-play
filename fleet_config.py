"""Load the client allowlist, trusted relay paths and synthetic checkpoint readers."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import tomllib

EXAMPLE = Path(__file__).with_name("fleet.example.toml")
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")


@dataclass(frozen=True)
class Fleet:
    clients: frozenset[str]
    relays: dict[tuple[str, str], str]
    readers: dict[str, frozenset[str]]

    def ssh(self, origin, target, arguments, *, interactive=False):
        """Run only the installed qtree. A relay uses its own SSH credentials."""
        if origin not in self.clients or target not in self.clients or origin == target:
            raise ValueError("Choose another configured Surface")
        ssh = [
            "ssh", "-t" if interactive else "-T", "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no",
            "-o", "ConnectTimeout=10",
        ]
        remote = 'exec "$HOME/.local/bin/qtree" ' + shlex.join(arguments)
        command = [*ssh, target, remote]
        relay = self.relays.get((origin, target))
        if relay:
            command = [*ssh, relay, "exec " + shlex.join(command)]
        return command


def names(values):
    if (
        not isinstance(values, list)
        or any(not isinstance(v, str) or not NAME.fullmatch(v) for v in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("Expected unique SSH aliases without spaces or options")
    return frozenset(values)


def load(path=None):
    if path is None:
        default = (
            Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
            / "qtree/fleet.toml"
        )
        path = os.getenv("QTREE_CONFIG", default if default.exists() else EXAMPLE)
    with Path(path).open("rb") as stream:
        settings = tomllib.load(stream)
    if set(settings) - {"clients", "relay", "readers"}:
        raise ValueError("Unknown fleet setting")
    clients = names(settings.get("clients", []))
    relays = {}
    routes = settings.get("relay", [])
    if not isinstance(routes, list):
        raise ValueError("Expected an array of relay tables")
    for route in routes:
        if not isinstance(route, dict) or set(route) != {"source", "target", "via"}:
            raise ValueError("A relay needs source, target and via")
        if not names(list(route.values())) <= clients:
            raise ValueError("Relay hosts must all be configured clients")
        pair = (route["source"], route["target"])
        if pair in relays:
            raise ValueError("Duplicate relay")
        relays[pair] = route["via"]
    readers = settings.get("readers", {})
    if not isinstance(readers, dict):
        raise ValueError("Expected a table of readers")
    names(list(readers))
    readers = {host: names(kinds) for host, kinds in readers.items()}
    if any(not kinds or not kinds <= {"gpu", "cpu"} for kinds in readers.values()):
        raise ValueError("Checkpoint readers must be cpu or gpu")
    return Fleet(clients, relays, readers)
