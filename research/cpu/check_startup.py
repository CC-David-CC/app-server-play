"""Read-only boot and loopback checks for already installed PCC CPU readers."""

import argparse
import http.client
import os
from pathlib import Path
import subprocess


def output(*args):
    return subprocess.check_output(args, text=True, timeout=10).strip()


def properties(unit, *names):
    rows = output("systemctl", "--user", "show", unit, "-p", ",".join(names))
    return dict(row.split("=", 1) for row in rows.splitlines())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def listener(port, slot):
    # Direct loopback connection. Never use a proxy or a metered request.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", "/internal/pcc-ram", body=b"")
        reply = conn.getresponse()
        require(reply.status == 401 and reply.getheader("X-PCC-Slot") == slot,
                f"Unexpected worker response on port {port}")
    finally:
        conn.close()


def check_table(unit, table):
    deps = properties(unit, "Requires", "After")
    require(all(table in deps[key].split() for key in ("Requires", "After")),
            f"{unit} must require and wait for {table}")
    state = properties(table, "Type", "RemainAfterExit", "ActiveState", "SubState",
                       "Result", "NeedDaemonReload")
    require(state == {"Type": "oneshot", "RemainAfterExit": "yes", "ActiveState": "active",
                      "SubState": "exited", "Result": "success", "NeedDaemonReload": "no"},
            f"{table} has not completed successfully or needs a reload")


def check(unit, table=None):
    state = properties(unit, "UnitFileState", "ActiveState", "SubState", "WantedBy",
                       "MainPID", "Restart", "RestartUSec", "StartLimitIntervalUSec",
                       "NeedDaemonReload", "NRestarts", "WorkingDirectory")
    require(state["UnitFileState"] == "enabled" and "default.target" in state["WantedBy"].split(),
            f"{unit} is missing its persistent default.target dependency")
    require(state["ActiveState"] == "active" and state["SubState"] == "running"
            and state["NeedDaemonReload"] == "no", f"{unit} is down or needs a reload")
    require(state["Restart"] in ("on-failure", "always") and state["StartLimitIntervalUSec"] == "0",
            f"{unit} might stop retrying after startup failure")
    if table:
        check_table(unit, table)
    proc = Path("/proc") / str(int(state["MainPID"]))
    args = (proc / "cmdline").read_bytes().split(b"\0")
    require((proc / "cwd").resolve() == Path(state["WorkingDirectory"]).resolve()
            and any(os.path.basename(arg) == b"pcc_service.py" for arg in args),
            f"{unit} is running an unexpected process")
    # Keep only the two identifiers needed for the local probe. Never log the environment.
    env = dict(item.split(b"=", 1) for item in (proc / "environ").read_bytes().split(b"\0")
               if item.startswith((b"PCC_METER_SLOT=", b"PCC_CPU_PORT=")))
    port = int(env[b"PCC_CPU_PORT"])
    slot = env[b"PCC_METER_SLOT"].decode()
    listener(port, slot)
    require(properties(unit, "MainPID")["MainPID"] == state["MainPID"],
            f"{unit} restarted during probe")
    print(f"{unit} enabled, running and requires authentication on {port}, "
          f"retry delay {state['RestartUSec']}, automatic restarts {state['NRestarts']}")
    return port, slot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, required=True, help="expected number of CPU readers")
    parser.add_argument("--retired", nargs="+", default=[], help="units that must remain masked")
    parser.add_argument("--table", help="required oneshot service that builds a shared RAM table")
    args = parser.parse_args()
    if args.slots < 1:
        parser.error("at least one reader is required")
    require(output("loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value") == "yes",
            "User manager requires interactive login")
    for unit in args.retired:
        state = properties(unit, "LoadState", "UnitFileState", "ActiveState")
        require(state["LoadState"] == state["UnitFileState"] == "masked"
                and state["ActiveState"] == "inactive", f"{unit} is active or can start")
    ports, slots = zip(*(check(f"pcc-continuation-{i + 1}.service", args.table)
                         for i in range(args.slots)))
    require(len(set(ports)) == len(set(slots)) == args.slots, "Repeated port or meter identity")
    print(f"Boot without login enabled, {len(args.retired)} retired units inactive and masked")
    if args.table:
        print(f"All {args.slots} readers require and wait for {args.table}, currently successful")


if __name__ == "__main__":
    main()
