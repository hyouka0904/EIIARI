"""Stationary reconnect and offline return-route preparation. Python 3.6+."""
import argparse
import csv
import http.client
import json
import math
import ssl
import subprocess
import time
from urllib.parse import urlsplit


def wifi_state(interface):
    """Read the existing managed link without changing the rover AP."""
    try:
        result = subprocess.run(["iw", "dev", interface, "link"], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"
    if result.returncode == 0:
        if result.stdout.startswith(b"Connected to "):
            return "associated"
        if result.stdout.startswith(b"Not connected."):
            return "disconnected"
    return "unavailable"


def probe(url, timeout):
    """Check the explicitly configured HTTPS Studio service."""
    connection = http.client.HTTPSConnection(
        url.hostname, url.port, timeout=timeout, context=ssl.create_default_context()
    )
    try:
        connection.request("GET", url.path, headers={"Cache-Control": "no-cache"})
        response = connection.getresponse()
        if response.status == 200 and json.loads(response.read(128)) == {"status": "ok"}:
            return True, "base_service_reachable"
        return False, "unexpected_base_response"
    except (OSError, http.client.HTTPException, ValueError) as error:
        return False, type(error).__name__
    finally:
        connection.close()


def return_route(filename):
    """Reverse a continuous Studio search trajectory in its original frame."""
    points = []
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"t", "x", "y", "odo_ok"}.issubset(reader.fieldnames or ()):
            raise ValueError("invalid Studio trajectory header")
        previous = None
        for row in reader:
            t, x, y = (float(row[key]) for key in ("t", "x", "y"))
            if not all(math.isfinite(value) for value in (t, x, y)):
                raise ValueError("non-finite trajectory entry")
            if previous is not None and t <= previous:
                raise ValueError("trajectory timestamps must increase")
            # Studio bootstraps visual odometry on the first camera frame.
            if row["odo_ok"] != "1" and not (
                not points and row["odo_ok"] == "0" and x == y == 0.0
            ):
                raise ValueError("trajectory contains an odometry failure")
            points.append([x, y])
            previous = t
    if len(points) < 2 or not any(point != points[0] for point in points[1:]):
        raise ValueError("trajectory has no recorded displacement")
    return list(reversed(points))


def emit(state, **fields):
    print(json.dumps(dict(fields, state=state), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-health-url", help="Trusted base HTTPS URL ending in /healthz")
    parser.add_argument("--wifi-interface", default="wlan0")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--trajectory", help="Studio search trajectory.csv")
    parser.add_argument("--confirm-endpoints", action="store_true",
                        help="Attest that the log starts at base and ends at the current rover pose")
    args = parser.parse_args()
    if not 1 <= args.attempts <= 30:
        parser.error("--attempts must be between 1 and 30")
    emit("wifi_observed", interface=args.wifi_interface, association=wifi_state(args.wifi_interface))
    if args.base_health_url:
        try:
            url = urlsplit(args.base_health_url)
            if (url.scheme != "https" or not url.hostname or url.username is not None
                    or url.path != "/healthz" or url.query or url.fragment
                    or url.port == 0):
                raise ValueError
        except ValueError:
            parser.error("--base-health-url must be a trusted https://host[:port]/healthz URL")
        for attempt in range(1, args.attempts + 1):
            ok, reason = probe(url, timeout=3)
            emit("link_confirmed" if ok else "link_probe_failed", attempt=attempt, reason=reason)
            if ok:
                return 0
            if attempt < args.attempts:
                time.sleep(2)
    else:
        emit("link_unknown", reason="base_endpoint_missing")

    if args.trajectory and args.confirm_endpoints:
        try:
            points = return_route(args.trajectory)
        except (OSError, ValueError, TypeError) as error:
            emit("hold", reason=str(error))
            return 2
        emit("route_prepared", frame="studio_session_origin", waypoints_xy_m=points,
             motion="issued_no_commands")
        return 0
    emit("hold", reason="return_trajectory_or_endpoint_confirmation_missing")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
