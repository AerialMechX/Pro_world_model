'Check/enable the PX4 rate-setpoint publication needed for rate-interface tests.'
import argparse
from pathlib import Path
import re

import yaml

TOPIC = "/fmu/out/vehicle_rates_setpoint"
TYPE = "px4_msgs::msg::VehicleRatesSetpoint"

def configure(path: Path, write=False):
    source = path.read_text()
    document = yaml.safe_load(source)
    for entry in document.get("publications", []):
        if entry.get("topic") == TOPIC:
            if entry.get("type") != TYPE:
                raise ValueError(f"{TOPIC} has unexpected type {entry.get('type')}")
            return True
    if not write:
        return False
    replacement = f"publications:\n\n  - topic: {TOPIC}\n    type: {TYPE}\n"
    updated, count = re.subn(r"^publications:[ \t]*$", replacement, source, count=1, flags=re.MULTILINE)
    if count != 1:
        raise ValueError("could not find the publications section; no file changed")
    yaml.safe_load(updated)
    path.write_text(updated)
    return True

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--px4-dir", type=Path, default=Path.home() / "PX4-Autopilot")
    parser.add_argument("--write", action="store_true", help="add the publication if missing")
    args = parser.parse_args()
    path = args.px4_dir / "src/modules/uxrce_dds_client/dds_topics.yaml"
    present = configure(path, args.write)
    print(f"{TOPIC}: {'configured' if present else 'MISSING'} in {path}")
    if args.write:
        print("Rebuild the PX4 target before launching SITL.")
    return 0 if present else 1

if __name__ == "__main__":
    raise SystemExit(main())
