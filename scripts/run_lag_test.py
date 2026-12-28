"""Freeze the predicted changes in R, then compare them with the withheld data.

    python scripts/run_lag_test.py freeze  campaign.toml prediction.json
    python scripts/run_lag_test.py compare campaign.toml prediction.json

examples/campaign/ holds a synthetic campaign to try it on.
"""
import argparse
import json
import sys

from thermoflux.lag_test import compare, freeze, load_campaign


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("freeze", "compare"))
    p.add_argument("campaign")
    p.add_argument("prediction")
    a = p.parse_args()
    campaign = load_campaign(a.campaign)
    try:
        result = (freeze if a.step == "freeze" else compare)(campaign, a.prediction)
    except (FileExistsError, FileNotFoundError, RuntimeError) as error:
        sys.exit(f"stopped: {error}")
    if result["synthetic"]:
        print("SYNTHETIC DATA. This is a trial of the software, not a result.")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
