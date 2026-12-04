"""Paper operations alerts. The optional receiver URL is local configuration."""

import json
import os
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen


def alert(strategy: str, cycle: str, problems: list[str]) -> None:
    payload = {"event": "paper_cycle_failed", "strategy": strategy,
               "cycle": cycle, "problems": problems}
    body = json.dumps(payload)
    print(f"PAPER ALERT: {body}", file=sys.stderr, flush=True)
    url = os.environ.get("QM_PAPER_ALERT_URL")
    if url:
        try:
            req = Request(url, data=body.encode(), headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=5) as response:
                if not 200 <= response.status < 300:
                    raise ValueError("receiver did not acknowledge the request")
        except (OSError, URLError, ValueError):
            # Never echo the URL: webhook URLs can themselves contain credentials.
            print("PAPER ALERT DELIVERY FAILED; check the receiver.", file=sys.stderr)
