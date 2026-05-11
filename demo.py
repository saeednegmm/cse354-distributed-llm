"""Single-take demo runner for the screen recording.

Prints large section banners, runs the in-process pipeline, then the
fault-tolerance scenario, with short pauses so a viewer can read the
output before the next section starts.

Usage:
    python demo.py            # simulated workload (fast, ~15s)
    python demo.py --real     # adds a real-LLM proof segment at the end
                              # requires `pip install -r requirements.txt`
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def banner(title: str, subtitle: str = "") -> None:
    line = "#" * 78
    print()
    print(line)
    print(f"#  {title}".ljust(77) + "#")
    if subtitle:
        print(f"#  {subtitle}".ljust(77) + "#")
    print(line)
    print(flush=True)
    sys.stdout.flush()


def run(cmd: list[str]) -> None:
    env = os.environ.copy()
    env.setdefault("SIM_INFERENCE_S", "0.05")
    env["PYTHONPATH"] = HERE
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.check_call(cmd, cwd=HERE, env=env)


def pause(seconds: float) -> None:
    time.sleep(seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true",
                        help="Add a real-LLM proof segment at the end "
                             "(requires transformers + torch installed).")
    args = parser.parse_args()

    banner(
        "DISTRIBUTED LLM INFERENCE  --  CSE354 PROJECT DEMO",
        "Scheduler + load balancer + workers + RAG + fault tolerance",
    )
    pause(2.0)

    banner(
        "DEMO 1 of 3  --  IN-PROCESS PIPELINE  (synthetic load)",
        "500 user requests, 4 workers, least-connections load balancer",
    )
    pause(1.5)
    run([sys.executable, "-B", "main.py",
         "--users", "500", "--workers", "4",
         "--strategy", "least_connections"])
    pause(2.0)

    banner(
        "DEMO 2 of 3  --  FAULT TOLERANCE  (synthetic load)",
        "2000 requests, 4 workers; one worker is killed mid-test then revived",
    )
    pause(1.5)
    run([sys.executable, "-B", "run_failure_demo.py"])
    pause(2.0)

    if args.real:
        banner(
            "DEMO 3 of 3  --  REAL LLM  (no simulation)",
            "12 requests through real distilgpt2 + real RAG (sentence-transformers)",
        )
        pause(1.5)
        run([sys.executable, "-B", "run_real_llm_test.py"])
        pause(2.0)

    banner(
        "DEMO COMPLETE",
        "Metrics in results/  -  in_process.json, failure_demo.json"
        + (", real_llm.json" if args.real else ""),
    )


if __name__ == "__main__":
    main()
