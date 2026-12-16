"""Command line: `rag-chatbot serve | ingest | eval`."""

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .config import Settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag-chatbot")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="run the API (uvicorn) on HOST:PORT")
    sub.add_parser("ingest", help="index the knowledge folder now, without the API")
    ev = sub.add_parser("eval", help="ask a running service the questions in a JSON file and grade the answers")
    ev.add_argument("questions", type=Path, nargs="?", default=Path("eval/questions.json"))
    ev.add_argument("--url", default="http://localhost:8095")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")
    elif args.command == "ingest":
        from .ingest import ingest
        from .models import embedder_from
        from .store import Store

        store = Store(settings.db_path)
        report = ingest(
            store,
            embedder_from(settings),
            settings.knowledge_dir,
            settings.chunk_max_chars,
            settings.chunk_overlap_chars,
        )
        print(json.dumps(asdict(report), indent=2))
        sys.exit(1 if report.failed else 0)
    elif args.command == "eval":
        sys.exit(run_eval(args.questions, args.url, settings.api_key))


def run_eval(path: Path, url: str, api_key: str) -> int:
    """Each case: {"question", "expect": [regex…] (all must match the answer) | "refuse": true, "source": doc?}.
    Checks retrieval (the expected document is among the passages) and the answer; reports latency."""
    import re

    import httpx

    cases = json.loads(path.read_text())
    headers = {"Authorization": f"Bearer {api_key}"}
    failures = 0
    with httpx.Client(base_url=url, headers=headers, timeout=120) as http:
        for case in cases:
            q = case["question"]
            r = http.post("/v1/retrieve", json={"question": q}).json()
            t0 = time.perf_counter()
            answer, first = "", None
            with http.stream("POST", "/v1/answer", json={"question": q}) as res:
                event = ""
                for line in res.iter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:") and event == "token":
                        first = first or time.perf_counter()
                        answer += json.loads(line[5:])["text"]
            total = time.perf_counter() - t0
            problems = []
            if case.get("refuse"):
                if r["relevant"] and not re.search(r"only answer questions|don't have that", answer):
                    problems.append("should have refused")
            else:
                problems += [f"missing /{p}/" for p in case.get("expect", []) if not re.search(p, answer, re.I)]
                if (src := case.get("source")) and src not in {p["doc"] for p in r["passages"]}:
                    problems.append(f"{src} not retrieved")
            failures += bool(problems)
            status = "FAIL" if problems else "PASS"
            ttft = f"{(first - t0) * 1000:.0f}" if first else "-"
            print(
                f"{status}  {q}\n      {answer.strip()[:200]}\n      first token {ttft} ms, total {total * 1000:.0f} ms"
                f"{'  — ' + '; '.join(problems) if problems else ''}"
            )
    print(f"\n{len(cases) - failures}/{len(cases)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    main()
