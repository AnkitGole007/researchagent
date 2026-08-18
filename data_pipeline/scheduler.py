"""
data_pipeline/scheduler.py
Daily pipeline wrapper: fetch → build index.

Cron usage (Unix/macOS):
    0 2 * * * cd /repo && python data_pipeline/scheduler.py >> logs/pipeline.log 2>&1

Windows Task Scheduler: point to this script with the project root as working directory.
"""
import argparse
import os
import json
import logging
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv

# Ensure project root is on sys.path when run as a script
_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

# Load environment variables early (e.g. for R2 sync credentials)
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def run_command(cmd, label):
    """Run a shell command and exit on failure."""
    logger.info("--- %s ---", label)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        logger.error("%s failed (exit code %d)", label, result.returncode)
        sys.exit(result.returncode)


_META_LOCAL_PATH = "data_pipeline/build_meta.json"
_META_R2_KEY = "corpus/build_meta.json"


def _r2_client():
    import boto3
    from botocore.config import Config
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("R2_ENDPOINT"),
        aws_access_key_id=os.getenv("R2_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY"),
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )


def pull_build_meta_from_r2():
    """
    F14: download the R2 copy of build_meta.json to the local working path before
    reading it for the "what's due" decision below. GitHub Actions checks out a
    fresh repo every run, so the local file was never actually persistent state
    on CI -- that's what the git commit-back step existed to fake. R2 is the one
    real copy; read it, don't reconstruct it from a git history round trip.
    """
    bucket = os.getenv("R2_BUCKET")
    if not bucket:
        logger.info("R2_BUCKET not set. Skipping build_meta.json pull -- using local copy as-is.")
        return
    try:
        s3 = _r2_client()
        obj = s3.get_object(Bucket=bucket, Key=_META_R2_KEY)
        os.makedirs(os.path.dirname(_META_LOCAL_PATH), exist_ok=True)
        with open(_META_LOCAL_PATH, "wb") as fh:
            fh.write(obj["Body"].read())
        logger.info("build_meta.json pulled from R2.")
    except Exception as exc:
        logger.warning("Could not pull build_meta.json from R2 (%s) -- using local copy as-is.", exc)


def push_build_meta_to_r2():
    """Upload the local (just-updated) build_meta.json to R2 -- the one copy the
    app and the next scheduler run both read. Replaces the old rclone sync so
    the pipeline no longer needs rclone installed/configured at all."""
    bucket = os.getenv("R2_BUCKET")
    if not bucket:
        logger.info("R2_BUCKET not set. Skipping build_meta.json push.")
        return
    if not os.path.exists(_META_LOCAL_PATH):
        logger.warning("%s does not exist locally -- nothing to push.", _META_LOCAL_PATH)
        return

    logger.info("--- Pushing build_meta.json to R2 ---")
    try:
        s3 = _r2_client()
        with open(_META_LOCAL_PATH, "rb") as fh:
            s3.put_object(Bucket=bucket, Key=_META_R2_KEY, Body=fh.read(), ContentType="application/json")
        logger.info("build_meta.json pushed to R2.")
    except Exception as exc:
        logger.error("build_meta.json push to R2 failed: %s", exc)


def run() -> None:
    """Orchestrate the data pipeline based on selected mode."""
    parser = argparse.ArgumentParser(description="ResearchAgent Pipeline Scheduler")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["arxiv", "s2", "refresh", "engagement", "cohort-stats", "sync", "all"],
        default="all",
        help="Pipeline mode: 'arxiv' (scout+index), 's2' (enrich+index), 'refresh' (OpenAlex), 'engagement' (GitHub/HN), 'cohort-stats' (Moneyball percentile cohorts), 'sync' (r2 only), or 'all' (default)",
    )
    parser.add_argument("--full", action="store_true", help="Pass --full to ingestion and build scripts")
    parser.add_argument("--days", type=int, default=15, help="Days to look back for arXiv scout (default: 15)")
    parser.add_argument("--refresh-limit", type=int, default=5000, help="Per-run row cap for the OpenAlex refresh pass (default: 5000)")
    args = parser.parse_args()

    # F14: sync the local working copy from R2 before anything below reads it --
    # R2 is the durable copy; the local file is scratch space for this run.
    pull_build_meta_from_r2()

    # Determine what to run
    run_arxiv = False
    run_s2 = False
    run_refresh = False
    run_engagement = False
    run_cohort_stats = False
    run_sync = False

    if args.mode == "arxiv":
        run_arxiv = True
    elif args.mode == "s2":
        run_s2 = True
    elif args.mode == "refresh":
        run_refresh = True
    elif args.mode == "engagement":
        run_engagement = True
    elif args.mode == "cohort-stats":
        run_cohort_stats = True
    elif args.mode == "sync":
        run_sync = True
    else: # mode == "all"
        # Automated frequency logic
        meta_path = "data_pipeline/build_meta.json"

        last_arxiv = None
        last_s2 = None
        last_refresh = None
        last_engagement = None
        last_cohort_stats = None

        def _parse_ts(meta: dict, key: str):
            ts = meta.get(key)
            if not ts:
                return None
            ts = ts.replace("Z", "+00:00")
            # Handle potential doubled +00:00+00:00 from older buggy runs
            if ts.count("+00:00") > 1:
                ts = ts.replace("+00:00+00:00", "+00:00")
            return datetime.fromisoformat(ts)

        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                last_arxiv = _parse_ts(meta, "last_arxiv_at")
                last_s2 = _parse_ts(meta, "last_s2_at")
                last_refresh = _parse_ts(meta, "last_refresh_at")
                last_engagement = _parse_ts(meta, "last_engagement_at")
                last_cohort_stats = _parse_ts(meta, "last_cohort_stats_at")
            except Exception as e:
                logger.warning("Could not parse build_meta.json for timestamps: %s", e)

        from datetime import timezone
        now = datetime.now(timezone.utc)

        # Logic: Arxiv every 2 days
        if not last_arxiv or (now - last_arxiv) >= timedelta(days=2):
            run_arxiv = True
            logger.info("Schedule: arXiv fetch due (last run: %s)", last_arxiv)
        else:
            logger.info("Schedule: Skipping arXiv fetch (not due yet)")

        # Logic: S2 every 15 days
        if not last_s2 or (now - last_s2) >= timedelta(days=15):
            run_s2 = True
            logger.info("Schedule: S2 fetch due (last run: %s)", last_s2)
        else:
            logger.info("Schedule: Skipping S2 fetch (not due yet)")

        # Logic: OpenAlex refresh daily (design doc 5D)
        if not last_refresh or (now - last_refresh) >= timedelta(days=1):
            run_refresh = True
            logger.info("Schedule: OpenAlex refresh due (last run: %s)", last_refresh)
        else:
            logger.info("Schedule: Skipping OpenAlex refresh (not due yet)")

        # Logic: engagement pass daily (design doc 5D)
        if not last_engagement or (now - last_engagement) >= timedelta(days=1):
            run_engagement = True
            logger.info("Schedule: engagement pass due (last run: %s)", last_engagement)
        else:
            logger.info("Schedule: Skipping engagement pass (not due yet)")

        # Logic: cohort stats weekly -- distributions shift slowly, matches the
        # index-rebuild cadence (design doc 5D) rather than the daily passes above
        if not last_cohort_stats or (now - last_cohort_stats) >= timedelta(days=7):
            run_cohort_stats = True
            logger.info("Schedule: cohort stats due (last run: %s)", last_cohort_stats)
        else:
            logger.info("Schedule: Skipping cohort stats (not due yet)")

        # Always sync if we did anything, or if it's the requested mode
        run_sync = run_arxiv or run_s2 or run_refresh or run_engagement or run_cohort_stats

    # Execute
    if run_arxiv:
        fetch_cmd = [sys.executable, "data_pipeline/fetch_corpus.py", "--arxiv", "--days", str(args.days)]
        if args.full: fetch_cmd.append("--full")
        run_command(fetch_cmd, "Stage 1: arXiv Scout")

        index_cmd = [sys.executable, "data_pipeline/build_index.py", "--update-arxiv"]
        if args.full: index_cmd.append("--full")
        run_command(index_cmd, "Incremental Indexing (arXiv)")

    if run_s2:
        fetch_cmd = [sys.executable, "data_pipeline/fetch_corpus.py", "--s2"]
        if args.full: fetch_cmd.append("--full")
        run_command(fetch_cmd, "Stage 2: S2 Enrichment")

        index_cmd = [sys.executable, "data_pipeline/build_index.py", "--update-s2"]
        if args.full: index_cmd.append("--full")
        run_command(index_cmd, "Incremental Indexing (S2)")

    if run_refresh:
        refresh_cmd = [sys.executable, "data_pipeline/refresh_openalex.py", "--limit", str(args.refresh_limit)]
        run_command(refresh_cmd, "Stage 3.2: OpenAlex Refresh")

        # Metadata-only stamp -- the refresh pass doesn't add unembedded papers,
        # so there's no need to run the embed loop, just record that it ran.
        stamp_cmd = [sys.executable, "data_pipeline/build_index.py", "--update-refresh"]
        run_command(stamp_cmd, "Stamp last_refresh_at")

    if run_engagement:
        engagement_cmd = [sys.executable, "data_pipeline/refresh_engagement.py"]
        run_command(engagement_cmd, "Stage 3.5: Engagement Pass")

        stamp_cmd = [sys.executable, "data_pipeline/build_index.py", "--update-engagement"]
        run_command(stamp_cmd, "Stamp last_engagement_at")

    if run_cohort_stats:
        cohort_cmd = [sys.executable, "data_pipeline/compute_cohort_stats.py"]
        run_command(cohort_cmd, "Stage 4.0: Moneyball Cohort Stats")

        stamp_cmd = [sys.executable, "data_pipeline/build_index.py", "--update-cohort-stats"]
        run_command(stamp_cmd, "Stamp last_cohort_stats_at")

    if run_sync:
        push_build_meta_to_r2()

    if not (run_arxiv or run_s2 or run_sync):
        logger.info("Nothing to do today. Pipeline complete.")


if __name__ == "__main__":
    run()
