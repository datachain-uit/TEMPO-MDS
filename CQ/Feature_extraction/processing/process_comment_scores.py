"""Attach the comment sentiment scores to the comment events (step after process_comment.py).

``process_comment.py`` does not read the score file (``sentiment_policy=not_loaded__afelo_presence_only``).
The comment features of the phase tables were built from a comment-events table that carries the scores. This step
builds that table:

1. read the comment events written by ``process_comment.py`` (config key ``comment_events_clean``;
   the environment variable ``TEMPO_COMMENT_EVENTS_SOURCE`` overrides the path);
2. join them on ``comment_id`` with the sentiment-score file (inner join); the text, the three scores and the label of the
   score file become ``text_translated``, ``negative_score``, ``neutral_score``, ``positive_score`` and ``sentiment_label``;
3. keep the events with a ``resource_id`` whose pair (``course_id``, ``resource_id``) is in ``course_resources_clean``;
4. write the result to the table of the config key ``comment_events_scored``.

The score file contains comment text and is not redistributed with the repository or the data record. Its location is the
config key ``comment_sentiment_scores`` (relative to ``output_base``) or the environment variable
``TEMPO_COMMENT_SENTIMENT_FILE``. The comment phase features read the table of ``comment_events_scored`` when the config
key ``comment_events_clean`` is set to its path for that step.
"""
import os

from pyspark.sql import SparkSession, functions as F
from common.pipeline_logging import flush_json_log, get_logger, log_dataframe, log_run_context, log_run_finished, log_write, start_run_timer, write_parquet
from common.protocol_config import load_protocol_config, path_from_config


PROTOCOL = load_protocol_config()
OUTPUT_BASE = PROTOCOL["output_base"]
EVENTS_PATH = os.environ.get("TEMPO_COMMENT_EVENTS_SOURCE") or path_from_config(PROTOCOL, "comment_events_clean")
SCORES_PATH = os.environ.get("TEMPO_COMMENT_SENTIMENT_FILE") or path_from_config(PROTOCOL, "comment_sentiment_scores")
RESOURCES_PATH = f"{OUTPUT_BASE}/course_resources_clean/"
OUTPUT_PATH = path_from_config(PROTOCOL, "comment_events_scored") + "/"


spark = (
    SparkSession.builder.appName("process_comment_scores")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
logger = get_logger("process_comment_scores", f"{OUTPUT_BASE}/logs")
log_run_context(logger, spark, {
    "output_base": OUTPUT_BASE,
    "comment_events_source": EVENTS_PATH,
    "comment_sentiment_scores": "score file (not redistributed)",
    "output": OUTPUT_PATH,
    "join_policy": "comment_id__inner__score_file_text__course_resource_pairs",
})
run_started_at = start_run_timer()

events = spark.read.parquet(EVENTS_PATH.rstrip("/") + "/")
scores = (
    spark.read.json(SCORES_PATH)
    .select(
        F.col("id").alias("_cid"),
        F.col("text").alias("_t"),
        F.col("negative_score").alias("_n"),
        F.col("neutral_score").alias("_u"),
        F.col("positive_score").alias("_p"),
        F.col("label").alias("_l"),
    )
    .dropDuplicates(["_cid"])
)
resource_pairs = spark.read.parquet(RESOURCES_PATH).select("course_id", "resource_id").dropDuplicates()
log_dataframe(logger, "comment_events_source", events, ("comment_id",))
log_dataframe(logger, "comment_scores", scores, ("_cid",))

scored = events.join(scores, events["comment_id"] == scores["_cid"], "inner").drop("_cid")
for new, old in (
    ("text_translated", "_t"),
    ("negative_score", "_n"),
    ("neutral_score", "_u"),
    ("positive_score", "_p"),
    ("sentiment_label", "_l"),
):
    scored = scored.withColumn(new, F.col(old)).drop(old)
scored = scored.filter(F.col("resource_id").isNotNull()).join(resource_pairs, ["course_id", "resource_id"], "inner")

rows = log_dataframe(logger, "comment_events_scored", scored, ("comment_id", "course_id"))
write_parquet(scored, OUTPUT_PATH)
log_write(logger, "comment_events_scored", OUTPUT_PATH, rows)
log_run_finished(logger, run_started_at)
flush_json_log(logger, spark)
