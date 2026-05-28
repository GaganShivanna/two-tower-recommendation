"""
PySpark preprocessing pipeline for large-scale interaction datasets.

Run with: spark-submit -m recsys.preprocessing.spark_pipeline --input data/raw --output data/processed
Requires: pip install -e '.[spark]'
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_spark_session(app_name: str = "recsys-preprocessing"):
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def preprocess_interactions(spark, input_path: str, output_path: str) -> None:
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    interactions = spark.read.parquet(input_path) if Path(input_path).exists() else spark.read.csv(
        f"{input_path}/interactions.csv", header=True, inferSchema=True
    )

    # Deduplicate and filter low-quality events
    cleaned = (
        interactions.dropDuplicates(["user_id", "item_id", "timestamp"])
        .filter(F.col("user_id").isNotNull() & F.col("item_id").isNotNull())
        .withColumn("event_date", F.to_date(F.from_unixtime(F.col("timestamp"))))
    )

    # User engagement features
    user_window = Window.partitionBy("user_id")
    user_stats = cleaned.withColumn(
        "user_interaction_count", F.count("item_id").over(user_window)
    ).filter(F.col("user_interaction_count") >= 2)

    # Item popularity
    item_counts = (
        user_stats.groupBy("item_id")
        .agg(F.count("*").alias("interaction_count"))
        .filter(F.col("interaction_count") >= 1)
    )
    popular_items = item_counts.select("item_id")

    final = user_stats.join(popular_items, on="item_id", how="inner")

    final.write.mode("overwrite").parquet(f"{output_path}/interactions.parquet")


def preprocess_catalog(spark, input_path: str, output_path: str) -> None:
    from pyspark.sql import functions as F

    items = spark.read.parquet(f"{input_path}/items.parquet") if Path(f"{input_path}/items.parquet").exists() else spark.createDataFrame(
        [], "item_id INT, category_id INT, features ARRAY<DOUBLE>"
    )
    if items.count() == 0:
        return
    items = items.withColumn(
        "features",
        F.when(F.col("features").isNull(), F.array([F.lit(0.0)] * 16)).otherwise(F.col("features")),
    )
    items.write.mode("overwrite").parquet(f"{output_path}/items.parquet")

    users = spark.read.parquet(f"{input_path}/users.parquet") if Path(f"{input_path}/users.parquet").exists() else spark.createDataFrame(
        [], "user_id INT, features ARRAY<DOUBLE>"
    )
    if users.count() > 0:
        users.write.mode("overwrite").parquet(f"{output_path}/users.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description="PySpark preprocessing for recsys")
    parser.add_argument("--input", required=True, help="Raw data directory")
    parser.add_argument("--output", required=True, help="Processed output directory")
    args = parser.parse_args()

    spark = build_spark_session()
    try:
        preprocess_interactions(spark, args.input, args.output)
        preprocess_catalog(spark, args.input, args.output)
        print(f"Preprocessing complete. Output: {args.output}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
