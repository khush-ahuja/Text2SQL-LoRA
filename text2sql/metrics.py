"""Aggregate per-example results into the numbers reported in the README."""


def by_schema(samples: list[dict], train_schemas: set[str]) -> dict:
    """The same metrics, split by whether the test schema also appears in the training rows.

    The split is by question + schema, so a test question can still ask about a schema the model trained on.
    Accuracy on unseen schemas is the number that says whether the skill transfers.
    """
    from text2sql.data import schema_key

    seen = [schema_key(s["context"]) in train_schemas for s in samples]
    return {
        "schema_seen_in_training": summarize([s for s, x in zip(samples, seen, strict=True) if x]),
        "schema_unseen": summarize([s for s, x in zip(samples, seen, strict=True) if not x]),
    }


def summarize(samples: list[dict]) -> dict:
    scored = [s for s in samples if s["correct"] is not None]  # drop examples whose gold SQL doesn't run
    n = len(scored)
    if not n:
        return {"n_scored": 0}
    return {
        "n_scored": n,
        "execution_accuracy": round(sum(s["correct"] for s in scored) / n, 4),
        "exact_match": round(sum(s["exact"] for s in scored) / n, 4),
        "valid_sql": round(sum(s["valid"] for s in scored) / n, 4),
        "skipped_bad_gold": len(samples) - n,
    }
