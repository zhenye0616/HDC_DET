"""Shared temporal output helpers.

Pure serializer code lives here so CLI and server video jobs emit identical
rows without importing server globals.
"""


def serialize_frame(record):
    """Leaned per-frame row: {index, segments:[seg]} (0 or 1 segment).

    `record` is a pipeline.segment_and_match row. When a mask matched the
    bank, the frame carries one segment {bbox, score, verdict, pose, polygon,
    match_polygon, match_source}; a no-mask/blown/empty frame carries an empty
    segment list, so
    "no detection" stays distinguishable from a dropped frame.
    """
    seg = None
    if record.get("verdict") and record.get("bbox") is not None:
        seg = {
            "bbox": [int(v) for v in record["bbox"]],
            "score": record["score"],
            "verdict": record["verdict"],
            "pose": record["pose"],
            "polygon": record.get("polygon", []),
            "match_polygon": record.get(
                "match_polygon", record.get("polygon", [])
            ),
            "match_source": record.get(
                "match_source",
                "otsu_refined" if record.get("refined") else "sam_mask",
            ),
        }
    return {
        "index": int(record["index"]),
        "segments": [seg] if seg is not None else [],
    }
