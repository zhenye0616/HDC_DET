"""HDC silhouette matching engine — canonical module.

Pipeline contract (must be identical between bank construction and runtime
queries):
  binary mask -> bbox crop -> aspect-preserving resize to CANON x CANON
  -> binarize -> flatten -> L2 normalize -> compare with the bank.

Two on-disk representations are supported:

``rff``
    Legacy random Fourier features approximating the Gaussian kernel
    ``k(x, y) = exp(-gamma * ||x - y||^2)``.
``exact_cosine``
    Canonical, unit-normalized mask vectors.  Their exact cosine is converted
    to the same public Gaussian score scale with
    ``exp(-2 * gamma * (1 - cosine))``.

The public query contract is therefore unchanged across representations.
"""

import os
from collections.abc import Mapping

import numpy as np
from PIL import Image

CANON = 64
GAMMA = 2.0
DIM = 10_240
SEED = 7
# Strict 0.70: above the cloud-junk maximum (~0.69) measured on real sky/sea
# footage 2026-06-24; flags well-segmented planform views.
# Loose 0.50 (2026-07-09): the runtime is a seeded video predictor in a
# clean-scene regime (a couple of real objects, no junk-mask flood), so the
# bank sees few distractor queries. On the seeded shahed_136 run, 0.50 lifts
# per-frame pass 52% -> 95%; the 0.60 floor only paid off against the old
# lenient full-frame SAM path (cloud p90 ~0.52). Per-frame scores are pooled by
# the locked temporal rule; Point Match is only a display diagnostic.
# HDC_STRICT / HDC_LOOSE env vars override per scenario without a rebuild.
STRICT_THRESHOLD = float(os.environ.get("HDC_STRICT", 0.70))
LOOSE_THRESHOLD = float(os.environ.get("HDC_LOOSE", 0.50))


def normalize_mask(mask):
    """Binary HxW mask -> L2-normalized float32 vector of CANON*CANON.
    Returns None for an empty mask."""
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = CANON / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = Image.fromarray((m * np.uint8(255))).resize((nw, nh),
                                                     Image.BILINEAR)
    canvas = Image.new("L", (CANON, CANON), 0)
    canvas.paste(im, ((CANON - nw) // 2, (CANON - nh) // 2))
    v = (np.asarray(canvas, dtype=np.float32) > 127).astype(np.float32).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


class RFFEncoder:
    """h = cos(Wx + phi), W ~ N(0, 2*gamma), phi ~ U[0, 2pi).
    E[cos_sim(h(x), h(y))] = exp(-gamma * ||x - y||^2)."""

    def __init__(self, dim=DIM, gamma=GAMMA, input_dim=CANON * CANON,
                 seed=SEED):
        dim = int(dim)
        input_dim = int(input_dim)
        gamma = float(gamma)
        seed = int(seed)
        if dim <= 0 or input_dim <= 0:
            raise ValueError("RFF dimensions must be positive")
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("RFF gamma must be a finite positive number")

        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, np.sqrt(2.0 * gamma),
                            (dim, input_dim)).astype(np.float32)
        self.phi = rng.uniform(0.0, 2.0 * np.pi, dim).astype(np.float32)
        self.dim = dim
        self.gamma = gamma
        self.input_dim = input_dim
        self.seed = seed

    def encode(self, X):
        """(n, input_dim) -> (n, dim) unit-norm hypervectors."""
        X = np.atleast_2d(X)
        H = np.cos(X @ self.W.T + self.phi)
        return H / np.linalg.norm(H, axis=1, keepdims=True)


class Bank:
    """Fine-grained memory bank: one feature row per stored view.

    ``representation="rff"`` preserves the legacy behavior.  An exact bank
    is constructed with normalized canonical vectors and no encoder::

        Bank(F, poses, encoder=None, representation="exact_cosine",
             gamma=2.0, sources=sources, metadata=metadata)

    ``metadata`` is a mapping of per-memory string or numeric arrays.  Arrays
    may have trailing dimensions, but their first dimension must match the
    number of memories.
    """

    REPRESENTATIONS = frozenset(("rff", "exact_cosine"))

    def __init__(self, memories, poses, encoder=None, sources=None, *,
                 representation=None, gamma=None, metadata=None):
        if representation is None:
            # Marker-free construction was the original RFF API.  With no
            # encoder, exact canonical features are the only meaningful form.
            representation = "rff" if encoder is not None else "exact_cosine"
        representation = str(representation)
        if representation not in self.REPRESENTATIONS:
            allowed = ", ".join(sorted(self.REPRESENTATIONS))
            raise ValueError(f"unknown bank representation {representation!r}; "
                             f"expected one of {allowed}")

        M = np.asarray(memories, dtype=np.float32)
        if M.ndim != 2 or M.shape[0] == 0:
            raise ValueError("memories must be a non-empty 2-D array")
        if not np.isfinite(M).all():
            raise ValueError("memories must contain only finite values")

        poses_arr = np.asarray(poses)
        if (poses_arr.ndim != 2 or poses_arr.shape != (len(M), 3)
                or poses_arr.dtype.kind not in "biuf"):
            raise ValueError("poses must be a numeric (n_memories, 3) array")
        if not np.isfinite(poses_arr).all():
            raise ValueError("poses must contain only finite values")

        if representation == "rff":
            if not isinstance(encoder, RFFEncoder):
                raise ValueError("rff banks require an RFFEncoder")
            if M.shape[1] != encoder.dim:
                raise ValueError("RFF memory width must equal encoder.dim")
            if gamma is not None and not np.isclose(float(gamma),
                                                    encoder.gamma):
                raise ValueError("bank gamma must equal encoder.gamma")
            bank_gamma = encoder.gamma
        else:
            if encoder is not None:
                raise ValueError("exact_cosine banks do not use an encoder")
            if M.shape[1] != CANON * CANON:
                raise ValueError(
                    f"exact_cosine memories must have {CANON * CANON} columns")
            norms = np.linalg.norm(M, axis=1)
            if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-5):
                raise ValueError("exact_cosine memory rows must be unit-normalized")
            bank_gamma = GAMMA if gamma is None else float(gamma)
            if not np.isfinite(bank_gamma) or bank_gamma <= 0:
                raise ValueError("bank gamma must be a finite positive number")

        if sources is None:
            source_arr = np.asarray(["render"] * len(M), dtype=np.str_)
        else:
            source_arr = np.asarray(sources, dtype=np.str_)
            if source_arr.ndim != 1 or len(source_arr) != len(M):
                raise ValueError("sources must have one string per memory")

        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping of per-memory arrays")
        metadata_arrays = {}
        for key, values in metadata.items():
            if not isinstance(key, str) or not key:
                raise ValueError("metadata keys must be non-empty strings")
            arr = np.asarray(values)
            if arr.ndim == 0 or arr.shape[0] != len(M):
                raise ValueError(
                    f"metadata {key!r} must have one row per memory")
            if arr.dtype.kind not in "biufUS":
                raise TypeError(
                    f"metadata {key!r} must use a string or numeric dtype")
            # Copy here so caller mutation cannot silently alter provenance.
            metadata_arrays[key] = arr.copy()

        self.M = M
        self.poses = poses_arr.copy()
        self.encoder = encoder
        self.representation = representation
        self.gamma = float(bank_gamma)
        self.sources = source_arr.copy()
        self.metadata = metadata_arrays

    def _vectors_from_normalized(self, normalized):
        """Return ``(public_scores, exact_cosines_or_none)`` for rows.

        ``normalized`` is either one canonical vector or a batch.  Public
        scores are memory-major, matching the historical score-vector layout.
        """
        V = np.atleast_2d(normalized).astype(np.float32, copy=False)
        if self.representation == "exact_cosine":
            cosines = self.M @ V.T
            # Roundoff can put a unit-vector dot product a few ULPs outside the
            # mathematical cosine range and otherwise yield scores above one.
            cosines = np.clip(cosines, -1.0, 1.0)
            scores = np.exp(-2.0 * self.gamma * (1.0 - cosines))
            return scores, cosines
        scores = self.M @ self.encoder.encode(V).T
        return scores, None

    def score_vector(self, mask):
        """Score against every memory, or ``None`` for an empty mask.

        Exact banks expose Gaussian-compatible scores; RFF banks retain their
        historical hypervector similarities.
        """
        v = normalize_mask(mask)
        if v is None:
            return None
        scores, _ = self._vectors_from_normalized(v)
        return scores[:, 0]

    def raw_cosine_vector(self, mask):
        """Exact canonical cosine against every memory.

        Returns ``None`` for RFF banks (whose canonical bank rows are not
        available) and for empty masks.
        """
        if self.representation != "exact_cosine":
            return None
        v = normalize_mask(mask)
        if v is None:
            return None
        _, cosines = self._vectors_from_normalized(v)
        return cosines[:, 0]

    def _score_and_index(self, mask):
        """Binary mask -> (best_score, best_index) or None for empty mask.
        Single definition of the raw similarity score + its argmax."""
        sims = self.score_vector(mask)
        if sims is None:
            return None
        i = int(np.argmax(sims))
        return float(sims[i]), i

    @staticmethod
    def _metadata_value(value):
        value = np.asarray(value)
        if value.ndim:
            return value.tolist()
        item = value.item()
        if isinstance(item, bytes):
            return item.decode("utf-8", errors="replace")
        return item

    def _topk_entries(self, sims, k, cosines=None):
        n = len(sims)
        k = max(1, min(int(k), n))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        out = []
        for i in idx:
            score = float(sims[i])
            if score >= STRICT_THRESHOLD:
                verdict = "MATCH_STRICT"
            elif score >= LOOSE_THRESHOLD:
                verdict = "MATCH_LOOSE"
            else:
                verdict = "REJECT"
            row_metadata = {
                key: self._metadata_value(values[int(i)])
                for key, values in self.metadata.items()
            }
            entry = {
                "score": score,
                "verdict": verdict,
                "pose": tuple(self.poses[int(i)]),
                "index": int(i),
                "source": str(self.sources[int(i)]),
                "cosine": (None if cosines is None
                           else float(cosines[int(i)])),
                "metadata": row_metadata,
            }
            # Metadata is convenient at the top level for evaluators, while
            # the nested copy preserves colliding names such as "score".
            for key, value in row_metadata.items():
                entry.setdefault(key, value)
            out.append(entry)
        return out

    def topk(self, mask, k=12):
        """Binary mask -> top-K HDC candidates with score, verdict, pose, index."""
        v = normalize_mask(mask)
        if v is None:
            return []
        sims, cosines = self._vectors_from_normalized(v)
        return self._topk_entries(sims[:, 0], k,
                                  None if cosines is None else cosines[:, 0])

    def topk_batch(self, masks, k=12):
        """`topk` for many masks at once: one batched encode plus one bank
        matmul instead of a GEMV pair per mask. Returns one candidate list per
        input mask ([] for empty masks). Scores can differ from per-mask
        `topk` in the last float32 ULP (GEMM vs GEMV kernels)."""
        vecs, cols = [], []
        for i, mask in enumerate(masks):
            v = normalize_mask(mask)
            if v is not None:
                vecs.append(v)
                cols.append(i)
        out = [[] for _ in masks]
        if not vecs:
            return out
        sims, cosines = self._vectors_from_normalized(np.stack(vecs))
        for col, i in enumerate(cols):
            out[i] = self._topk_entries(
                sims[:, col], k,
                None if cosines is None else cosines[:, col])
        return out

    def score(self, mask):
        """Raw best similarity score (no thresholds). None for empty mask."""
        r = self._score_and_index(mask)
        return None if r is None else r[0]

    def consensus(self, mask, config=None):
        """Metadata-aware support diagnostics, or ``None`` for an empty mask.

        This is additive to :meth:`score` and :meth:`query`: it neither reads
        nor changes the public strict/loose thresholds.  Banks without audited
        geometry-lineage metadata return a result whose ``consensus_score`` is
        unavailable while still exposing the historical max score.
        """
        sims = self.score_vector(mask)
        if sims is None:
            return None
        # Local import keeps the core encoder independent of the optional
        # evidence aggregation layer during module initialization.
        from hdc_det.consensus import score_consensus

        metadata = dict(self.metadata)
        if not any(key in metadata for key in ("source_id", "source_group",
                                                "source")):
            metadata["source"] = self.sources
        return score_consensus(
            sims,
            poses=self.poses,
            metadata=metadata,
            config=config,
        )

    def query_with_index(self, mask):
        """Binary mask -> (score, verdict, best_pose, best_index).

        ``best_index`` is the exact winning row in this bank.  ``None`` is
        returned for an empty mask, matching :meth:`query`.
        """
        r = self._score_and_index(mask)
        if r is None:
            return None
        score, i = r
        if score >= STRICT_THRESHOLD:
            verdict = "MATCH_STRICT"        # high confidence: airframe
        elif score >= LOOSE_THRESHOLD:
            verdict = "MATCH_LOOSE"         # drone-like: track & re-query
        else:
            verdict = "REJECT"
        return score, verdict, tuple(self.poses[i]), i

    def query(self, mask):
        """Binary mask -> (score, verdict, best_pose). Verdict per the
        strict/loose table; None for an empty mask."""
        result = self.query_with_index(mask)
        return None if result is None else result[:3]

    def save(self, path):
        payload = {
            # Exact canonical features must remain float32; legacy RFF banks
            # retain their compact float16 on-disk representation.
            "M": (self.M.astype(np.float32, copy=False)
                  if self.representation == "exact_cosine"
                  else self.M.astype(np.float16)),
            "poses": self.poses,
            "sources": self.sources.astype(np.str_),
            "representation": np.asarray(self.representation, dtype=np.str_),
            "gamma": np.asarray(self.gamma),
            "canon": np.asarray(CANON),
            "strict": np.asarray(STRICT_THRESHOLD),
            "loose": np.asarray(LOOSE_THRESHOLD),
        }
        if self.representation == "rff":
            payload.update({
                "dim": np.asarray(self.encoder.dim),
                "input_dim": np.asarray(self.encoder.input_dim),
                "seed": np.asarray(self.encoder.seed),
            })

        keys = list(self.metadata)
        payload["metadata_keys"] = np.asarray(keys, dtype=np.str_)
        for i, key in enumerate(keys):
            payload[f"metadata_{i}"] = self.metadata[key]
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            files = set(z.files)
            if "M" not in files or "poses" not in files:
                raise ValueError("bank artifact is missing M or poses")

            # Marker-free artifacts are the original RFF format.
            if "representation" in files:
                raw_representation = z["representation"].item()
                representation = (
                    raw_representation.decode("utf-8", errors="replace")
                    if isinstance(raw_representation, bytes)
                    else str(raw_representation)
                )
            else:
                representation = "rff"
            if representation not in cls.REPRESENTATIONS:
                raise ValueError(
                    f"unknown bank representation {representation!r}")

            gamma = float(z["gamma"]) if "gamma" in files else GAMMA
            canon = int(z["canon"]) if "canon" in files else CANON
            sources = z["sources"].copy() if "sources" in files else None

            metadata = {}
            if "metadata_keys" in files:
                raw_keys = z["metadata_keys"]
                if raw_keys.ndim != 1 or raw_keys.dtype.kind not in "US":
                    raise ValueError("metadata_keys must be a safe string array")
                for i, raw_key in enumerate(raw_keys.tolist()):
                    key = (raw_key.decode("utf-8", errors="replace")
                           if isinstance(raw_key, bytes) else str(raw_key))
                    if key in metadata:
                        raise ValueError(f"duplicate metadata key {key!r}")
                    array_key = f"metadata_{i}"
                    if array_key not in files:
                        raise ValueError(
                            f"bank artifact is missing {array_key}")
                    metadata[key] = z[array_key].copy()

            if representation == "rff":
                missing = {"dim", "seed"} - files
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(f"RFF bank artifact is missing {names}")
                input_dim = (int(z["input_dim"])
                             if "input_dim" in files else canon * canon)
                enc = RFFEncoder(dim=int(z["dim"]), gamma=gamma,
                                 input_dim=input_dim, seed=int(z["seed"]))
            else:
                if canon != CANON:
                    raise ValueError(
                        f"exact bank canon {canon} does not match runtime {CANON}")
                enc = None

            memories = z["M"].astype(np.float32)
            poses = z["poses"].copy()

        return cls(memories, poses, enc, sources,
                   representation=representation, gamma=gamma,
                   metadata=metadata)
