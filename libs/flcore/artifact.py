"""Serialisation of a trained model + everything needed to use it (scaler, fill values, metadata)."""
import io
import json

import numpy as np


def dump(weights, scaler, feature_names, meta):
    buf = io.BytesIO()
    np.savez(buf, mu=scaler["mu"], sd=scaler["sd"], fill=scaler["fill"],
             feature_names=np.array(feature_names), meta=np.array(json.dumps(meta)),
             **{f"w{i}": a for i, a in enumerate(weights)})
    return buf.getvalue()


def load(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        n = sum(1 for k in z.files if k.startswith("w") and k[1:].isdigit())
        return {"weights": [z[f"w{i}"] for i in range(n)],
                "scaler": {"mu": z["mu"], "sd": z["sd"], "fill": z["fill"]},
                "feature_names": [str(s) for s in z["feature_names"]],
                "meta": json.loads(str(z["meta"]))}
