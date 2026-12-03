"""GenZ + aiconfigurator example: Llama-3.1-8B on H100 SXM.

compute_engine='profiled-ops' makes GenZ look up each operator's runtime in
aiconfigurator's H100 kernel database (vLLM backend) instead of using GenZ's
analytical roofline model. Database modes:
  SILICON - measured kernel latencies (interpolated)
  HYBRID  - measured where available, empirical fallback otherwise
  SOL     - aiconfigurator's theoretical speed-of-light (RuntimeDB's default)
GenZ's own analytic H100 model is printed for comparison.

Run with:  conda run -n genz python genz_aiconfigurator_llama31_8b.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

# --- Workaround 1: GenZ hard-codes /tmp/genz/data for intermediate model CSVs;
# on this machine that directory belongs to another user. Redirect it.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "genz_data")
import GenZ.Models.get_language_model as glm
import GenZ.analyse_model as am

for mod in (glm, am):
    for obj in vars(mod).values():
        d = getattr(obj, "__defaults__", None)
        if d and any(isinstance(v, str) and v.rstrip("/") == "/tmp/genz/data" for v in d):
            obj.__defaults__ = tuple(
                DATA_DIR if isinstance(v, str) and v.rstrip("/") == "/tmp/genz/data" else v
                for v in d
            )

from aiconfigurator.sdk.common import DatabaseMode
from GenZ import prefill_modeling, decode_modeling
from GenZ.npu import NPU

MODEL = "meta-llama/meta-llama-3.1-8b"
BITS = "bf16"
BATCH, IN_TOK, OUT_TOK = 8, 2048, 256


def h100_profiled(mode):
    # A fresh NPU per call: get_inference_system mutates the object it is given.
    npu = NPU(compute_engine="profiled-ops", system_name="h100_sxm", bits=BITS,
              flops=989, frequency=1830, interchip_link_bw=450)
    npu._runtime_db.database_mode = mode
    return npu


def run(make_system, label):
    kw = dict(model=MODEL, batch_size=BATCH, input_tokens=IN_TOK, bits=BITS, tensor_parallel=1)
    pre = prefill_modeling(system_name=make_system(), **kw)
    dec = decode_modeling(system_name=make_system(), output_tokens=OUT_TOK, **kw)
    print(f"{label:<30} {pre['Latency']:10.2f} {dec['Latency']:10.3f} "
          f"{pre['Throughput']:12.1f} {dec['Throughput']:12.0f}")


if __name__ == "__main__":
    db = h100_profiled(DatabaseMode.SILICON)._runtime_db
    print(f"aiconfigurator DB: {db.hardware} / {db.backend} {db.version}")
    print(f"Model {MODEL}, {BITS}, batch {BATCH}, input {IN_TOK}, output {OUT_TOK}, TP=1\n")
    print(f"{'Engine':<30} {'TTFT (ms)':>10} {'TPOT (ms)':>10} {'Prefill req/s':>12} {'Decode tok/s':>12}")
    for mode in (DatabaseMode.SILICON, DatabaseMode.HYBRID, DatabaseMode.SOL):
        run(lambda m=mode: h100_profiled(m), f"aiconfigurator {mode.name}")
    run(lambda: "H100_GPU", "GenZ analytic (H100_GPU)")
