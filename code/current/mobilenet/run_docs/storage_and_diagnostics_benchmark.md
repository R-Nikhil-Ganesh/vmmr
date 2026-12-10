# Storage I/O & Diagnostics Optimization Benchmark

Summary of the October 12, 2026 scratch experiments (`scratch_test/`, now removed) that motivated moving training datasets to SSD at `512×512` and optimizing `output_analysis.py` / `evaluate_mixed.py`.

---

## 1. SSD (`512×512`) vs. HDD (`640×640`) Training I/O Benchmark

Controlled 2-epoch benchmark using `train_mobilenet_v2.py` on an identical sample (`6,400` train / `640` val / `320` test images; `200` train batches of `32` per epoch):

| Storage & Resolution | Avg Image Size | Sample Total | Total Wall Time | Epoch 1 | Epoch 2 |
|---|---:|---:|---:|---:|---:|
| **SSD (`512×512`)** | 69.0 KB | 496.06 MB | **44.19 s** | 19 s (`10.29` batch/s, `329.3` img/s) | 11 s (`17.57` batch/s, **`562.2` img/s**) |
| **HDD (`640×640`)** | 93.1 KB | 669.19 MB | **658.90 s** | 329 s (`0.61` batch/s, `19.4` img/s) | 98 s (`2.03` batch/s, `65.0` img/s) |

- **Takeaway**: Moving from HDD (`640×640`) to SSD (`512×512`) yielded a **~14.9×** wall-clock speedup (**~8.6×** steady-state Epoch 2 throughput, `562.2` vs. `65.0` img/s).

---

## 2. Diagnostic Engine Equivalence Verification

`verify_diagnostics_opt.py` verified that the optimized `output_analysis.py` and `evaluate_mixed.py` (multi-worker ONNX Runtime GPU inference + selective output fetching) produced numerically identical predictions, probabilities, embeddings, Grad-CAM maps, and mixed benchmark metrics to the legacy implementation before rolling out Run 3/4/5 diagnostics.
