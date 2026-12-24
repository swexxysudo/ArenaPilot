"""Rebuild the reduced-precision CPU graph with onnxruntime 1.32.0."""
from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType

if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "royalbot" / "data"
    quantize_dynamic(str(data / "policy.onnx"), str(data / "policy_int8.onnx"),
                     per_channel=True, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
