"""Prepare a stateful PLaMo INT4 IR and run OpenVINO GenAI."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
from statistics import median
import sys
from time import perf_counter

from .plamo_translate import build_prompt, positive

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "models/plamo-npu-rotated-cw-int4"
DESTINATION = ROOT / "models/plamo-genai-int4"
DEFAULT_TEXT = (
    "来週の月曜日に予定している開発会議では、翻訳アプリケーションの性能と使いやすさについて確認します。"
    "参加者は、これまでに見つかった問題点と改善案を金曜日までに共有してください。"
    "新しいバージョンでは、文章を翻訳した後に、最初のトークンが生成されるまでの時間と、その後の生成速度が表示されます。"
    "短い文章だけでなく、複数の文からなる案内や業務上の連絡も使い、訳文が最後まで自然につながることを確認してください。"
    "測定結果には使用したモデルと入力文を記録し、同じ条件で比較できるようにします。"
)


def normalize_genai_precision(model):
    """Use GenAI's FP32 graph convention while keeping packed INT4 weights intact."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    count = 0
    for node in list(model.get_ordered_ops()):
        if node.get_type_name() == "Parameter" and node.get_output_element_type(0) == ov.Type.f16:
            node.set_element_type(ov.Type.f32)
            count += 1
        elif node.get_type_name() == "Constant" and node.get_output_element_type(0) == ov.Type.f16:
            replacement = ops.constant(node.get_data().astype(np.float32))
            replacement.set_friendly_name(node.get_friendly_name())
            replacement.output(0).get_tensor().set_names(node.output(0).get_names())
            node.output(0).replace(replacement.output(0))
            count += 1
            continue
        elif node.get_type_name() == "Convert" and node.get_output_element_type(0) == ov.Type.f16:
            replacement = ops.convert(node.input_value(0), ov.Type.f32)
            replacement.set_friendly_name(node.get_friendly_name())
            replacement.output(0).get_tensor().set_names(node.output(0).get_names())
            node.output(0).replace(replacement.output(0))
            count += 1
            continue
        node.validate_and_infer_types()
    model.validate_nodes_and_infer_types()
    return count


def remove_redundant_output_slice(model):
    """Expose MatMul -> Convert -> Result to GenAI's shared LM-head matcher."""
    count = 0
    for result in model.get_results():
        node = result.input_value(0).get_node()
        if node.get_type_name() == "Convert":
            node = node.input_value(0).get_node()
        if node.get_type_name() != "Slice" or node.get_input_size() != 5:
            continue
        constants = [node.input_value(i).get_node() for i in range(1, 5)]
        if not all(c.get_type_name() == "Constant" for c in constants):
            continue
        starts, stops, steps, axes = [c.get_data().reshape(-1).tolist() for c in constants]
        shape = node.get_input_partial_shape(0)
        if shape.rank.is_dynamic:
            continue
        rank = shape.rank.get_length()
        if all(step == 1 and start == 0 and shape[axis % rank].is_static and
               stop >= shape[axis % rank].get_length()
               for start, stop, step, axis in zip(starts, stops, steps, axes, strict=True)):
            node.output(0).replace(node.input_value(0))
            count += 1
    model.validate_nodes_and_infer_types()
    return count


def make_stateful(model):
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops
    from openvino.preprocess import PrePostProcessor
    from openvino._offline_transformations import apply_make_stateful_transformation

    # GenAI selects the relevant logits itself; retain the sequence dimension.
    for node in list(model.get_ordered_ops()):
        if node.get_type_name() != "Slice" or node.get_input_size() != 5:
            continue
        start, _, step, axes = [node.input_value(i).get_node() for i in range(1, 5)]
        if all(n.get_type_name() == "Constant" for n in (start, step, axes)):
            if start.get_data().tolist() == [-1] and axes.get_data().tolist() == [1] and step.get_data().tolist() == [1]:
                node.output(0).replace(node.input_value(0))
    mapping = {}
    for port in model.inputs:
        name = port.get_any_name()
        if name.startswith("past_"):
            _, index, kind = name.split("_")
            source_name, result_name = f"past_key_values.{index}.{kind}", f"present.{index}.{kind}"
            model.output(name.replace("past_", "present_")).get_tensor().set_names({result_name})
            port.get_tensor().set_names({source_name})
            mapping[source_name] = result_name
    apply_make_stateful_transformation(model, mapping)
    beam_idx = ops.parameter([-1], dtype=np.int32, name="beam_idx")
    beam_idx.output(0).get_tensor().set_names({"beam_idx"})
    model.add_parameters([beam_idx])
    for node in model.get_ordered_ops():
        if node.get_type_name() == "ReadValue" and node.get_input_size() == 0:
            shape = [dim.get_length() if dim.is_static else 0 for dim in node.get_output_partial_shape(0)]
            initial = ops.constant(np.zeros(shape, dtype=node.get_output_element_type(0).to_dtype()))
            node.set_arguments([initial])
            targets = list(node.output(0).get_target_inputs())
            reordered = ops.gather(node, beam_idx, ops.constant(0, dtype=np.int64))
            for target in targets:
                target.replace_source_output(reordered.output(0))
    model.validate_nodes_and_infer_types()
    processing = PrePostProcessor(model)
    processing.output("logits").tensor().set_element_type(ov.Type.f32)
    return processing.build()


def quantize_lm_head(model):
    """Requantize the default INT8 output projection to symmetric per-channel INT4."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    head = model.output("logits").get_node()
    while head.get_type_name() in ("Result", "Convert"):
        head = head.input_value(0).get_node()
    if head.get_type_name() != "MatMul":
        raise ValueError("Expected a MatMul output projection")
    weight = head.input_value(1).get_node()
    if weight.get_type_name() != "Multiply" or weight.input_value(0).get_node().get_type_name() != "Subtract":
        raise ValueError("Expected an asymmetric INT8 output projection")
    subtract = weight.input_value(0).get_node()
    quantized = subtract.input_value(0).get_node().input_value(0).get_node().get_data()
    zero_point = subtract.input_value(1).get_node().input_value(0).get_node().get_data()
    scale = weight.input_value(1).get_node().get_data().astype(np.float32)
    if quantized.dtype != np.uint8 or quantized.ndim != 2 or quantized.shape[1] % 2:
        raise ValueError("Expected an INT8 weight matrix with an even input dimension")
    if zero_point.shape != (quantized.shape[0], 1) or scale.shape != zero_point.shape:
        raise ValueError("Expected per-output-channel quantization")
    magnitude = np.maximum(np.abs(quantized.max(axis=1, keepdims=True).astype(np.float32) - zero_point),
                           np.abs(quantized.min(axis=1, keepdims=True).astype(np.float32) - zero_point))
    new_scale = np.maximum(scale * magnitude / 7, np.finfo(np.float32).tiny)
    packed = ov.Tensor(ov.Type.i4, list(quantized.shape))
    raw = packed.data.reshape(quantized.shape[0], -1).view(np.uint8)
    max_error = 0.0
    for start in range(0, quantized.shape[0], 256):
        stop = start + 256
        original = (quantized[start:stop].astype(np.float32) - zero_point[start:stop]) * scale[start:stop]
        values = np.clip(np.rint(original / new_scale[start:stop]), -7, 7).astype(np.int8)
        raw[start:stop] = (values[:, 0::2].view(np.uint8) & 15) | ((values[:, 1::2].view(np.uint8) & 15) << 4)
        max_error = max(max_error, float(np.abs(original - values.astype(np.float32) * new_scale[start:stop]).max()))
    dtype = head.get_input_element_type(1)
    compressed = ops.multiply(ops.convert(ov.op.Constant(packed), dtype),
                              ops.constant(new_scale.astype(dtype.to_dtype())))
    head.input(1).replace_source_output(compressed.output(0))
    model.validate_nodes_and_infer_types()
    return {"mode": "int4_sym", "group_size": -1, "shape": list(quantized.shape),
            "original_bytes": quantized.nbytes, "packed_bytes": packed.data.nbytes,
            "max_weight_absolute_error": max_error}


def fix_rotary_positions(model, context_length):
    """Use a fixed RoPE position range so GPU compilation can fold the rotary table."""
    import numpy as np
    from openvino import opset13 as ops

    for node in model.get_ordered_ops():
        if node.get_type_name() != "Convert" or node.input_value(0).get_node().get_type_name() != "Range":
            continue
        targets = [t for t in node.output(0).get_target_inputs() if t.get_node().get_type_name() == "Einsum"]
        if targets:
            start, _, step = node.input_value(0).get_node().input_values()
            if any(port.get_node().get_type_name() != "Constant" or port.get_node().get_data().item() != expected
                   for port, expected in ((start, 0), (step, 1))):
                raise ValueError("RoPEの位置列は0始まり・1刻みである必要があります。")
            positions = ops.constant(np.arange(context_length, dtype=node.get_output_element_type(0).to_dtype()))
            for target in targets:
                target.replace_source_output(positions.output(0))
    model.validate_nodes_and_infer_types()


def prepare_model(graph_precision="fp32", int4_lm_head=False, gpu_ir=False):
    destination, _ = _prepare_model(graph_precision, int4_lm_head, gpu_ir=gpu_ir)
    return destination


def _prepare_model(graph_precision="fp32", int4_lm_head=False, gpu_ir=False) -> tuple[Path, str]:
    if graph_precision not in ("fp16", "fp32"):
        raise ValueError("graph_precision must be fp16 or fp32")
    destination = DESTINATION if graph_precision == "fp32" else ROOT / "models/plamo-genai-fp16-int4"
    if int4_lm_head:
        destination = ROOT / "models" / ("plamo-genai-head-int4" if graph_precision == "fp32" else "plamo-genai-fp16-head-int4")
    precision_name = "float32" if graph_precision == "fp32" else "float16"
    if gpu_ir:
        destination = destination.with_name(destination.name + "-gpu")
    marker = destination / "plamo_genai.json"
    if marker.is_file():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if (saved.get("adapter_version") == 4 and saved.get("graph_precision") == precision_name
                and saved.get("int4_lm_head", False) == int4_lm_head):
            return destination, "reused"
    metadata_path = SOURCE / "plamo_openvino.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "GenAI用IRの作成に必要な変換済みINT4モデルがありません。\n"
            "ダウンロードした元モデルは、そのままではGenAIで推論できません。\n"
            "リポジトリのルートで次を実行してください（CPUで変換するためNPUは不要です）:\n"
            "uv run plamo-translate export --npu-optimized --weight-format int4 --group-size -1 "
            f'--model-dir "{SOURCE}"\n'
            "完了後、同じ推論コマンドを再実行してください。"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["cache_mode"] != "rotated" or metadata["weight_format"] != "int4":
        raise ValueError("回転済みKV形式のINT4モデルが必要です。")
    import openvino as ov
    from openvino_tokenizers import convert_tokenizer
    from tokenizers import AddedToken, Tokenizer, decoders, models, processors
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    destination.mkdir(parents=True, exist_ok=True)
    for path in SOURCE.iterdir():
        if path.suffix in (".json", ".jsonl", ".py", ".jinja"):
            shutil.copyfile(path, destination / path.name)
        elif path.name == "LICENSE":
            shutil.copytree(path, destination / path.name, dirs_exist_ok=True)

    print("PLaMoトークナイザーIRを準備中 ...", file=sys.stderr, flush=True)
    rows = [json.loads(line) for line in (SOURCE / "tokenizer.jsonl").read_text(encoding="utf-8").splitlines()]
    backend = Tokenizer(models.Unigram([(row[0], round(row[1] * 1e4) / 1e4) for row in rows],
                                       unk_id=0, byte_fallback=True))
    backend.add_tokens([AddedToken(row[0], normalized=False) for row in rows if len(row) > 2 and row[2] == "CONTROL"])
    backend.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    backend.post_processor = processors.TemplateProcessing(single="BOS $A",
        special_tokens=[{"id": "BOS", "ids": [1], "tokens": [rows[1][0]]}])
    # TemplateProcessing's string parser treats ':' in PLaMo's BOS as a type ID.
    serialized = json.loads(backend.to_str())
    processor = serialized["post_processor"]
    processor["single"][0]["SpecialToken"]["id"] = rows[1][0]
    processor["special_tokens"][rows[1][0]] = processor["special_tokens"].pop("BOS")
    processor["special_tokens"][rows[1][0]]["id"] = rows[1][0]
    backend = Tokenizer.from_str(json.dumps(serialized, ensure_ascii=False))
    fast = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token=rows[0][0], bos_token=rows[1][0],
                                  eos_token=rows[2][0], pad_token=rows[3][0],
                                  additional_special_tokens=["<|plamo:tag|>"], clean_up_tokenization_spaces=False)
    tokenizer_model, detokenizer_model = convert_tokenizer(fast, with_detokenizer=True)
    ov.save_model(tokenizer_model, destination / "openvino_tokenizer.xml")
    ov.save_model(detokenizer_model, destination / "openvino_detokenizer.xml")
    # Generation uses the official tokenizer's IDs; no approximate tokenization is used.
    original = AutoTokenizer.from_pretrained(SOURCE, trust_remote_code=True, local_files_only=True)
    native = ov.Core().compile_model(tokenizer_model, "CPU")
    checks = [build_prompt(DEFAULT_TEXT, "ja", "en"), build_prompt("Hello, world!", "en", "ja"),
              "こんにちは。", "The meeting is next Monday."]
    matches = [native([text])[native.output("input_ids")][0].tolist() == original.encode(text) for text in checks]
    print(f"トークナイザー一致: {sum(matches)}/{len(matches)}（推論入力は公式実装を使用）", file=sys.stderr)
    print("INT4重みを再利用してstateful IRを保存中 ...", file=sys.stderr, flush=True)
    model = ov.Core().read_model(SOURCE / "openvino_model.xml")
    promoted = normalize_genai_precision(model) if graph_precision == "fp32" else 0
    model = make_stateful(model)
    removed = remove_redundant_output_slice(model)
    head_quantization = quantize_lm_head(model) if int4_lm_head else None
    if gpu_ir:
        fix_rotary_positions(model, metadata["context_length"])
    ov.save_model(model, destination / "openvino_model.xml", compress_to_fp16=False)
    marker.write_text(json.dumps({**metadata, "adapter_version": 4, "stateful": True, "tokenization": "official_python",
                                 "graph_precision": precision_name, "promoted_nodes": promoted,
                                 "removed_output_slices": removed,
                                 "int4_lm_head": int4_lm_head, "lm_head_quantization": head_quantization,
                                 "native_tokenizer_checks": matches}, indent=2), encoding="utf-8")
    return destination, "created"


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="PLaMo 3 INT4をOpenVINO GenAIでCPU・GPU・NPU推論")
    parser.add_argument("text", nargs="?", default=DEFAULT_TEXT)
    parser.add_argument("--device", type=str.upper, default="NPU", help="CPU / GPU / GPU.0 / NPU（既定NPU）")
    parser.add_argument("--gpu-ir", action="store_true", help="GPU向けにRoPE位置列を固定したIRを作成・使用")
    parser.add_argument("--max-new-tokens", type=positive, default=256)
    parser.add_argument("--warmup-runs", type=positive, default=2, help="計測前のウォームアップ回数（既定2）")
    parser.add_argument("--runs", type=positive, default=5, help="本計測の回数（既定5）")
    parser.add_argument("--graph-precision", choices=["fp16", "fp32"], default="fp32",
                        help="演算グラフの型（主要重みはINT4のまま、既定fp32）")
    parser.add_argument("--int4-lm-head", action="store_true",
                        help="出力層もINT4に再量子化（訳文が変わる可能性あり）")
    parser.add_argument("--profile-dir", type=Path, help="新規ディレクトリに実行時のコンパイルキャッシュと時間内訳を保存")
    args = parser.parse_args(argv)
    if args.gpu_ir and args.device.split(".")[0] != "GPU":
        parser.error("--gpu-ir には --device GPU を指定してください")
    if args.device.split(".")[0] == "GPU":
        # Growing KV lengths need many shape-specific GPU kernel implementations.
        os.environ.setdefault("OV_GPU_IMPLS_CACHE_CAPACITY", "32768")
    import openvino as ov
    import openvino_genai as genai
    from transformers import AutoTokenizer

    core = ov.Core()
    available = core.available_devices
    if args.device not in available and not any(d.startswith(args.device + ".") for d in available):
        parser.error(f"デバイス {args.device} は利用できません。利用可能: {', '.join(available)}")
    try:
        destination, ir_preparation = _prepare_model(args.graph_precision, args.int4_lm_head, gpu_ir=args.gpu_ir)
    except FileNotFoundError as exc:
        print(f"モデルの準備に失敗しました: {exc}", file=sys.stderr)
        return 1
    ir_message = "既存の IR を再利用" if ir_preparation == "reused" else "IR を新規作成"
    print(f"GenAI 用 IR [{ir_preparation}] {ir_message} ({destination})", file=sys.stderr, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, trust_remote_code=True, local_files_only=True)
    prompt = build_prompt(args.text, "ja", "en")
    encoded = tokenizer(prompt, return_tensors="np")
    tokens = encoded["input_ids"].shape[1]
    prompt_length = ((tokens + 31) // 32) * 32
    if prompt_length + args.max_new_tokens > 2048:
        raise ValueError("このIRでは入力と生成上限の合計は2048トークン以内にしてください。")
    inputs = genai.TokenizedInputs(ov.Tensor(encoded["input_ids"]), ov.Tensor(encoded["attention_mask"]))
    config = ({"MAX_PROMPT_LEN": prompt_length, "MIN_RESPONSE_LEN": args.max_new_tokens,
               "GENERATE_HINT": "BEST_PERF"} if args.device.split(".")[0] == "NPU" else {})
    if args.profile_dir:
        args.profile_dir = args.profile_dir.resolve()
        args.profile_dir.mkdir(parents=True, exist_ok=False)
        config.update(CACHE_DIR=str(args.profile_dir / "compiled"), CACHE_MODE="OPTIMIZE_SPEED")
    print(f"PLaMo 3 INT4 / {args.graph_precision}グラフをGenAIの{args.device}パイプラインでコンパイル中 ...", file=sys.stderr, flush=True)
    started = perf_counter()
    pipe = genai.LLMPipeline(destination, args.device, **config)
    initialization_seconds = perf_counter() - started
    generation = {"max_new_tokens": args.max_new_tokens, "do_sample": False,
                  "eos_token_id": 2, "stop_token_ids": {1, 2, 16}}
    print(f"ウォームアップ中（{args.warmup_runs} 回）...", file=sys.stderr, flush=True)
    warmup_started = perf_counter()
    for _ in range(args.warmup_runs):
        pipe.generate(inputs, **generation)
    warmup_seconds = perf_counter() - warmup_started
    print(f"ウォームアップ完了 ({warmup_seconds:.1f} 秒)。翻訳を計測中（{args.runs} 回）...",
          file=sys.stderr, flush=True)
    results = [pipe.generate(inputs, **generation) for _ in range(args.runs)]
    first_result = results[0]
    output_text = tokenizer.decode(first_result.tokens[0], skip_special_tokens=True)
    print(output_text)
    samples = []
    for index, result in enumerate(results, start=1):
        metrics = result.perf_metrics
        samples.append({
            "run": index,
            "generated_tokens": metrics.get_num_generated_tokens(),
            "ttft_seconds": metrics.get_ttft().mean / 1000,
            "decode_tokens_per_second": metrics.get_throughput().mean,
            "generation_seconds": metrics.get_generate_duration().mean / 1000,
            "finish_reasons": [str(reason) for reason in result.finish_reasons],
        })
    summary = {}
    for name in ("ttft_seconds", "decode_tokens_per_second", "generation_seconds"):
        values = [sample[name] for sample in samples]
        summary[name] = {"median": median(values), "min": min(values), "max": max(values)}
    outputs_identical = all(result.tokens == first_result.tokens for result in results[1:])
    if not outputs_identical:
        print("計測間で生成トークン列が異なりました。各回の生成トークン数と終了理由を確認してください。",
              file=sys.stderr)
    report = {
        "model_dir": str(destination), "device": args.device,
        "ir_preparation": ir_preparation,
        "device_name": core.get_property(args.device, "FULL_DEVICE_NAME"), "pipeline": "OpenVINO GenAI LLMPipeline",
        "weight_format": "int4", "graph_precision": "float16" if args.graph_precision == "fp16" else "float32", "adapter_version": 4,
        "lm_head_precision": "int4" if args.int4_lm_head else "int8",
        "openvino": ov.__version__, "openvino_genai": genai.__version__,
        "pipeline_config": config, "max_new_tokens": args.max_new_tokens,
        "initialization_seconds": initialization_seconds, "warmup_runs": args.warmup_runs,
        "warmup_seconds": warmup_seconds, "measured_runs": args.runs,
        "input_text": args.text, "input_tokens": tokens, "output_text": output_text,
        "generated_tokens": samples[0]["generated_tokens"], "finish_reasons": samples[0]["finish_reasons"],
        **{name: stats["median"] for name, stats in summary.items()},
        "summary": summary, "runs": samples, "outputs_identical": outputs_identical,
        "tokenizer": "Official Python tokenizer; tokenization/detokenization excluded from GenAI timings",
    }
    now = datetime.now(timezone(timedelta(hours=9)))
    output = ROOT / "baselines" / f"plamo3-genai-{args.device.lower()}-{now:%Y%m%dT%H%M%S%z}.json"
    if args.profile_dir:
        output = args.profile_dir / "report.json"
        from .genai_profile import generation_breakdown, runtime_graphs

        # Release the inference pipeline before importing its large cache artifact.
        del pipe
        median_generation = report["generation_seconds"]
        representative = min(samples, key=lambda sample: abs(sample["generation_seconds"] - median_generation))
        report["generation_breakdown_run"] = representative["run"]
        report["generation_breakdown"] = generation_breakdown(results[representative["run"] - 1].perf_metrics)
        report["compiled_graphs"] = runtime_graphs(args.profile_dir, args.device)
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    ttft = summary["ttft_seconds"]
    decode = summary["decode_tokens_per_second"]
    print(f"TTFT: {ttft['median']:.3f} s ({ttft['min']:.3f}–{ttft['max']:.3f}) | "
          f"Decode: {decode['median']:.3f} tokens/s ({decode['min']:.3f}–{decode['max']:.3f}) "
          f"[中央値と範囲、{args.runs} 回]", file=sys.stderr)
    print(f"Saved: {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
