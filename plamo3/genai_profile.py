"""Inspect artifacts written by the measured GenAI pipeline (OpenVINO 2026.4.1)."""

import xml.etree.ElementTree as ET
import mmap
import struct

import numpy as np
import openvino as ov


def npu_programs(blob):
    """List ELF64 programs and task sections embedded by the NPU compiler."""
    programs = []
    with blob.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = 0
        while (offset := data.find(b"\x7fELF\x02\x01", start)) >= 0:
            start = offset + 7
            if offset + 64 > len(data):
                continue
            table = offset + struct.unpack_from("<Q", data, offset + 40)[0]
            stride, count, names = struct.unpack_from("<HHH", data, offset + 58)
            if stride != 64 or names >= count or table + stride * count > len(data):
                continue
            string_offset, length = struct.unpack_from("<QQ", data, table + names * stride + 24)
            strings = offset + string_offset
            if strings + length > len(data):
                continue
            sections = {}
            for i in range(count):
                header = table + stride * i
                name = strings + struct.unpack_from("<I", data, header)[0]
                end = data.find(b"\0", name, strings + length)
                if end > name and data[name:name + 5] == b"task.":
                    sections[data[name:end].decode("ascii", "replace")] = struct.unpack_from("<Q", data, header + 32)[0]
            programs.append({"blob_offset": offset, "section_count": count, "task_section_bytes": sections})
    return programs


def runtime_graphs(directory, device):
    graphs = []
    for blob in sorted((directory / "compiled").rglob("*.blob")):
        entry = {"compiled_blob": str(blob.relative_to(directory)), "bytes": blob.stat().st_size}
        graphs.append(entry)
        try:
            # OpenVINO's disk cache wraps the plugin's exported model in an aligned header.
            with blob.open("rb") as stream:
                header = stream.readline(65536)
            root = ET.fromstring(header)
            if root.tag != "compiled_blob":
                raise ValueError("Unknown OpenVINO cache format")
            alignment = int(root.get("header_size_alignment", "0")) or 1
            if alignment < 1:
                raise ValueError("Invalid cache alignment")
            offset = ((len(header) + alignment - 1) // alignment) * alignment
            data = np.memmap(blob, mode="c", dtype=np.uint8, offset=offset)
            compiled = ov.Core().import_model(ov.Tensor(data, shared_memory=True), device)
            model = compiled.get_runtime_model()
            xml = directory / (blob.stem + "-runtime.xml")
            ov.serialize(model, xml, xml.with_suffix(".bin"))
            entry.update(runtime_xml=xml.name, nodes=len(model.get_ordered_ops()))
        except (RuntimeError, ValueError, ET.ParseError, OSError) as error:
            entry["runtime_graph_error"] = str(error)
        if device.split(".")[0] == "NPU":
            entry["elf_programs"] = npu_programs(blob)
    return graphs


def generation_breakdown(metrics):
    raw = metrics.raw_metrics
    steps = [us / 1000 for us in raw.token_infer_durations]
    generation = sum(raw.generate_durations) / 1000
    inference = sum(raw.inference_durations) / 1000
    sampling = sum(raw.sampling_durations) / 1000
    return {"generation_ms": generation, "inference_ms": inference, "sampling_ms": sampling,
            "residual_ms": generation - inference - sampling,
            "first_inference_ms": steps[0] if steps else None,
            "subsequent_inference_total_ms": sum(steps[1:]) if steps else None,
            "inference_steps_ms": steps,
            "sampling_steps_ms": [us / 1000 for us in raw.sampling_durations]}
