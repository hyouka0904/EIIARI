"""Ordered YOLO output labels shared by deployment and Final vehicle control."""
import ast
import json
from io import BytesIO
from pathlib import Path

from .classes import OBJECTS, SIGNS

ALIASES = dict(zip(SIGNS, OBJECTS[:len(SIGNS)]))


def canonical_labels(names):
    if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
        raise ValueError("模型類別必須是依輸出順序排列的文字清單")
    normalized = tuple(ALIASES.get(name, name) for name in names)
    if not normalized or len(set(normalized)) != len(normalized) or set(normalized) - set(OBJECTS):
        raise ValueError("模型包含未知或重複的 Final 類別")
    return normalized


def _varint(stream):
    result = 0
    for shift in range(0, 70, 7):
        byte = stream.read(1)
        if not byte:
            raise ValueError("ONNX 檔案不完整")
        result |= (byte[0] & 127) << shift
        if byte[0] < 128:
            return result
    raise ValueError("ONNX 中繼資料格式不正確")


def _fields(data, wanted):
    # ONNX ModelProto.metadata_props is field 14, a repeated string pair.
    # Read only those fields so Nano deployment can work without an ONNX wheel.
    stream = BytesIO(data)
    while stream.tell() < len(data):
        key = _varint(stream)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _varint(stream)
            continue
        if wire not in (1, 2, 5):
            raise ValueError("ONNX 中繼資料格式不正確")
        size = _varint(stream) if wire == 2 else {1: 8, 5: 4}[wire]
        if size > len(data) - stream.tell():
            raise ValueError("ONNX 檔案不完整")
        if wire == 2 and field in wanted:
            yield field, stream.read(size)
        else:
            stream.seek(size, 1)


def onnx_labels(content):
    for _, entry in _fields(content, {14}):
        values = dict(_fields(entry, {1, 2}))
        if values.get(1) == b"names":
            try:
                names = ast.literal_eval(values[2].decode("utf-8"))
                if isinstance(names, dict):
                    names = [names[index] for index in range(len(names))]
            except (SyntaxError, KeyError, TypeError, ValueError) as error:
                raise ValueError("ONNX names 需要連續、從零開始的類別索引") from error
            return canonical_labels(names)
    raise ValueError("ONNX 缺少 names 類別中繼資料；請由原訓練入口重新匯出")


def manifest_path(engine):
    return Path(engine).with_suffix(".classes.json")


def read_manifest(engine, legacy_labels=None):
    path = manifest_path(engine)
    if not path.is_file() and legacy_labels is not None:
        return canonical_labels(legacy_labels)
    return canonical_labels(json.loads(path.read_text(encoding="utf-8")))
