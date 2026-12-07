"""Weight files: our reader and writer must follow the safetensors format; the downloader must check every byte."""
import hashlib
import json
import struct
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from smalljson.math.bfloat16 import from_bfloat16, to_bfloat16
from smalljson.support import weights
from smalljson.support.hub import ModelFiles
from smalljson.support.weights import SafetensorsFile

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def sample_tensors():
    numbers = np.random.default_rng(0)
    return {"layer.weight": numbers.standard_normal((3, 5)).astype(np.float32),
            "fp16": numbers.standard_normal((2, 2)).astype(np.float16),
            "fp64": numbers.standard_normal(3),
            "steps": np.arange(7, dtype=np.int64),
            "flag": np.array([True, False]),
            "gate": np.array(0.5, dtype=np.float32),  # a single number: shape ()
            "empty": np.zeros((0, 3), dtype=np.float32)}


def test_write_then_read_gives_the_same_tensors(tmp_path):
    tensors = sample_tensors()
    SafetensorsFile(tmp_path / "w.safetensors").write(tensors)
    back = SafetensorsFile(tmp_path / "w.safetensors").read()
    assert set(back) == set(tensors)
    for name, values in tensors.items():
        assert back[name].dtype == values.dtype and back[name].shape == values.shape, name
        assert np.array_equal(back[name], values), name


def test_16_bit_writing_rounds_the_floats_and_keeps_the_rest(tmp_path):
    """bfloat16=True stores every float in 16 bits: reading gives 32-bit floats equal to the rounded numbers.
    Whole numbers and true/false values are stored as they are."""
    tensors = sample_tensors()
    SafetensorsFile(tmp_path / "w.safetensors").write(tensors, bfloat16=True)
    header = SafetensorsFile(tmp_path / "w.safetensors").header()
    back = SafetensorsFile(tmp_path / "w.safetensors").read()
    for name, values in tensors.items():
        if np.issubdtype(values.dtype, np.floating):
            assert header[name]["dtype"] == "BF16" and back[name].dtype == np.float32, name
            assert np.array_equal(back[name], from_bfloat16(to_bfloat16(values))), name
        else:
            assert np.array_equal(back[name], values) and back[name].dtype == values.dtype, name


def test_the_file_follows_the_format(tmp_path):
    path = tmp_path / "w.safetensors"
    SafetensorsFile(path).write(sample_tensors())
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + size])
    assert size % 8 == 0 and header.pop("__metadata__") == {"format": "pt"}
    spans = sorted(info["data_offsets"] for info in header.values())
    assert spans[0][0] == 0 and spans[-1][1] == len(raw) - 8 - size  # the data is fully used
    assert all(a[1] == b[0] for a, b in pairwise(spans))  # and has no gaps
    sizes = {"F64": 8, "F32": 4, "I64": 8, "BF16": 2, "F16": 2, "BOOL": 1}
    for info in header.values():  # every tensor starts at a multiple of its number size
        assert info["data_offsets"][0] % sizes[info["dtype"]] == 0


def test_reads_a_file_written_by_hugging_face():
    tensors = SafetensorsFile(FIXTURES / "tiny_llama" / "model.safetensors").read()
    assert len(tensors) == 1 + 4 * 9 + 1  # embeddings, 4 layers of 9 tensors, final norm (output weights are tied)
    assert tensors["model.embed_tokens.weight"].shape == (96, 32)
    assert tensors["model.layers.0.self_attn.k_proj.weight"].shape == (16, 32)  # 2 key heads x 8 numbers


def test_agrees_with_the_safetensors_package(tmp_path):
    """Runs only where the safetensors package is installed (not in CI, which installs NumPy only)."""
    st = pytest.importorskip("safetensors.numpy")
    ours, theirs = tmp_path / "ours.safetensors", tmp_path / "theirs.safetensors"
    tensors = {name: values for name, values in sample_tensors().items() if values.size}
    SafetensorsFile(ours).write(tensors)
    st.save_file(tensors, str(theirs))
    for name, values in tensors.items():
        assert np.array_equal(st.load_file(str(ours))[name], values)
        assert np.array_equal(SafetensorsFile(theirs).read()[name], values)


def test_the_reader_refuses_a_damaged_file(tmp_path):
    """Gemini review, round 1: offsets that did not fit the file were not checked."""
    path = tmp_path / "w.safetensors"
    SafetensorsFile(path).write({"w": np.ones(4, dtype=np.float32)})
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = raw[8:8 + size].decode().replace('"data_offsets":[0,16]', '"data_offsets":[0,32]')
    path.write_bytes(raw[:8] + header.encode() + raw[8 + size:])
    with pytest.raises(ValueError, match="does not fit"):
        SafetensorsFile(path).read()


def test_download_checks_every_file(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "config.json").write_text('{"a": 1}')
    files = {"config.json": hashlib.sha256(b'{"a": 1}').hexdigest()}
    hub = ModelFiles(cache=tmp_path / "cache", base_url=remote.as_uri() + "/", files=files)  # a slash at the end
    folder = hub.fetch()
    assert (folder / "config.json").read_text() == '{"a": 1}'
    (folder / "config.json").write_text("damaged")
    hub.fetch()  # a damaged file is downloaded again
    assert (folder / "config.json").read_text() == '{"a": 1}'
    (remote / "config.json").write_text('{"a": 2}')  # the remote file changed: refuse it
    (folder / "config.json").unlink()
    with pytest.raises(ValueError, match="SHA-256"):
        hub.fetch()
    assert not (folder / "config.json").exists() and not list(folder.glob("*.part"))  # the wrong file never landed


def test_the_reader_refuses_a_cut_off_header(tmp_path):
    """Gemini review, round 2: a header longer than the file gave a confusing error, or none."""
    path = tmp_path / "w.safetensors"
    path.write_bytes(struct.pack("<Q", 100) + b"{}")
    for reader in (SafetensorsFile(path).header, SafetensorsFile(path).read):
        with pytest.raises(ValueError, match="complete"):
            reader()


def test_the_reader_refuses_overlapping_tensors(tmp_path):
    """Gemini review, round 3: two tensors on the same bytes, or bytes left over, went unnoticed."""
    path = tmp_path / "w.safetensors"
    SafetensorsFile(path).write({"a": np.ones(2, dtype=np.float32), "b": np.zeros(2, dtype=np.float32)})
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = raw[8:8 + size].decode().replace('"data_offsets":[8,16]', '"data_offsets":[0, 8]')  # same length
    path.write_bytes(raw[:8] + header.encode() + raw[8 + size:])
    with pytest.raises(ValueError, match="overlap"):
        SafetensorsFile(path).read()


class FailsOnSecondWrite:
    """Stands in for open() in the writer: the first write (the header) works, the second (the numbers) fails, as
    on a full disk."""

    def __init__(self, path, mode):
        self.stream, self.writes = open(path, mode), 0  # noqa: SIM115 (closed in __exit__)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.stream.close()

    def write(self, data):
        self.writes += 1
        if self.writes == 2:
            raise OSError("no space left on the disk")
        return self.stream.write(data)


def test_header_and_leftover_rules_and_a_failed_write(tmp_path, monkeypatch):
    """Gemini review, round 4: bytes after a file with no tensors, and a header that is not a JSON object, went
    unnoticed; an empty metadata dict was replaced; a failed write left half a file behind."""
    path = tmp_path / "w.safetensors"
    path.write_bytes(struct.pack("<Q", 8) + b'{}      ' + b"leftover")
    with pytest.raises(ValueError, match="fill"):
        SafetensorsFile(path).read()
    path.write_bytes(struct.pack("<Q", 2) + b"[]")
    with pytest.raises(ValueError):
        SafetensorsFile(path).read()
    SafetensorsFile(path).write({"w": np.ones(2, dtype=np.float32)}, metadata={})
    assert SafetensorsFile(path).header()["__metadata__"] == {}
    monkeypatch.setattr(weights, "open", FailsOnSecondWrite, raising=False)  # changes the writer's open() only
    with pytest.raises(OSError, match="no space"):
        SafetensorsFile(tmp_path / "new.safetensors").write({"w": np.ones(2, dtype=np.float32)})
    assert [p.name for p in tmp_path.iterdir()] == ["w.safetensors"]  # no half file, no leftover temporary file


def test_a_failed_rename_leaves_no_temporary_file(tmp_path):
    folder = tmp_path / "taken"
    folder.mkdir()  # a folder already has the file's name, so the last step, the rename, fails
    with pytest.raises(OSError):
        SafetensorsFile(folder).write({"w": np.zeros(2, dtype=np.float32)})
    assert [path.name for path in tmp_path.iterdir()] == ["taken"]


def test_metadata_is_text_and_no_tensor_is_called_metadata(tmp_path):
    with pytest.raises(ValueError, match="text to text"):
        SafetensorsFile(tmp_path / "a.safetensors").write({"w": np.zeros(2)}, metadata={"step": 100})
    with pytest.raises(ValueError, match="__metadata__"):
        SafetensorsFile(tmp_path / "b.safetensors").write({"__metadata__": np.zeros(2)})


def test_an_empty_file_list_downloads_nothing():
    assert ModelFiles(files={}).files == {}


def test_two_names_for_the_same_memory_are_refused(tmp_path):
    """Gemini review, round 6: a tied weight given under both of its names was written twice, without a word.
    The safetensors package refuses that. Slices that do not overlap, and the tensors read() gives, are fine."""
    table = np.arange(12.0, dtype=np.float32).reshape(3, 4)
    clashes = [{"embed": table, "head": table}, {"all": table, "row": table[1]}, {"t": table.T, "col": table[:, 2]},
               {"even": table[0, ::2], "odd": table[0, 1::2]}]  # slices that take turns: safetensors 0.8 refuses too
    for clash in clashes:
        with pytest.raises(ValueError, match="share memory"):
            SafetensorsFile(tmp_path / "clash.safetensors").write(clash)
    assert not (tmp_path / "clash.safetensors").exists()
    SafetensorsFile(tmp_path / "rows.safetensors").write({"first": table[0], "rest": table[1:]})
    SafetensorsFile(tmp_path / "copy.safetensors").write(SafetensorsFile(tmp_path / "rows.safetensors").read())
    assert SafetensorsFile(tmp_path / "copy.safetensors").read()["rest"].tolist() == table[1:].tolist()


def test_metadata_that_is_not_text_to_text_is_refused_when_reading(tmp_path):
    """Gemini review, round 7: a file whose __metadata__ held a number, or was not a JSON object at all, was read
    without a word. The safetensors package refuses both."""
    for metadata in ({"step": 100}, "oops"):
        header = json.dumps({"__metadata__": metadata}).encode()
        (tmp_path / "bad.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
        with pytest.raises(ValueError, match="__metadata__"):
            SafetensorsFile(tmp_path / "bad.safetensors").read()


def test_file_names_with_folders_are_refused():
    """Gemini review, round 7: "sub/config.json" crashed the download, and "../config.json" would have been
    saved outside the cache folder."""
    for name in ("sub/config.json", "../config.json", ".."):
        with pytest.raises(ValueError, match="plain name"):
            ModelFiles(cache="unused", files={name: "0" * 64})


def test_metadata_written_as_null_means_no_metadata(tmp_path):
    """Gemini review, round 8: "__metadata__": null was refused, but the safetensors package reads such a file
    (as having no notes)."""
    header = b'{"__metadata__":null}'
    (tmp_path / "null.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    assert SafetensorsFile(tmp_path / "null.safetensors").read() == {}


def test_lists_and_single_numbers_are_not_seen_as_shared(tmp_path):
    """Gemini review of the NumPy version, round 1: values that were not arrays yet became temporary arrays, one
    after another; a freed one's memory went to the next, so write() said "a and b share memory" every time."""
    for values in ({"a": np.float32(1.0), "b": np.float32(2.0), "c": np.float32(3.0)},
                   {"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]}):
        SafetensorsFile(tmp_path / "w.safetensors").write(values)
        back = SafetensorsFile(tmp_path / "w.safetensors").read()
        assert all(np.array_equal(back[name], np.asarray(value)) for name, value in values.items())


def test_unsigned_number_types_and_unknown_ones(tmp_path):
    """Gemini review of the NumPy version, round 1: the format's U16, U32 and U64 types gave a KeyError. They are
    read and written now; a type this reader does not know gets a clear message."""
    tensors = {kind: np.array([1, 2, 65535], dtype=kind) for kind in (np.uint16, np.uint32, np.uint64)}
    names = {f"u{8 * np.dtype(kind).itemsize}": values for kind, values in tensors.items()}
    SafetensorsFile(tmp_path / "u.safetensors").write(names)
    back = SafetensorsFile(tmp_path / "u.safetensors").read()
    assert all(back[name].dtype == values.dtype and np.array_equal(back[name], values) for name, values in names.items())
    header = json.dumps({"x": {"dtype": "F8_E4M3", "shape": [1], "data_offsets": [0, 1]}}).encode()
    (tmp_path / "f8.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\x00")
    with pytest.raises(ValueError, match="does not know"):
        SafetensorsFile(tmp_path / "f8.safetensors").read()
    with pytest.raises(ValueError, match="cannot be stored"):
        SafetensorsFile(tmp_path / "c.safetensors").write({"z": np.array([1j])})


def test_a_name_written_twice_is_refused(tmp_path):
    """Gemini review of the NumPy version, round 5: Python's JSON reader kept only the last of two entries with
    the same name, so such a file was read without a word. The format does not allow it."""
    header = (b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
              b'"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}')
    (tmp_path / "twice.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)
    with pytest.raises(ValueError, match="twice"):
        SafetensorsFile(tmp_path / "twice.safetensors").read()
