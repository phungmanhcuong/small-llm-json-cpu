"""Weight files: our reader and writer must follow the safetensors format; the downloader must check every byte."""
import hashlib
import json
import struct
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from smalljson.hub import ModelFiles
from smalljson.weights import SafetensorsFile

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def sample_tensors():
    generator = torch.Generator().manual_seed(0)
    return {"layer.weight": torch.randn(3, 5, generator=generator),
            "half": torch.randn(4, generator=generator).to(torch.bfloat16),
            "fp16": torch.randn(2, 2, generator=generator).half(),
            "steps": torch.arange(7, dtype=torch.int64),
            "flag": torch.tensor([True, False]),
            "empty": torch.zeros(0, 3)}


def test_write_then_read_gives_the_same_tensors(tmp_path):
    tensors = sample_tensors()
    SafetensorsFile(tmp_path / "w.safetensors").write(tensors)
    back = SafetensorsFile(tmp_path / "w.safetensors").read()
    assert set(back) == set(tensors)
    for name, tensor in tensors.items():
        assert back[name].dtype == tensor.dtype and torch.equal(back[name], tensor), name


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
    for info in header.values():  # every tensor starts at a multiple of its number size
        assert info["data_offsets"][0] % {"F32": 4, "I64": 8, "BF16": 2, "F16": 2, "BOOL": 1}[info["dtype"]] == 0


def test_reads_a_file_written_by_hugging_face():
    tensors = SafetensorsFile(FIXTURES / "tiny_llama" / "model.safetensors").read()
    assert len(tensors) == 1 + 4 * 9 + 1  # embeddings, 4 layers of 9 tensors, final norm (output weights are tied)
    assert tensors["model.embed_tokens.weight"].shape == (96, 32)
    assert tensors["model.layers.0.self_attn.k_proj.weight"].shape == (16, 32)  # 2 key heads x 8 numbers


def test_agrees_with_the_safetensors_package(tmp_path):
    """Runs only where the safetensors package is installed (not in CI, which has PyTorch only)."""
    st = pytest.importorskip("safetensors.torch")
    ours, theirs = tmp_path / "ours.safetensors", tmp_path / "theirs.safetensors"
    tensors = {k: v for k, v in sample_tensors().items() if v.numel()}
    SafetensorsFile(ours).write(tensors)
    st.save_file(tensors, str(theirs))
    for name, tensor in tensors.items():
        assert torch.equal(st.load_file(str(ours))[name], tensor)
        assert torch.equal(SafetensorsFile(theirs).read()[name], tensor)


def test_the_reader_refuses_a_damaged_file(tmp_path):
    """Gemini review, round 1: offsets that did not fit the file were not checked."""
    path = tmp_path / "w.safetensors"
    SafetensorsFile(path).write({"w": torch.ones(4)})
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
    SafetensorsFile(path).write({"a": torch.ones(2), "b": torch.zeros(2)})
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = raw[8:8 + size].decode().replace('"data_offsets":[8,16]', '"data_offsets":[0, 8]')  # same length
    path.write_bytes(raw[:8] + header.encode() + raw[8 + size:])
    with pytest.raises(ValueError, match="overlap"):
        SafetensorsFile(path).read()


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
    SafetensorsFile(path).write({"w": torch.ones(2)}, metadata={})
    assert SafetensorsFile(path).header()["__metadata__"] == {}
    import ctypes
    monkeypatch.setattr(ctypes, "string_at", lambda *args: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        SafetensorsFile(tmp_path / "new.safetensors").write({"w": torch.ones(2)})
    assert [p.name for p in tmp_path.iterdir()] == ["w.safetensors"]  # no half file, no leftover temporary file


def test_a_failed_rename_leaves_no_temporary_file(tmp_path):
    folder = tmp_path / "taken"
    folder.mkdir()  # a folder already has the file's name, so the last step, the rename, fails
    with pytest.raises(OSError):
        SafetensorsFile(folder).write({"w": torch.zeros(2)})
    assert [path.name for path in tmp_path.iterdir()] == ["taken"]


def test_metadata_is_text_and_no_tensor_is_called_metadata(tmp_path):
    with pytest.raises(ValueError, match="text to text"):
        SafetensorsFile(tmp_path / "a.safetensors").write({"w": torch.zeros(2)}, metadata={"step": 100})
    with pytest.raises(ValueError, match="__metadata__"):
        SafetensorsFile(tmp_path / "b.safetensors").write({"__metadata__": torch.zeros(2)})


def test_an_empty_file_list_downloads_nothing():
    assert ModelFiles(files={}).files == {}


def test_two_names_for_the_same_memory_are_refused(tmp_path):
    """Gemini review, round 6: a tied weight given under both of its names was written twice, without a word.
    The safetensors package refuses that. Slices that do not overlap, and the tensors read() gives, are fine."""
    table = torch.arange(12.0).reshape(3, 4)
    clashes = [{"embed": table, "head": table}, {"all": table, "row": table[1]}, {"t": table.t(), "col": table[:, 2]},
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
