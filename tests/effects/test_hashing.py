"""Tests for src/effects/hashing.py."""

import hashlib

import pytest

from src.effects.hashing import hash_bytes, hash_file


def test_hash_bytes_returns_64_char_hex_string():
    result = hash_bytes(b"hello")
    assert len(result) == 64
    assert all(c in "0123456789abcdef" for c in result)


def test_hash_bytes_is_deterministic():
    assert hash_bytes(b"same input") == hash_bytes(b"same input")


def test_hash_bytes_different_inputs_produce_different_digests():
    assert hash_bytes(b"foo") != hash_bytes(b"bar")


def test_hash_bytes_empty_bytes_matches_known_sha256():
    known = hashlib.sha256(b"").hexdigest()
    assert hash_bytes(b"") == known


def test_hash_bytes_matches_stdlib_sha256():
    data = b"arbitrary payload 123"
    assert hash_bytes(data) == hashlib.sha256(data).hexdigest()


def test_hash_file_returns_64_char_hex_string(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_bytes(b"content")
    result = hash_file(f)
    assert len(result) == 64
    assert all(c in "0123456789abcdef" for c in result)


def test_hash_file_matches_hash_bytes_for_same_content(tmp_path):
    data = b"file and bytes must agree"
    f = tmp_path / "data.bin"
    f.write_bytes(data)
    assert hash_file(f) == hash_bytes(data)


def test_hash_file_is_deterministic(tmp_path):
    f = tmp_path / "repeat.bin"
    f.write_bytes(b"stable")
    assert hash_file(f) == hash_file(f)


def test_hash_file_large_file_matches_hash_bytes(tmp_path):
    data = b"x" * (3 * 65_536 + 1)
    f = tmp_path / "large.bin"
    f.write_bytes(data)
    assert hash_file(f) == hash_bytes(data)


def test_hash_file_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        hash_file(tmp_path / "nonexistent.bin")
