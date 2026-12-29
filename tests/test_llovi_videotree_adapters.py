"""Pieces of the LLoVi and VideoTree adapters that don't need a model or the pipelines."""

import csv
import importlib.util
import json
import sys

from conftest import REPO

sys.path.insert(0, str(REPO / "adapters"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_adapter", REPO / "adapters" / name / "adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


llovi = _load("llovi")
videotree = _load("videotree")

EGO = {"id": 6, "original_id": "0074f737-11cb", "video": "egoschema/0074f737-11cb.mp4", "type": "multiple_choice",
       "question": "What is c doing?", "options": ["a", "b", "c", "d", "e"], "meta": {"subset": True}}
NEXT = {"id": 0, "original_id": "mc_4010069381_6", "video": "nextqa/4010069381.mp4", "type": "multiple_choice",
        "question": "how do they play", "options": ["v", "w", "x", "y", "z"], "meta": {"split": "val", "category": "CH"}}


def test_upstream_keys_match_upstream_datasets():
    # EgoSchemaDataset keys items by q_uid, NextDataset by f"{video}_{qid}"
    assert llovi._upstream_key("egoschema", EGO) == "0074f737-11cb"
    assert llovi._upstream_key("nextqa", NEXT) == "4010069381_6"
    assert llovi._benchmark(NEXT) == "nextqa"


def test_annotation_files_have_no_answers(tmp_path):
    path = tmp_path / "ego.json"
    for module in (llovi, videotree):
        module._write_egoschema_anno(str(path), [EGO])
        anno = json.loads(path.read_text())
        assert anno == {"0074f737-11cb": {"q_uid": "0074f737-11cb", "question": "What is c doing?",
                                          "option 0": "a", "option 1": "b", "option 2": "c",
                                          "option 3": "d", "option 4": "e"}}
    path = tmp_path / "next.csv"
    llovi._write_nextqa_anno(str(path), [NEXT])
    rows = list(csv.DictReader(path.open()))
    assert rows[0]["video"] == "4010069381" and rows[0]["qid"] == "6" and rows[0]["answer"] == "-1"
    assert [rows[0]["a%d" % i] for i in range(5)] == ["v", "w", "x", "y", "z"]


def test_flags():
    assert videotree._flags({"prompt_type": "cap_score", "x": None, "temperature": 0.0}) == [
        "--prompt_type", "cap_score", "--temperature", "0.0"]
