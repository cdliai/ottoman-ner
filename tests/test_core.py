"""Offline tests for OttomanNER.

They build a tiny randomly initialised BERT on disk instead of downloading
a checkpoint, so they run on CPU in a few seconds.
"""

import json

import pytest

transformers = pytest.importorskip("transformers")

from ottoman_ner import OttomanNER  # noqa: E402

CONLL = """\
Sultan B-PER
Mehmed I-PER
İstanbul'a B-LOC
geldi O

Paşa B-PER
Edirne'de B-LOC
kaldı O
"""


@pytest.fixture
def tiny_model_dir(tmp_path):
    from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

    words = ["sultan", "mehmed", "istanbul", "'", "a", "geldi", "paşa",
             "edirne", "de", "kaldı"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")

    out = tmp_path / "tiny-bert"
    BertTokenizerFast(vocab_file=str(vocab_file)).save_pretrained(out)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
    )
    BertForTokenClassification(config).save_pretrained(out)
    return out


@pytest.fixture
def conll_file(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text(CONLL, encoding="utf-8")
    return path


def test_load_conll_data(conll_file):
    ds = OttomanNER(default_model=None).load_conll_data(str(conll_file))
    assert ds["tokens"][0] == ["Sultan", "Mehmed", "İstanbul'a", "geldi"]
    assert ds["ner_tags"][1] == ["B-PER", "B-LOC", "O"]


def test_train_evaluate_predict_roundtrip(tiny_model_dir, conll_file, tmp_path):
    out_dir = tmp_path / "trained"
    ner = OttomanNER()
    config = {
        "model": {"model_name_or_path": str(tiny_model_dir)},
        "data": {"train_file": str(conll_file), "dev_file": str(conll_file)},
        "training": {
            "output_dir": str(out_dir),
            "num_train_epochs": 1,
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "logging_steps": 1,
            "report_to": [],
        },
    }

    results = ner.train_from_config(config)
    assert "eval_f1" in results

    mappings = json.loads((out_dir / "label_mappings.json").read_text())
    assert set(mappings["label2id"]) == {"B-PER", "I-PER", "B-LOC", "O"}

    eval_dir = tmp_path / "eval"
    metrics = OttomanNER().evaluate(str(out_dir), str(conll_file), output_dir=str(eval_dir))
    assert set(metrics) == {"overall_precision", "overall_recall", "overall_f1"}
    # the per-label report holds numpy ints from seqeval; it must still serialise
    report = json.loads((eval_dir / "detailed_report.json").read_text())
    assert "PER" in report

    ner.load_model(str(out_dir))
    entities = ner.predict("Sultan Mehmed İstanbul'a geldi")
    for ent in entities:
        assert ent["label"] in {"PER", "LOC"}
        assert 0.0 <= ent["confidence"] <= 1.0


def test_train_from_config_accepts_a_json_path(tiny_model_dir, conll_file, tmp_path):
    # the README passes a file path, not a dict
    config_path = tmp_path / "training.json"
    config_path.write_text(json.dumps({
        "model": {"model_name_or_path": str(tiny_model_dir)},
        "data": {"train_file": str(conll_file), "dev_file": str(conll_file)},
        "training": {
            "output_dir": str(tmp_path / "from-path"),
            "num_train_epochs": 1,
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "report_to": [],
        },
    }), encoding="utf-8")
    assert "eval_f1" in OttomanNER().train_from_config(str(config_path))


def test_legacy_evaluation_strategy_key_still_accepted(tiny_model_dir, conll_file, tmp_path):
    # configs written for older releases use "evaluation_strategy"
    ner = OttomanNER()
    config = {
        "model": {"model_name_or_path": str(tiny_model_dir)},
        "data": {"train_file": str(conll_file), "dev_file": str(conll_file)},
        "training": {
            "output_dir": str(tmp_path / "legacy"),
            "num_train_epochs": 1,
            "evaluation_strategy": "epoch",
            "save_strategy": "epoch",
            "report_to": [],
        },
    }
    assert "eval_f1" in ner.train_from_config(config)


def test_predict_requires_loaded_model():
    with pytest.raises(ValueError):
        OttomanNER().predict("Sultan Mehmed")


def test_predict_labels_every_word_of_long_text(tiny_model_dir):
    """Text longer than the model window used to get 'O' past the cut-off."""
    ner = OttomanNER()
    ner.load_model(str(tiny_model_dir))
    ner.tokenizer.model_max_length = 16  # force several windows

    words = ("sultan mehmed istanbul'a geldi paşa edirne'de kaldı " * 8).split()
    labels, confidences = ner._predict_word_labels(words)

    assert len(labels) == len(confidences) == len(words)
    assert all(c > 0.0 for c in confidences), "every word should get a real prediction"

    # windowing must not change results for text that fits in one window
    short = words[:5]
    ner.tokenizer.model_max_length = 512
    full, _ = ner._predict_word_labels(short)
    ner.tokenizer.model_max_length = 16
    windowed, _ = ner._predict_word_labels(short)
    assert windowed == full
