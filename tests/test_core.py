"""Offline tests for OttomanNER.

They build a tiny randomly initialised BERT on disk instead of downloading
a checkpoint, so they run on CPU in a few seconds.
"""

import json

import pytest
import torch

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


def _wordpiece_tokenizer(vocab):
    """A real WordPiece tokenizer for ``vocab``, built the same way on any
    transformers version (BertTokenizerFast(vocab_file=...) is ignored in v5)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    ids = {tok: i for i, tok in enumerate(vocab)}
    tk = Tokenizer(models.WordPiece(ids, unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", ids["[CLS]"]), ("[SEP]", ids["[SEP]"])],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
    )


VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
         "sultan", "mehmed", "istanbul", "'", "a", "geldi", "paşa",
         "edirne", "de", "kaldı", "##a", "##de"]


@pytest.fixture
def tiny_model_dir(tmp_path):
    from transformers import BertConfig, BertForTokenClassification

    out = tmp_path / "tiny-bert"
    _wordpiece_tokenizer(VOCAB).save_pretrained(out)
    config = BertConfig(
        vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
    )
    BertForTokenClassification(config).save_pretrained(out)
    return out


def test_fixture_tokenizer_knows_the_words(tiny_model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    ids = tok("Sultan Mehmed İstanbul'a geldi")["input_ids"]
    assert tok.unk_token_id not in ids, "fixture words must not all be [UNK]"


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
    assert all(c > 0.0 for c in confidences)


class _ContextFreeModel(torch.nn.Module):
    """Logits depend only on each token id, never on its neighbours."""

    def __init__(self, num_labels, config):
        super().__init__()
        self.num_labels = num_labels
        self.config = config  # _max_input_length reads max_position_embeddings

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        logits = torch.nn.functional.one_hot(input_ids % self.num_labels, self.num_labels)
        return type("Out", (), {"logits": logits.float() * 5})()


def test_windowing_keeps_word_label_alignment(tiny_model_dir):
    """With a context-free model, many small windows must give exactly the
    same per-word labels as one big window."""
    ner = OttomanNER()
    ner.load_model(str(tiny_model_dir))
    ner.model = _ContextFreeModel(len(ner.id2label), ner.model.config)
    ner.id2label = {i: f"L{i}" for i in range(len(ner.id2label))}

    words = ("sultan mehmed istanbul'a geldi paşa edirne'de kaldı " * 12).split()
    ner.tokenizer.model_max_length = 512
    single, _ = ner._predict_word_labels(words)
    ner.tokenizer.model_max_length = 16
    windowed, _ = ner._predict_word_labels(words, batch_size=3)
    assert windowed == single


def test_max_input_length_for_roberta_style_models():
    from transformers import RobertaConfig, RobertaForTokenClassification

    ner = OttomanNER()
    ner.model = RobertaForTokenClassification(RobertaConfig(
        vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=66, pad_token_id=1,
    ))
    ner.tokenizer = type("Tok", (), {"model_max_length": int(1e30)})()
    # 66 configured positions, 2 reserved for padding/offset
    assert ner._max_input_length() == 64


def test_warmup_kwargs_precedence():
    from ottoman_ner import core

    assert core._warmup_kwargs({"warmup_steps": 50}) == {"warmup_steps": 50}
    # warmup_steps 0 means "use the ratio", as in transformers 4.x
    kwargs = core._warmup_kwargs({"warmup_steps": 0, "warmup_ratio": 0.2})
    assert kwargs in ({"warmup_ratio": 0.2}, {"warmup_steps": 0.2})
    full = core._warmup_kwargs({"warmup_ratio": 1.0})
    assert full in ({"warmup_ratio": 1.0}, {"warmup_steps": 0.999})


def test_continuing_from_ner_checkpoint_keeps_its_labels(tiny_model_dir, tmp_path):
    """Data missing one of the checkpoint's tags must not re-initialise the head."""
    from transformers import AutoConfig, AutoModelForTokenClassification

    labels = ["O", "B-PER", "I-PER", "B-LOC", "B-ORG"]
    cfg = AutoConfig.from_pretrained(str(tiny_model_dir))
    cfg.id2label = dict(enumerate(labels))
    cfg.label2id = {l: i for i, l in enumerate(labels)}
    cfg.num_labels = len(labels)
    ckpt = tmp_path / "ner-ckpt"
    AutoModelForTokenClassification.from_config(cfg).save_pretrained(ckpt)
    for f in tiny_model_dir.iterdir():  # tokenizer files
        if f.name.startswith(("tokenizer", "special_tokens")):
            (ckpt / f.name).write_bytes(f.read_bytes())

    data = tmp_path / "train.txt"  # no B-ORG in this data
    data.write_text(CONLL, encoding="utf-8")
    out = tmp_path / "continued"
    OttomanNER().train_from_config({
        "model": {"model_name_or_path": str(ckpt)},
        "data": {"train_file": str(data), "dev_file": str(data)},
        "training": {"output_dir": str(out), "num_train_epochs": 1,
                     "eval_strategy": "epoch", "save_strategy": "epoch", "report_to": []},
    })
    mappings = json.loads((out / "label_mappings.json").read_text())
    assert [mappings["id2label"][str(i)] for i in range(len(labels))] == labels
