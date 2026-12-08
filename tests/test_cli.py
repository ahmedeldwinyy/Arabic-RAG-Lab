from arabic_rag.cli import build_parser


def test_config_flag_works_before_the_subcommand():
    args = build_parser().parse_args(["--config", "configs/full.json", "ask", "سؤال"])
    assert args.config == "configs/full.json"
    assert args.query == "سؤال"


def test_config_flag_works_after_the_subcommand():
    args = build_parser().parse_args(["ask", "سؤال", "--config", "configs/full.json"])
    assert args.config == "configs/full.json"


def test_set_overrides_are_parsed():
    args = build_parser().parse_args(["search", "سؤال", "--set", "retrieval.top_k=3",
                                      "--set", "rerank.enabled=false"])
    assert args.set == ["retrieval.top_k=3", "rerank.enabled=false"]


def test_ablate_takes_presets():
    args = build_parser().parse_args(["ablate", "--presets", "configs/ablation.json"])
    assert args.presets == "configs/ablation.json"
