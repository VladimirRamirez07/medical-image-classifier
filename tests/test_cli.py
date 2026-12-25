from medimg.cli import build_parser, main


def test_main_without_command_prints_info(capsys) -> None:
    code = main([])
    assert code == 0
    assert "medical-image-classifier" in capsys.readouterr().out


def test_parser_has_train_and_serve() -> None:
    parser = build_parser()
    args = parser.parse_args(["train", "--epochs", "2"])
    assert args.command == "train"
    assert args.epochs == 2
    args = parser.parse_args(["serve", "--port", "9000"])
    assert args.command == "serve"
    assert args.port == 9000
