"""Command-line interface: train a model or serve the web app."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from medimg.config import Config, select_device


def _train(args: argparse.Namespace) -> int:
    import os

    from medimg.data import dataset_num_classes, load_medmnist, make_loader
    from medimg.model import build_model
    from medimg.training import save_checkpoint, train

    config = Config(
        dataset=args.dataset,
        image_size=args.image_size,
        num_classes=dataset_num_classes(args.dataset),
        epochs=args.epochs,
    )
    device = select_device()
    print(
        f"Training on {config.dataset} ({config.num_classes} classes) for {config.epochs} epochs."
    )

    train_ds = load_medmnist("train", config)
    val_ds = load_medmnist("val", config)
    train_loader = make_loader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, batch_size=config.batch_size)

    model = build_model(config.num_classes, pretrained=True, dropout=config.dropout)
    history = train(
        model, train_loader, val_loader, config, device=device, freeze=not args.no_freeze
    )
    for row in history:
        print(
            f"  epoch {row['epoch']:.0f}: train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.3f}"
        )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    save_checkpoint(model, args.output)
    print(f"Saved checkpoint to {args.output}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from medimg.app import create_app

    config = Config(image_size=args.image_size, num_classes=args.num_classes)
    app = create_app(checkpoint=args.checkpoint, config=config, mc_passes=args.mc_passes)
    print(f"Serving on http://{args.host}:{args.port} (checkpoint: {args.checkpoint})")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medimg", description="Medical image classifier.")
    sub = parser.add_subparsers(dest="command")

    t = sub.add_parser("train", help="train a model on a MedMNIST dataset")
    t.add_argument("--dataset", default="pneumoniamnist")
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--image-size", type=int, default=64)
    t.add_argument("--output", default="models/model.pth")
    t.add_argument(
        "--no-freeze", action="store_true", help="train the whole network, not just the head"
    )

    s = sub.add_parser("serve", help="serve the web app")
    s.add_argument("--checkpoint", default="models/model.pth")
    s.add_argument("--image-size", type=int, default=64)
    s.add_argument("--num-classes", type=int, default=2)
    s.add_argument("--mc-passes", type=int, default=20)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        return _train(args)
    if args.command == "serve":
        return _serve(args)
    config = Config()
    print(
        f"medical-image-classifier. dataset={config.dataset}, device={select_device()}.\n"
        "Use 'medimg train' to train a model or 'medimg serve' to launch the web app."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
