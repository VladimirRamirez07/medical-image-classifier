import torch
from torch import nn

from medimg.config import Config
from medimg.data import SyntheticDataset, make_loader
from medimg.model import build_model
from medimg.training import (
    evaluate,
    load_checkpoint,
    save_checkpoint,
    train,
    train_one_epoch,
)


def _loaders():
    train_loader = make_loader(
        SyntheticDataset(n=16, num_classes=2, seed=1), batch_size=8, shuffle=True
    )
    val_loader = make_loader(SyntheticDataset(n=8, num_classes=2, seed=2), batch_size=8)
    return train_loader, val_loader


def test_train_one_epoch_returns_loss() -> None:
    torch.manual_seed(0)
    model = build_model(num_classes=2, pretrained=False)
    train_loader, _ = _loaders()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = train_one_epoch(model, train_loader, opt, nn.CrossEntropyLoss())
    assert isinstance(loss, float) and loss > 0


def test_evaluate_reports_accuracy() -> None:
    model = build_model(num_classes=2, pretrained=False)
    _, val_loader = _loaders()
    metrics = evaluate(model, val_loader, nn.CrossEntropyLoss())
    assert set(metrics) == {"loss", "accuracy"}
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_train_reduces_loss() -> None:
    torch.manual_seed(0)
    model = build_model(num_classes=2, pretrained=False)
    train_loader, val_loader = _loaders()
    history = train(model, train_loader, val_loader, Config(epochs=3), freeze=False)
    assert len(history) == 3
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_checkpoint_round_trip(tmp_path) -> None:
    torch.manual_seed(0)
    model = build_model(num_classes=2, pretrained=False)
    model.eval()
    path = tmp_path / "model.pth"
    save_checkpoint(model, str(path))

    reloaded = build_model(num_classes=2, pretrained=False)
    load_checkpoint(reloaded, str(path))
    reloaded.eval()

    x = torch.rand(2, 3, 28, 28)
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-6)
