import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from foveatedgaze import Config, FovealSaccadeNetwork, SaccadeMNIST


STEPS = 5000
BATCH_SIZE = 128
VALIDATION_SAMPLES = 1024
LOG_EVERY = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = Path("results")


def pixel_error(prediction, target, canvas_size):
    return (
        (prediction - target).norm(dim=-1).mean()
        * (canvas_size - 1)
        / 2
    )


class FullFrameCNN(nn.Module):
    """Non-foveated baseline receiving both complete frames."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(4, 32, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4 + 4, 256),
            nn.GELU(),
            nn.Linear(256, 2),
        )

    def forward(
        self,
        previous_image,
        current_image,
        previous_gaze,
        current_gaze,
    ):
        images = torch.cat([previous_image, current_image], dim=1)
        features = self.features(images).flatten(1)

        gaze = torch.cat([previous_gaze, current_gaze], dim=-1)

        return self.head(torch.cat([features, gaze], dim=-1))


def make_loader(dataset, shuffle, workers=2):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=(DEVICE == "cuda"),
        persistent_workers=(workers > 0),
    )


def make_fixed_validation_batches(config):
    """Generate validation examples once so every model sees identical data."""

    random.seed(1234)
    torch.manual_seed(1234)

    dataset = SaccadeMNIST(
        train=False,
        length=VALIDATION_SAMPLES,
        config=config,
    )

    loader = make_loader(dataset, shuffle=False, workers=0)

    return [
        {key: value.clone() for key, value in batch.items()}
        for batch in loader
    ]


@torch.no_grad()
def evaluate(model, validation_batches, canvas_size):
    model.eval()

    errors = []

    for batch in validation_batches:
        previous = batch["previous"].to(DEVICE)
        current = batch["current"].to(DEVICE)
        previous_gaze = batch["previous_gaze"].to(DEVICE)
        current_gaze = batch["current_gaze"].to(DEVICE)
        target = batch["target_delta"].to(DEVICE)

        prediction = model(
            previous,
            current,
            previous_gaze,
            current_gaze,
        )

        errors.append(
            pixel_error(prediction, target, canvas_size).item()
        )

    return sum(errors) / len(errors)


@torch.no_grad()
def evaluate_zero_baseline(validation_batches, canvas_size):
    errors = []

    for batch in validation_batches:
        target = batch["target_delta"]
        prediction = torch.zeros_like(target)

        errors.append(
            pixel_error(prediction, target, canvas_size).item()
        )

    return sum(errors) / len(errors)


def train_model(
    name,
    model,
    train_loader,
    validation_batches,
    config,
):
    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    train_steps = []
    train_errors = []
    validation_steps = []
    validation_errors = []

    iterator = iter(train_loader)

    for step in range(STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        model.train()

        previous = batch["previous"].to(DEVICE)
        current = batch["current"].to(DEVICE)
        previous_gaze = batch["previous_gaze"].to(DEVICE)
        current_gaze = batch["current_gaze"].to(DEVICE)
        target = batch["target_delta"].to(DEVICE)

        prediction = model(
            previous,
            current,
            previous_gaze,
            current_gaze,
        )

        loss = F.smooth_l1_loss(prediction, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % LOG_EVERY == 0:
            train_error = pixel_error(
                prediction.detach(),
                target,
                config.canvas_size,
            ).item()

            validation_error = evaluate(
                model,
                validation_batches,
                config.canvas_size,
            )

            train_steps.append(step)
            train_errors.append(train_error)
            validation_steps.append(step)
            validation_errors.append(validation_error)

            print(
                f"{name:12s} "
                f"step={step:05d} "
                f"loss={loss.item():.6f} "
                f"train={train_error:.2f}px "
                f"validation={validation_error:.2f}px"
            )

    torch.save(
        model.state_dict(),
        OUTPUT_DIR / f"{name}.pt",
    )

    return model, {
        "train_steps": train_steps,
        "train_errors": train_errors,
        "validation_steps": validation_steps,
        "validation_errors": validation_errors,
    }


def normalized_to_pixels(points, canvas_size):
    return (points + 1) * 0.5 * (canvas_size - 1)


@torch.no_grad()
def plot_predictions(
    model,
    validation_batches,
    config,
    name,
    examples=20,
):
    model.eval()

    batch = validation_batches[0]

    previous = batch["previous"][:examples].to(DEVICE)
    current = batch["current"][:examples].to(DEVICE)
    previous_gaze = batch["previous_gaze"][:examples].to(DEVICE)
    current_gaze = batch["current_gaze"][:examples].to(DEVICE)
    target_delta = batch["target_delta"][:examples].to(DEVICE)

    predicted_delta = model(
        previous,
        current,
        previous_gaze,
        current_gaze,
    )

    start = normalized_to_pixels(
        current_gaze.cpu(),
        config.canvas_size,
    )

    truth = normalized_to_pixels(
        (current_gaze + target_delta).cpu(),
        config.canvas_size,
    )

    prediction = normalized_to_pixels(
        (current_gaze + predicted_delta).cpu(),
        config.canvas_size,
    )

    rows = 4
    columns = 5

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, 12),
    )

    for index, axis in enumerate(axes.flat):
        image = current[index, 0].cpu()

        axis.imshow(image, cmap="gray", vmin=-1, vmax=1)

        axis.scatter(
            start[index, 0],
            start[index, 1],
            marker="x",
            s=70,
            label="start",
        )

        axis.scatter(
            truth[index, 0],
            truth[index, 1],
            marker="o",
            s=55,
            label="truth",
        )

        axis.scatter(
            prediction[index, 0],
            prediction[index, 1],
            marker="+",
            s=90,
            label="prediction",
        )

        error = torch.linalg.vector_norm(
            prediction[index] - truth[index]
        )

        axis.set_title(f"error: {error:.1f}px")
        axis.axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3)
    figure.suptitle(name)
    figure.tight_layout(rect=(0, 0, 1, 0.96))

    figure.savefig(
        OUTPUT_DIR / f"{name}_predictions.png",
        dpi=150,
    )

    plt.show()


def plot_curves(histories, zero_error):
    plt.figure(figsize=(10, 6))

    for name, history in histories.items():
        plt.plot(
            history["validation_steps"],
            history["validation_errors"],
            label=f"{name} validation",
        )

    plt.axhline(
        zero_error,
        linestyle="--",
        label=f"zero motion: {zero_error:.2f}px",
    )

    plt.xlabel("training step")
    plt.ylabel("mean endpoint error (pixels)")
    plt.title("Foveated model versus full-frame baseline")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "validation_curves.png",
        dpi=150,
    )

    plt.show()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    random.seed(0)
    torch.manual_seed(0)

    config = Config()

    train_dataset = SaccadeMNIST(
        train=True,
        length=max(50_000, STEPS * BATCH_SIZE),
        config=config,
    )

    train_loader = make_loader(
        train_dataset,
        shuffle=True,
    )

    validation_batches = make_fixed_validation_batches(config)

    zero_error = evaluate_zero_baseline(
        validation_batches,
        config.canvas_size,
    )

    print(f"Device: {DEVICE}")
    print(f"Zero-motion validation baseline: {zero_error:.2f}px")

    foveal_model, foveal_history = train_model(
        "foveal",
        FovealSaccadeNetwork(),
        train_loader,
        validation_batches,
        config,
    )

    # Reset seeds before training the comparison model.
    random.seed(0)
    torch.manual_seed(0)

    fullframe_model, fullframe_history = train_model(
        "fullframe",
        FullFrameCNN(),
        train_loader,
        validation_batches,
        config,
    )

    histories = {
        "foveal": foveal_history,
        "full frame": fullframe_history,
    }

    plot_curves(histories, zero_error)

    plot_predictions(
        foveal_model,
        validation_batches,
        config,
        "foveal",
    )

    plot_predictions(
        fullframe_model,
        validation_batches,
        config,
        "fullframe",
    )

    foveal_error = evaluate(
        foveal_model,
        validation_batches,
        config.canvas_size,
    )

    fullframe_error = evaluate(
        fullframe_model,
        validation_batches,
        config.canvas_size,
    )

    print("\nFinal validation results")
    print(f"Zero motion : {zero_error:.2f}px")
    print(f"Foveal      : {foveal_error:.2f}px")
    print(f"Full frame  : {fullframe_error:.2f}px")


if __name__ == "__main__":
    main()