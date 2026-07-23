import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor


# ------------------------------------------------------------
# Synthetic active-vision dataset
# ------------------------------------------------------------

@dataclass
class Config:
    canvas_size: int = 128
    digit_size: int = 28
    max_motion: float = 32.0
    distractors: int = 3


class SaccadeMNIST(Dataset):
    """
    Returns:
        previous_canvas: [2,H,W] intensity + validity
        current_canvas:  [2,H,W] intensity + validity
        previous_gaze:   [2] normalized x,y
        current_gaze:    [2] initially unchanged
        target_delta:    [2] normalized corrective motion
    """

    def __init__(self, root="./data", train=True, length=50_000,
                 config=Config()):
        self.mnist = MNIST(
            root=root,
            train=train,
            download=True,
            transform=ToTensor(),
        )
        self.length = length
        self.cfg = config

    def __len__(self):
        return self.length

    def _random_digit(self):
        index = random.randrange(len(self.mnist))
        image, _ = self.mnist[index]
        return image * 2.0 - 1.0  # [-1,1]

    def _paste(self, canvas, digit, cx, cy):
        size = digit.shape[-1]
        half = size // 2

        x0 = int(round(cx)) - half
        y0 = int(round(cy)) - half
        x1 = x0 + size
        y1 = y0 + size

        H, W = canvas.shape[-2:]

        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        sx1 = size - max(0, x1 - W)
        sy1 = size - max(0, y1 - H)

        dx0 = max(0, x0)
        dy0 = max(0, y0)
        dx1 = min(W, x1)
        dy1 = min(H, y1)

        if dx1 > dx0 and dy1 > dy0:
            canvas[:, dy0:dy1, dx0:dx1] = torch.maximum(
                canvas[:, dy0:dy1, dx0:dx1],
                digit[:, sy0:sy1, sx0:sx1],
            )

    def _render_scene(self, target, target_xy, distractors):
        S = self.cfg.canvas_size

        # Background intensity is -1.
        image = torch.full((1, S, S), -1.0)

        self._paste(image, target, *target_xy)

        for digit, xy in distractors:
            self._paste(image, digit, *xy)

        # The whole synthetic canvas is valid in this first experiment.
        validity = torch.ones_like(image)

        return torch.cat([image, validity], dim=0)

    def _normalise_xy(self, xy):
        # Pixel coordinates -> grid_sample coordinates [-1,1].
        S = self.cfg.canvas_size
        x, y = xy
        return torch.tensor([
            2.0 * x / (S - 1) - 1.0,
            2.0 * y / (S - 1) - 1.0,
        ], dtype=torch.float32)

    def __getitem__(self, _):
        S = self.cfg.canvas_size
        margin = self.cfg.digit_size + int(self.cfg.max_motion)

        target = self._random_digit()

        target_x = random.uniform(margin, S - margin)
        target_y = random.uniform(margin, S - margin)

        distractors = []
        for _ in range(self.cfg.distractors):
            distractors.append((
                self._random_digit(),
                (
                    random.uniform(16, S - 16),
                    random.uniform(16, S - 16),
                ),
            ))

        # Previous scene.
        previous = self._render_scene(
            target,
            (target_x, target_y),
            distractors,
        )

        # Translate the entire world.
        dx = random.uniform(-self.cfg.max_motion, self.cfg.max_motion)
        dy = random.uniform(-self.cfg.max_motion, self.cfg.max_motion)

        moved_distractors = [
            (digit, (x + dx, y + dy))
            for digit, (x, y) in distractors
        ]

        current = self._render_scene(
            target,
            (target_x + dx, target_y + dy),
            moved_distractors,
        )

        previous_gaze = self._normalise_xy((target_x, target_y))

        # The eye has not moved yet.
        current_gaze = previous_gaze.clone()

        new_target = self._normalise_xy((target_x + dx, target_y + dy))
        target_delta = new_target - current_gaze

        return {
            "previous": previous,
            "current": current,
            "previous_gaze": previous_gaze,
            "current_gaze": current_gaze,
            "target_delta": target_delta,
        }


# ------------------------------------------------------------
# Differentiable foveal pyramid
# ------------------------------------------------------------

def extract_glimpse(
    image: torch.Tensor,
    gaze: torch.Tensor,
    radius: float,
    output_size: int = 16,
):
    """
    image: [B,C,H,W]
    gaze:  [B,2], normalized x,y in [-1,1]
    radius: radius expressed as fraction of full image width/height

    Every scale produces an equally sized tensor, but samples a
    differently sized region of the original image.
    """

    B = image.shape[0]
    device = image.device
    dtype = image.dtype

    axis = torch.linspace(
        -radius,
        radius,
        output_size,
        device=device,
        dtype=dtype,
    )

    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    local_grid = torch.stack([xx, yy], dim=-1)  # [h,w,2]
    local_grid = local_grid.unsqueeze(0).expand(B, -1, -1, -1)

    sampling_grid = local_grid + gaze[:, None, None, :]

    return F.grid_sample(
        image,
        sampling_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


class FovealPyramid(nn.Module):
    def __init__(
        self,
        radii=(0.10, 0.20, 0.40, 0.80, 1.60),
        crop_size=16,
    ):
        super().__init__()
        self.radii = radii
        self.crop_size = crop_size

    def forward(self, image, gaze):
        return torch.stack([
            extract_glimpse(
                image,
                gaze,
                radius=radius,
                output_size=self.crop_size,
            )
            for radius in self.radii
        ], dim=1)

        # [B, scales, channels, crop_size, crop_size]


# ------------------------------------------------------------
# Shared CNN + transformer + motor command head
# ------------------------------------------------------------

class GlimpseEncoder(nn.Module):
    def __init__(self, input_channels=2, embedding_dim=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),       # 16×16
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),         # 8×8
            nn.GELU(),
            nn.Conv2d(64, embedding_dim, 3, stride=2, padding=1),  # 4×4
            nn.GELU(),
        )

        # Preserve the 4×4 spatial arrangement.
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(embedding_dim * 4 * 4, embedding_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.project(self.features(x))

class FovealSaccadeNetwork(nn.Module):
    def __init__(
        self,
        scales=5,
        embedding_dim=128,
        transformer_layers=3,
    ):
        super().__init__()

        self.scales = scales
        self.retina = FovealPyramid()
        self.encoder = GlimpseEncoder(
            input_channels=2,
            embedding_dim=embedding_dim,
        )

        # Previous/current and pyramid-level embeddings.
        self.time_embedding = nn.Parameter(
            torch.randn(2, embedding_dim) * 0.02
        )
        self.scale_embedding = nn.Parameter(
            torch.randn(scales, embedding_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=4,
            dim_feedforward=embedding_dim * 4,
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
        )

        self.motor_head = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, 2),
        )

    def encode_retina(self, image, gaze, time_index):
        pyramid = self.retina(image, gaze)
        B, S, C, H, W = pyramid.shape

        tokens = self.encoder(
            pyramid.reshape(B * S, C, H, W)
        ).reshape(B, S, -1)

        tokens = tokens + self.scale_embedding[None]
        tokens = tokens + self.time_embedding[time_index][None, None]

        return tokens

    def forward(
        self,
        previous_image,
        current_image,
        previous_gaze,
        current_gaze,
    ):
        previous_tokens = self.encode_retina(
            previous_image,
            previous_gaze,
            time_index=0,
        )

        current_tokens = self.encode_retina(
            current_image,
            current_gaze,
            time_index=1,
        )

        tokens = torch.cat(
            [previous_tokens, current_tokens],
            dim=1,
        )

        tokens = self.transformer(tokens)

        # Pool all retinal scales and both time points.
        state = tokens.mean(dim=1)

        return self.motor_head(state)


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = SaccadeMNIST(train=True)
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        num_workers=2,
        pin_memory=(device == "cuda"),
        persistent_workers=True,
    )

    model = FovealSaccadeNetwork().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    model.train()

    for step, batch in enumerate(loader):
        previous = batch["previous"].to(device)
        current = batch["current"].to(device)
        previous_gaze = batch["previous_gaze"].to(device)
        current_gaze = batch["current_gaze"].to(device)
        target_delta = batch["target_delta"].to(device)

        predicted_delta = model(
            previous,
            current,
            previous_gaze,
            current_gaze,
        )

        loss = F.smooth_l1_loss(
            predicted_delta,
            target_delta,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            # Convert normalized coordinate error approximately to pixels.
            pixel_error = (
                (predicted_delta - target_delta)
                .norm(dim=-1)
                .mean()
                * (dataset.cfg.canvas_size - 1)
                / 2
            )

            print(
                f"step={step:05d} "
                f"loss={loss.item():.6f} "
                f"mean_error={pixel_error.item():.2f}px"
            )

        if step == 5000:
            break

    torch.save(model.state_dict(), "foveal_saccade_model.pt")


if __name__ == "__main__":
    train()