"""Paper comparison methods for battery anomaly detection.

DyAD reconstructs voltage/temperature from current/SOC using a dynamical VAE.
The P-T method classifies pressure-temperature windows with CNN/ANN/RF voting.
"""

from copy import deepcopy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class LSTMAutoencoder(nn.Module):
    """Sequence-to-sequence LSTM autoencoder baseline."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        context = hidden[-1].unsqueeze(1).expand(-1, x.shape[1], -1)
        decoded, _ = self.decoder(context)
        return self.output(decoded)


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-np.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]]


class TranAD(nn.Module):
    """Two-phase Transformer reconstruction baseline following TranAD's design.

    Phase one reconstructs the response from a zero focus signal. Phase two is
    conditioned on the squared phase-one residual, focusing attention on the
    channels and times that were difficult to reconstruct.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.input_proj = nn.Linear(input_dim, d_model)
        self.focus_proj = nn.Linear(output_dim, d_model)
        self.position = _PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.output = nn.Linear(d_model, output_dim)

    def _decode(self, memory: torch.Tensor, focus: torch.Tensor) -> torch.Tensor:
        query = self.position(self.focus_proj(focus))
        return self.output(self.decoder(query, memory))

    def forward(self, x: torch.Tensor, target: Optional[torch.Tensor] = None):
        memory = self.encoder(self.position(self.input_proj(x)))
        zeros = x.new_zeros(x.shape[0], x.shape[1], self.output.out_features)
        first = self._decode(memory, zeros)
        if target is None:
            target = first.detach()
        focus = (first - target).pow(2)
        second = self._decode(memory, focus)
        return first, second


def build_neural_baseline(
    method: str,
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    dropout: float,
) -> nn.Module:
    if method == "lstm_ae":
        return LSTMAutoencoder(input_dim, output_dim, hidden_dim)
    if method == "tranad":
        d_model = max(16, int(hidden_dim))
        d_model += (-d_model) % 4
        return TranAD(
            input_dim, output_dim, d_model=d_model, nhead=4,
            num_layers=2, dropout=dropout,
        )
    raise ValueError(f"Unknown neural baseline: {method}")


def _loss_for_batch(
    model: nn.Module,
    method: str,
    x: torch.Tensor,
    target: torch.Tensor,
    epoch: int,
) -> torch.Tensor:
    if method == "tranad":
        first, second = model(x, target)
        phase_weight = 1.0 / max(1, epoch)
        return phase_weight * nn.functional.mse_loss(first, target) + (
            1.0 - phase_weight
        ) * nn.functional.mse_loss(second, target)
    return nn.functional.mse_loss(model(x), target)


def train_neural_baseline(
    model: nn.Module,
    method: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    min_delta: float,
) -> Dict[str, list]:
    train_ds = TensorDataset(
        torch.as_tensor(x_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = None
    if len(x_val):
        val_ds = TensorDataset(
            torch.as_tensor(x_val, dtype=torch.float32),
            torch.as_tensor(y_val, dtype=torch.float32),
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_state = deepcopy(model.state_dict())
    best_val = float("inf")
    stale = 0

    for epoch in range(1, max(1, epochs) + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for x, target in train_loader:
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss_for_batch(model, method, x, target, epoch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_total += float(loss.detach()) * len(x)
            train_count += len(x)
        train_loss = train_total / max(1, train_count)

        model.eval()
        val_total = 0.0
        val_count = 0
        if val_loader is not None:
            with torch.no_grad():
                for x, target in val_loader:
                    x, target = x.to(device), target.to(device)
                    loss = _loss_for_batch(model, method, x, target, epoch)
                    val_total += float(loss) * len(x)
                    val_count += len(x)
        val_loss = val_total / max(1, val_count) if val_count else train_loss
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(
            f"  Neural baseline epoch {epoch:03d}/{epochs}: "
            f"train={train_loss:.6f}, val={val_loss:.6f}"
        )

        if val_loss < best_val - max(0.0, float(min_delta)):
            best_val = val_loss
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= max(1, patience):
                print(f"  Neural baseline early stopping at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    return history


def score_neural_baseline(
    model: nn.Module,
    method: str,
    x: np.ndarray,
    target: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(x) == 0:
        return np.array([], dtype=float), np.empty((0, target.shape[-1]), dtype=float)
    ds = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(target, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    scores = []
    per_feature = []
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if method == "tranad":
                first, second = model(xb, yb)
                sq = 0.5 * (first - yb).pow(2) + 0.5 * (second - yb).pow(2)
            else:
                sq = (model(xb) - yb).pow(2)
            feat = sq.mean(dim=1)
            per_feature.append(feat.cpu().numpy())
            scores.append(feat.mean(dim=1).cpu().numpy())
    return np.concatenate(scores), np.concatenate(per_feature)


class DyAD(nn.Module):
    """Dynamical VAE adapted from Zhang et al., Nat. Commun. 2023.

    The encoder observes both system inputs and responses.  The decoder only
    receives system inputs and reconstructs the responses from a sampled
    32-dimensional dynamical state.
    """

    def __init__(
        self,
        system_input_dim: int,
        response_dim: int,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        hidden_total = self.hidden_dim * self.num_layers
        self.encoder = nn.GRU(
            system_input_dim + response_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.hidden_to_mu = nn.Linear(hidden_total, latent_dim)
        self.hidden_to_logvar = nn.Linear(hidden_total, latent_dim)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_total)
        self.decoder = nn.GRU(
            system_input_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.output = nn.Linear(self.hidden_dim, response_dim)

    def forward(
        self,
        system_inputs: torch.Tensor,
        responses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, hidden = self.encoder(torch.cat([system_inputs, responses], dim=-1))
        flat_hidden = hidden.transpose(0, 1).reshape(system_inputs.shape[0], -1)
        mu = self.hidden_to_mu(flat_hidden)
        logvar = self.hidden_to_logvar(flat_hidden)
        if self.training:
            latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            latent = mu
        decoder_hidden = self.latent_to_hidden(latent).reshape(
            system_inputs.shape[0], self.num_layers, self.hidden_dim,
        ).transpose(0, 1).contiguous()
        decoded, _ = self.decoder(system_inputs, decoder_hidden)
        return self.output(decoded), mu, logvar


def train_dyad(
    model: DyAD,
    system_inputs: np.ndarray,
    responses: np.ndarray,
    val_inputs: np.ndarray,
    val_responses: np.ndarray,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    kl_weight: float = 1.0,
) -> Dict[str, list]:
    """Train DyAD with the paper's reconstruction and KL objectives."""
    train_ds = TensorDataset(
        torch.as_tensor(system_inputs, dtype=torch.float32),
        torch.as_tensor(responses, dtype=torch.float32),
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_ds = TensorDataset(
        torch.as_tensor(val_inputs, dtype=torch.float32),
        torch.as_tensor(val_responses, dtype=torch.float32),
    ) if len(val_inputs) else None
    val_loader = DataLoader(val_ds, batch_size=batch_size) if val_ds else None
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_state = deepcopy(model.state_dict())
    best_val = float("inf")
    for epoch in range(1, max(1, epochs) + 1):
        model.train()
        total = count = 0
        for inputs, target in loader:
            inputs, target = inputs.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction, mu, logvar = model(inputs, target)
            reconstruction = nn.functional.mse_loss(prediction, target)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
            loss = 10.0 * reconstruction + float(kl_weight) * kl
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(inputs)
            count += len(inputs)
        train_loss = total / max(1, count)
        model.eval()
        val_total = val_count = 0
        if val_loader is not None:
            with torch.no_grad():
                for inputs, target in val_loader:
                    inputs, target = inputs.to(device), target.to(device)
                    prediction, mu, logvar = model(inputs, target)
                    reconstruction = nn.functional.mse_loss(prediction, target)
                    kl = -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
                    loss = 10.0 * reconstruction + float(kl_weight) * kl
                    val_total += float(loss) * len(inputs)
                    val_count += len(inputs)
        val_loss = val_total / max(1, val_count) if val_count else train_loss
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"  DyAD epoch {epoch:03d}/{epochs}: train={train_loss:.6f}, val={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


def score_dyad(
    model: DyAD,
    system_inputs: np.ndarray,
    responses: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(system_inputs) == 0:
        return np.array([], dtype=float), np.empty((0, responses.shape[-1]))
    loader = DataLoader(TensorDataset(
        torch.as_tensor(system_inputs, dtype=torch.float32),
        torch.as_tensor(responses, dtype=torch.float32),
    ), batch_size=batch_size, shuffle=False)
    scores, per_feature = [], []
    model.eval()
    with torch.no_grad():
        for inputs, target in loader:
            inputs, target = inputs.to(device), target.to(device)
            prediction, _, _ = model(inputs, target)
            feature_mse = (prediction - target).square().mean(dim=1)
            per_feature.append(feature_mse.cpu().numpy())
            scores.append(feature_mse.mean(dim=1).cpu().numpy())
    return np.concatenate(scores), np.concatenate(per_feature)


class PressureTemperatureCNN(nn.Module):
    """CNN branch from Cheng et al., Science Bulletin 2026."""

    def __init__(self, seq_len: int, feature_dim: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(feature_dim, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(64, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
        )
        flattened = 32 * (seq_len // 4)
        self.classifier = nn.Sequential(
            nn.Linear(flattened, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x.transpose(1, 2)).flatten(1)
        return self.classifier(x)


class PressureTemperatureANN(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.flatten(1))


def _train_classifier(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> Dict[str, list]:
    dataset = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters())
    history = {"train_loss": []}
    for epoch in range(1, max(1, epochs) + 1):
        model.train()
        total = count = 0
        for inputs, target in loader:
            inputs, target = inputs.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(inputs), target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(inputs)
            count += len(inputs)
        epoch_loss = total / max(1, count)
        history["train_loss"].append(epoch_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  P-T classifier epoch {epoch:03d}/{epochs}: loss={epoch_loss:.6f}")
    return history


def train_pressure_temperature_ensemble(
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    epochs: int = 200,
    batch_size: int = 128,
    seed: int = 42,
):
    """Train the paper's CNN, ANN and 300-tree RF hard-voting ensemble."""
    from sklearn.ensemble import RandomForestClassifier

    if len(np.unique(y)) != 2:
        raise ValueError("P-T ensemble requires both normal and fault training experiments.")
    cnn = PressureTemperatureCNN(x.shape[1], x.shape[2])
    ann = PressureTemperatureANN(x.shape[1] * x.shape[2])
    histories = {
        "cnn": _train_classifier(cnn, x, y, device, epochs, batch_size),
        "ann": _train_classifier(ann, x, y, device, epochs, batch_size),
    }
    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=int(seed),
        n_jobs=-1,
        class_weight="balanced",
    )
    rf.fit(x.reshape(len(x), -1), y)
    return {"cnn": cnn, "ann": ann, "rf": rf}, histories


def score_pressure_temperature_ensemble(
    models: dict,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(x) == 0:
        return np.array([], dtype=float), np.empty((0, 3), dtype=float)
    loader = DataLoader(torch.as_tensor(x, dtype=torch.float32), batch_size=batch_size)
    branch_probabilities = {"cnn": [], "ann": []}
    with torch.no_grad():
        for name in ("cnn", "ann"):
            models[name].eval()
            for inputs in loader:
                probability = torch.softmax(models[name](inputs.to(device)), dim=1)[:, 1]
                branch_probabilities[name].append(probability.cpu().numpy())
            loader = DataLoader(torch.as_tensor(x, dtype=torch.float32), batch_size=batch_size)
    cnn_p = np.concatenate(branch_probabilities["cnn"])
    ann_p = np.concatenate(branch_probabilities["ann"])
    rf_p = models["rf"].predict_proba(x.reshape(len(x), -1))[:, 1]
    branches = np.column_stack([cnn_p, ann_p, rf_p])
    mean_probability = branches.mean(axis=1)
    hard_vote = (np.sum(branches >= 0.5, axis=1) >= 2).astype(float)
    # Preserve the paper's hard-vote decision exactly at threshold 0.5 while
    # retaining within-class probability ordering for ROC/AUC calculations.
    score = 0.5 * hard_vote + 0.5 * mean_probability
    return score, branches
