"""
lstm_model.py
-------------
PyTorch LSTM classifier for 3-class stress detection.
Architecture:
  Input (batch, seq_len, n_features)
    → 2-layer LSTM (hidden=64)
    → Dropout
    → FC(64→32) → ReLU → Dropout
    → FC(32→n_classes)
    → Softmax (applied externally via CrossEntropyLoss)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional


class StressLSTM(nn.Module):

    def __init__(self,
                 input_size:  int   = 5,
                 hidden_size: int   = 64,
                 num_layers:  int   = 2,
                 num_classes: int   = 3,
                 dropout:     float = 0.3):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        last_hidden  = lstm_out[:, -1, :]   # take last timestep only
        dropped      = self.dropout(last_hidden)
        logits       = self.classifier(dropped)
        return logits


class LSTMTrainer:

    def __init__(self,
                 input_size:  int   = 5,
                 hidden_size: int   = 64,
                 num_layers:  int   = 2,
                 num_classes: int   = 3,
                 learning_rate: float = 1e-3,
                 dropout:     float = 0.3,
                 device:      Optional[str] = None):

        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        self.model = StressLSTM(
            input_size, hidden_size, num_layers, num_classes, dropout
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate
        )
        self.criterion = nn.CrossEntropyLoss()

        # Populated during training
        self.history = {
            'train_loss': [],
            'val_loss':   [],
            'val_acc':    []
        }

    def _to_loader(self, X: np.ndarray, y: np.ndarray,
                   batch_size: int, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.FloatTensor(X),
            torch.LongTensor(y)
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


    def train(self,
              X_train: np.ndarray, y_train: np.ndarray,
              X_val:   np.ndarray, y_val:   np.ndarray,
              epochs:     int = 30,
              batch_size: int = 64,
              patience:   int = 7) -> None:
        train_loader = self._to_loader(X_train, y_train, batch_size, shuffle=True)
        val_loader   = self._to_loader(X_val,   y_val,   batch_size, shuffle=False)

        best_val_loss = float('inf')
        patience_counter = 0
        best_weights = None

        for epoch in range(1, epochs + 1):
            self.model.train()
            train_loss = 0.0

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(X_batch)
                loss   = self.criterion(logits, y_batch)
                loss.backward()

                # Gradient clipping prevents exploding gradients in LSTM
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)
            self.model.eval()
            val_loss  = 0.0
            correct   = 0
            total     = 0

            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device)

                    logits   = self.model(X_batch)
                    loss     = self.criterion(logits, y_batch)
                    val_loss += loss.item()

                    preds    = logits.argmax(dim=1)
                    correct += (preds == y_batch).sum().item()
                    total   += y_batch.size(0)

            avg_val_loss = val_loss / len(val_loader)
            val_accuracy = correct / total

            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(avg_val_loss)
            self.history['val_acc'].append(val_accuracy)

            print(f'  Epoch {epoch:3d}/{epochs}  '
                  f'TrainLoss={avg_train_loss:.4f}  '
                  f'ValLoss={avg_val_loss:.4f}  '
                  f'ValAcc={val_accuracy:.3f}')
            if avg_val_loss < best_val_loss:
                best_val_loss    = avg_val_loss
                patience_counter = 0
                # Deep-copy best weights
                best_weights = {
                    k: v.clone() for k, v in self.model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'  Early stopping triggered at epoch {epoch}.')
                    break

        # Restore best weights
        if best_weights is not None:
            self.model.load_state_dict(best_weights)

    def predict_proba(self, X: np.ndarray,
                      batch_size: int = 128) -> np.ndarray:
        self.model.eval()
        loader = self._to_loader(
            X, np.zeros(len(X), dtype=np.int64), batch_size, shuffle=False
        )
        all_probs = []
        with torch.no_grad():
            for X_batch, _ in loader:
                X_batch = X_batch.to(self.device)
                logits  = self.model(X_batch)
                probs   = torch.softmax(logits, dim=1)
                all_probs.append(probs.cpu().numpy())

        return np.vstack(all_probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns predicted class indices, shape (N,)."""
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)
        print(f'  Model saved → {path}')

    def load(self, path: str) -> None:
        self.model.load_state_dict(
            torch.load(path, map_location=self.device)
        )
        self.model.eval()
        print(f'  Model loaded ← {path}')