import numpy as np


def positional_encoding(
    seq_len: int, d_model: int, base: float = 10000.0
) -> np.ndarray:
  """Returns a NumPy array of shape (seq_len, d_model) with sinusoidal positional encodings."""
  positions = np.arange(seq_len, dtype=np.float64)[:, np.newaxis]  # (seq_len, 1)
  num_freqs = (d_model + 1) // 2  # ceil(d_model / 2)
  freq_indices = np.arange(num_freqs, dtype=np.float64)[np.newaxis, :]  # (1, num_freqs)

  # Compute inverse frequencies in log space for numerical stability
  inv_freq = np.exp(-(2.0 * freq_indices / d_model) * np.log(base))
  angles = positions * inv_freq  # (seq_len, num_freqs)

  pe = np.zeros((seq_len, d_model), dtype=np.float64)
  pe[:, 0::2] = np.sin(angles)

  cos_cols = d_model // 2
  if cos_cols > 0:
    pe[:, 1::2] = np.cos(angles[:, :cos_cols])

  return pe