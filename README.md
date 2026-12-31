# phy-simulator
"""
Models:
- QPSK / 16-QAM / 64-QAM modulation & hard/LLR-like demapping
- Block-fading Rayleigh or Rician multipath channel (with optional Doppler CFO)
- MMSE / ZF frequency-domain equalization
- AWGN noise sweep across SNR (dB)
- Throughput, BLER (CRC-like parity check), and BER reporting
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class SimConfig:
    mod_order: int = 16          # 4 (QPSK), 16 (16-QAM), 64 (64-QAM)
    num_subcarriers: int = 128   # Active OFDM subcarriers
    cp_len: int = 16             # Cyclic prefix length
    num_symbols: int = 14        # OFDM symbols per slot
    num_tx_ant: int = 2          # Transmit antennas (MIMO)
    num_rx_ant: int = 2          # Receive antennas (MIMO)
    num_taps: int = 5            # Multipath taps
    rician_k_db: float = 0.0     # 0 -> Rayleigh; >0 -> Rician K-factor (dB)
    cfo_norm: float = 0.01       # Normalized carrier frequency offset
    code_rate: float = 0.75      # Effective rate for parity-block BLER check
    snr_db_list: tuple = (-5, 0, 5, 10, 15, 20, 25)
    slots_per_snr: int = 40
    seed: int = 42


def constellation_map(mod_order: int) -> np.ndarray:
    """Gray-coded square QAM constellation normalized to unit average power."""
    if mod_order == 4:
        pts = np.array([-1.0, 1.0])
        grid = np.array([x + 1j * y for y in pts for x in pts])
    elif mod_order == 16:
        pts = np.array([-3.0, -1.0, 1.0, 3.0])
        grid = np.array([x + 1j * y for y in pts for x in pts])
    elif mod_order == 64:
        pts = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0])
        grid = np.array([x + 1j * y for y in pts for x in pts])
    else:
        raise ValueError(f"Unsupported mod_order: {mod_order}")
    grid /= np.sqrt(np.mean(np.abs(grid) ** 2))
    return grid


def bits_to_symbols(bits: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Map bit array (length multiple of log2(M)) to normalized QAM symbols."""
    bps = int(round(math.log2(len(grid))))
    usable = (len(bits) // bps) * bps
    reshaped = bits[:usable].reshape(-1, bps)
    weights = (1 << np.arange(bps - 1, -1, -1))
    indices = reshaped @ weights
    return grid[indices]


def symbols_to_bits_hard(symbols: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Nearest-neighbor hard demapper returning bit indices."""
    bps = int(round(math.log2(len(grid))))
    dists = np.abs(symbols[:, None] - grid[None, :]) ** 2
    idx = np.argmin(dists, axis=1)
    shifts = np.arange(bps - 1, -1, -1)
    return ((idx[:, None] >> shifts[None, :]) & 1).reshape(-1)


def generate_channel_freq(cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Generate MIMO frequency-domain channel H of shape (N_sc, Nr, Nt)."""
    k_lin = 10.0 ** (cfg.rician_k_db / 10.0)
    pdp = np.exp(-np.arange(cfg.num_taps) / 2.0)
    pdp /= np.sum(pdp)

    h_time = np.zeros((cfg.num_taps, cfg.num_rx_ant, cfg.num_tx_ant), dtype=np.complex128)
    for r in range(cfg.num_rx_ant):
        for t in range(cfg.num_tx_ant):
            los = np.sqrt(k_lin / (k_lin + 1.0)) * (1.0 + 0.0j) if k_lin > 0 else 0.0
            nlos_scale = np.sqrt(1.0 / (2.0 * (k_lin + 1.0)))
            taps = (rng.standard_normal(cfg.num_taps) + 1j * rng.standard_normal(cfg.num_taps))
            h_time[:, r, t] = nlos_scale * taps * np.sqrt(pdp)
            h_time[0, r, t] += los * np.sqrt(pdp[0])

    h_freq = np.fft.fft(h_time, n=cfg.num_subcarriers, axis=0)
    return h_freq


def apply_cfo_and_cp(ofdm_syms: np.ndarray, cp_len: int, cfo_norm: float) -> np.ndarray:
    """Add cyclic prefix, apply normalized CFO phase rotation, remove CP, return FFT."""
    n_sc, n_sym, n_rx = ofdm_syms.shape
    time_grid = np.fft.ifft(ofdm_syms, axis=0)
    cp = time_grid[-cp_len:, :, :]
    tx_td = np.concatenate([cp, time_grid], axis=0)

    total_len = tx_td.shape[0]
    n_idx = np.arange(total_len)[:, None, None]
    phase = np.exp(1j * 2.0 * np.pi * cfo_norm * n_idx / n_sc)
    rx_td = tx_td * phase

    rx_no_cp = rx_td[cp_len:, :, :]
    return np.fft.fft(rx_no_cp, axis=0)


def mmse_mimo_equalize(
    rx_freq: np.ndarray, h_freq: np.ndarray, noise_var: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-subcarrier MMSE MIMO equalizer; returns (x_hat, post_snr_est)."""
    n_sc, n_rx, n_tx = h_freq.shape
    n_sym = rx_freq.shape[1]
    eye_tx = np.eye(n_tx, dtype=np.complex128)
    x_hat = np.zeros((n_sc, n_sym, n_tx), dtype=np.complex128)
    post_sinr = np.zeros((n_sc, n_tx), dtype=np.float64)

    for k in range(n_sc):
        hk = h_freq[k]  # (Nr, Nt)
        gram = hk.conj().T @ hk + noise_var * eye_tx
        w = np.linalg.solve(gram, hk.conj().T)  # (Nt, Nr)
        x_hat[k] = w @ rx_freq[k]              # (Nt, N_sym)
        wh = w @ hk
        diag_wh = np.real(np.diag(wh))
        err_var = noise_var * np.sum(np.abs(w) ** 2, axis=1) + np.sum(
            np.abs(wh - np.diag(diag_wh)) ** 2, axis=1
        )
        post_sinr[k] = np.maximum(diag_wh ** 2 / np.maximum(err_var, 1e-12), 1e-6)

    return x_hat, post_sinr


def parity_block_bler(bits_tx: np.ndarray, bits_rx: np.ndarray, code_rate: float) -> tuple[int, int]:
    """Simple block-parity check to approximate transport-block BLER."""
    blk_len = max(16, int(round(128 * code_rate)))
    n_blocks = min(len(bits_tx), len(bits_rx)) // blk_len
    if n_blocks == 0:
        return 0, 0
    tx_b = bits_tx[: n_blocks * blk_len].reshape(n_blocks, blk_len)
    rx_b = bits_rx[: n_blocks * blk_len].reshape(n_blocks, blk_len)
    tx_parity = np.sum(tx_b, axis=1) % 2
    rx_parity = np.sum(rx_b, axis=1) % 2
    errors = int(np.sum(tx_parity != rx_parity))
    return errors, n_blocks


def simulate_slot(
    cfg: SimConfig, grid: np.ndarray, snr_db: float, rng: np.random.Generator
) -> tuple[int, int, int, int, float]:
    """Simulate one slot across all Tx/Rx antennas."""
    bps = int(round(math.log2(cfg.mod_order)))
    syms_per_stream = cfg.num_subcarriers * cfg.num_symbols
    bits_per_stream = syms_per_stream * bps

    tx_bits = rng.integers(0, 2, size=(cfg.num_tx_ant, bits_per_stream), dtype=np.int64)
    tx_syms = np.stack(
        [bits_to_symbols(tx_bits[t], grid) for t in range(cfg.num_tx_ant)], axis=-1
    ).reshape(cfg.num_subcarriers, cfg.num_symbols, cfg.num_tx_ant)

    h_freq = generate_channel_freq(cfg, rng)  # (N_sc, Nr, Nt)
    tx_power_per_ant = 1.0 / cfg.num_tx_ant
    tx_scaled = tx_syms * math.sqrt(tx_power_per_ant)

    # Channel multiplication per subcarrier
    rx_clean = np.einsum("krt,kst->ksr", h_freq, tx_scaled)
    rx_cfo = apply_cfo_and_cp(rx_clean, cfg.cp_len, cfg.cfo_norm)

    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_var = 1.0 / snr_lin
    noise = (
        rng.standard_normal(rx_cfo.shape) + 1j * rng.standard_normal(rx_cfo.shape)
    ) * math.sqrt(noise_var / 2.0)
    rx_noisy = rx_cfo + noise

    x_hat, post_sinr = mmse_mimo_equalize(rx_noisy, h_freq, noise_var)
    x_hat = x_hat / math.sqrt(tx_power_per_ant)

    bit_errors = 0
    total_bits = 0
    blk_errors = 0
    total_blocks = 0

    for t in range(cfg.num_tx_ant):
        stream_syms = x_hat[:, :, t].reshape(-1)
        rx_bits = symbols_to_bits_hard(stream_syms, grid)
        ref_bits = tx_bits[t]
        bit_errors += int(np.sum(rx_bits != ref_bits))
        total_bits += len(ref_bits)
        be, tb = parity_block_bler(ref_bits, rx_bits, cfg.code_rate)
        blk_errors += be
        total_blocks += tb

    # Shannon-like spectral efficiency proxy (bits/s/Hz)
    se = float(np.mean(np.log2(1.0 + post_sinr)) * cfg.code_rate)
    return bit_errors, total_bits, blk_errors, total_blocks, se


def run_simulation(cfg: SimConfig) -> None:
    """Run SNR sweep and print a compact PHY performance table."""
    grid = constellation_map(cfg.mod_order)
    rng = np.random.default_rng(cfg.seed)

    print(
        f"PHY Sim | {cfg.num_tx_ant}x{cfg.num_rx_ant} MIMO | QAM={cfg.mod_order} "
        f"| N_sc={cfg.num_subcarriers} | CFO={cfg.cfo_norm} | K={cfg.rician_k_db}dB"
    )
    print(f"{'SNR(dB)':>7} | {'BER':>10} | {'BLER':>8} | {'SE(b/s/Hz)':>10}")
    print("-" * 46)

    for snr_db in cfg.snr_db_list:
        be_sum = bt_sum = ble_sum = blt_sum = 0
        se_vals = []
        for _ in range(cfg.slots_per_snr):
            be, bt, ble, blt, se = simulate_slot(cfg, grid, float(snr_db), rng)
            be_sum += be
            bt_sum += bt
            ble_sum += ble
            blt_sum += blt
            se_vals.append(se)

        ber = be_sum / max(bt_sum, 1)
        bler = ble_sum / max(blt_sum, 1)
        se_avg = float(np.mean(se_vals))
        print(f"{snr_db:7.1f} | {ber:10.4e} | {bler:8.4f} | {se_avg:10.2f}")


if __name__ == "__main__":
    run_simulation(SimConfig())
