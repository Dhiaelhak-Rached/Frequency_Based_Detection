#!/usr/bin/env python3
"""Sample-clock synchronisation of independent USB audio devices.

Measured on the UMA-8 / UMA-16 pair: no sample is ever dropped, but the ADC timestamps the
drivers report jitter by about +-0.5 ms and wander by several hundred us. Timestamps are
therefore only used for a coarse estimate; the sample counters are the real clocks.

Each device is mapped onto the reference device's sample counter by a straight line
`n_dev = a + r * n_ref`:

  * coarse: from a least-squares fit of every timestamp since the stream started (ms level);
  * fine: from acoustic sync events. Each event (a broadband sound located by the microphone
    pairs, see `cross_array.measure_sync_event`) gives the exact device sample that matches a
    reference sample. One event fixes the offset; two or more also fix the rate ratio (clock drift).

`map()` returns the mapped index and its standard uncertainty, which grows with the time since the
last event; callers use it to decide whether cross-device phases can be trusted.
"""

from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np


class _StampFit:
    """Online least squares of timestamp vs sample index (centred to keep precision)."""

    def __init__(self):
        self.n0 = None
        self.t0 = None
        self.k = 0
        self.sn = self.st = self.snn = self.snt = self.stt = 0.0

    def add(self, n: float, t: float):
        if self.n0 is None:
            self.n0, self.t0 = n, t
        x, y = n - self.n0, t - self.t0
        self.k += 1
        self.sn += x
        self.st += y
        self.snn += x * x
        self.snt += x * y
        self.stt += y * y

    def fit(self) -> Optional[Tuple[float, float, float]]:
        """(seconds per sample, time at sample 0, std of the slope) or None."""
        if self.k < 3:
            return None
        sxx = self.snn - self.sn ** 2 / self.k
        if sxx <= 0.0:
            return None
        slope = (self.snt - self.sn * self.st / self.k) / sxx
        intercept = (self.st - slope * self.sn) / self.k
        resid = max(self.stt - self.st ** 2 / self.k - slope * (self.snt - self.sn * self.st / self.k), 0.0)
        sigma = np.sqrt(resid / max(self.k - 2, 1))
        return slope, self.t0 + intercept - slope * self.n0, sigma / np.sqrt(sxx)


class ClockSync:
    def __init__(
        self,
        reference_id: str,
        sample_rate: float,
        max_uncertainty_s: float = 20e-6,
        rate_floor_ppm: float = 2.0,
        max_events: int = 12,
    ):
        self.reference_id = reference_id
        self.sample_rate = float(sample_rate)
        self.max_uncertainty_s = max_uncertainty_s
        self.rate_floor = rate_floor_ppm * 1e-6
        self.max_events = max_events
        self.reset()

    def reset(self):
        self._fits: Dict[str, Dict[str, _StampFit]] = {}
        self.events: Dict[str, deque] = {}
        self.epoch = 0  # incremented whenever the fine mapping changes

    # --- coarse mapping from timestamps -------------------------------------------------
    def add_stamp(self, arr_id: str, first_index: int, adc_time: float, host_time: float):
        fits = self._fits.setdefault(arr_id, {"adc": _StampFit(), "host": _StampFit(), "adc_ok": True})
        if adc_time > 0.0:
            fits["adc"].add(first_index, adc_time)
        else:
            fits["adc_ok"] = False
        fits["host"].add(first_index, host_time)

    def _timestamp_source(self) -> str:
        """ADC time if every device provides it on a common time base, else the host clock."""
        fits = list(self._fits.values())
        if not fits or not all(f["adc_ok"] and f["adc"].fit() for f in fits):
            return "host"
        starts = [f["adc"].t0 for f in fits]
        return "adc" if max(starts) - min(starts) < 1.0 else "host"

    def _coarse(self, arr_id: str):
        """(ratio dn_dev/dn_ref, offset, std of the ratio) from timestamps, or None."""
        source = self._timestamp_source()
        ref = self._fits.get(self.reference_id, {}).get(source)
        dev = self._fits.get(arr_id, {}).get(source)
        if ref is None or dev is None:
            return None
        fr, fd = ref.fit(), dev.fit()
        if fr is None or fd is None:
            return None
        ratio = fr[0] / fd[0]
        offset = (fr[1] - fd[1]) / fd[0]
        sigma_ratio = np.hypot(fr[2] / fr[0], fd[2] / fd[0]) * ratio
        return ratio, offset, sigma_ratio

    # --- fine mapping from acoustic events ----------------------------------------------
    def add_event(self, arr_id: str, n_ref: float, n_dev: float, sigma_s: float):
        """A measured correspondence: device sample n_dev was captured with reference n_ref."""
        self.events.setdefault(arr_id, deque(maxlen=self.max_events)).append((float(n_ref), float(n_dev), float(sigma_s)))
        self.epoch += 1

    def map(self, arr_id: str, n_ref: float) -> Optional[Tuple[float, float]]:
        """(device sample index matching reference sample n_ref, standard uncertainty in s)."""
        if arr_id == self.reference_id:
            return float(n_ref), 0.0
        coarse = self._coarse(arr_id)
        events = list(self.events.get(arr_id, ()))
        if not events:
            if coarse is None:
                return None
            ratio, offset, _ = coarse
            return offset + ratio * n_ref, np.inf
        if coarse is not None:
            ratio_ts, _, sigma_ratio_ts = coarse
        else:
            ratio_ts, sigma_ratio_ts = 1.0, np.inf
        sigma_ratio_ts = max(sigma_ratio_ts, self.rate_floor)

        n = np.array([e[0] for e in events])
        m = np.array([e[1] for e in events])
        s = np.array([e[2] for e in events]) * self.sample_rate  # in samples
        span = np.ptp(n)
        if len(events) >= 2 and span > 0:
            # Weighted straight line through the events, with the timestamp ratio as a prior
            w = 1.0 / s ** 2
            nc = np.sum(w * n) / np.sum(w)
            prior_w = 1.0 / sigma_ratio_ts ** 2
            sxx = np.sum(w * (n - nc) ** 2)
            mc = np.sum(w * m) / np.sum(w)
            ratio = (np.sum(w * (n - nc) * (m - mc)) + prior_w * ratio_ts) / (sxx + prior_w)
            var_ratio = 1.0 / (sxx + prior_w)
            var_offset = 1.0 / np.sum(w)
            mapped = mc + ratio * (n_ref - nc)
            var = var_offset + (n_ref - nc) ** 2 * var_ratio
        else:
            n_e, m_e, s_e = events[-1][0], events[-1][1], s[-1]
            mapped = m_e + ratio_ts * (n_ref - n_e)
            var = s_e ** 2 + ((n_ref - n_e) * sigma_ratio_ts) ** 2
        return float(mapped), float(np.sqrt(var) / self.sample_rate)

    def synced(self, arr_id: str, n_ref: float) -> bool:
        mapped = self.map(arr_id, n_ref)
        return mapped is not None and mapped[1] <= self.max_uncertainty_s

    def drift_ppm(self, arr_id: str) -> Optional[float]:
        """Current clock-rate difference of the device, from events when available."""
        events = list(self.events.get(arr_id, ()))
        if len(events) >= 2 and np.ptp([e[0] for e in events]) > 0:
            n_end = events[-1][0]
            a = self.map(arr_id, n_end)
            b = self.map(arr_id, n_end - self.sample_rate)
            if a and b:
                return (a[0] - b[0] - self.sample_rate) / self.sample_rate * 1e6
        coarse = self._coarse(arr_id)
        return None if coarse is None else (coarse[0] - 1.0) * 1e6
