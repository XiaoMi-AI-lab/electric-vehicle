"""Heat-pump compressor map from the 4D simulation tables stored in inputs/cop/compressor_map.npz.

For a mode ('cool' or 'heat'), ambient temperature and refrigerant temperature (evaporating
temperature for cooling, condensing temperature for heating) the map gives
  * the capacity range of the compressor: water-side heat at the lowest / highest accepted rpm;
  * the compressor electric power needed for a water-side heat |Q|.
Bilinear interpolation over (ambient, refrigerant temperature) with inputs clipped to the table
axes. Inside a slice the power is interpolated against capacity; outside a slice's capacity
range the COP of its nearest end is kept (P = Q / COP_end).
"""
import numpy as np


class CompressorMap:
    def __init__(self, npz_path, mode):
        z = np.load(npz_path)
        self.mode = mode
        self.ambient, self.temp = z[f"{mode}_ambient"], z[f"{mode}_temp"]
        self.n, self.Q, self.P = z[f"{mode}_n"], z[f"{mode}_Q"], z[f"{mode}_P"]
        self.q_min = self.Q[:, :, 0]
        self.q_max = np.take_along_axis(self.Q, (self.n - 1)[:, :, None], axis=2)[:, :, 0]

    @staticmethod
    def _locate(axis, x):
        x = min(max(float(x), axis[0]), axis[-1])
        i = min(max(int(np.searchsorted(axis, x, side="right")) - 1, 0), len(axis) - 2)
        return i, (x - axis[i]) / (axis[i + 1] - axis[i])

    def _corners(self, ambient, temp):
        i, wa = self._locate(self.ambient, ambient)
        j, wt = self._locate(self.temp, temp)
        return ((i, j, (1 - wa) * (1 - wt)), (i + 1, j, wa * (1 - wt)),
                (i, j + 1, (1 - wa) * wt), (i + 1, j + 1, wa * wt))

    def limits(self, ambient, temp):
        """(minimum, maximum) water-side heat in W at the lowest / highest accepted rpm."""
        corners = self._corners(ambient, temp)
        return (float(sum(w * self.q_min[i, j] for i, j, w in corners)),
                float(sum(w * self.q_max[i, j] for i, j, w in corners)))

    def _slice_power(self, i, j, q):
        n = self.n[i, j]
        Q, P = self.Q[i, j, :n], self.P[i, j, :n]
        if q <= Q[0]:
            return q * P[0] / Q[0]
        if q >= Q[-1]:
            return q * P[-1] / Q[-1]
        return float(np.interp(q, Q, P))

    def power(self, ambient, temp, q):
        """Compressor electric power (W) for water-side heat |q| (W)."""
        return float(sum(w * self._slice_power(i, j, abs(q)) for i, j, w in self._corners(ambient, temp)))
