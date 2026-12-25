"""Jedna neuronowa funkcja sklejona z trzech stanów: wzrost, spadek, stałość."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from scoring import mixed_loss


class SplineNetwork:
    """Sieć uczy nachyleń odcinków, a całkowanie składa je w jedną funkcję.

    z(t) = global_slope + sum_s v_s @ tanh(W_s @ B_s(t) + c_s)
    slope(t) = ReLU(z(t) - deadzone) - ReLU(-z(t) - deadzone)
    F(t) = level + integral slope(u) du

    Nachylenie jest stałe wewnątrz odcinka siatki. Wartość F jest ciągła,
    pochodna może zmieniać się skokowo. Sąsiednie odcinki zawsze łączą się.
    """

    def __init__(self, knots=(4, 8, 16), width=4, smoothness=1e-4,
                 weight_decay=1e-3, periodic_count=0, period_unit=1.0,
                 deadzone=0.005, seed=42, max_iter=1500, objective="mse",
                 direction_weight=0.2, value_weight=0.8, direction_temperature=0.05):
        self.knots = tuple(knots)
        self.width = width
        self.smoothness = smoothness
        self.weight_decay = weight_decay
        self.periodic_count = periodic_count
        self.period_unit = period_unit
        self.deadzone = deadzone
        self.seed = seed
        self.max_iter = max_iter
        self.objective = objective
        self.direction_weight = direction_weight
        self.value_weight = value_weight
        self.direction_temperature = direction_temperature

    @staticmethod
    def _time(x):
        values = np.asarray(x, dtype=float)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Czas musi być niepustym skończonym wektorem jednej zmiennej.")
        return values

    def _basis(self, normalized_time):
        result = []
        for spline in self.splines_:
            clipped = np.clip(normalized_time, 0, 1)
            result.append(spline(clipped) + (normalized_time - clipped)[:, None] * spline(clipped, nu=1))
        for frequency in self.frequencies_:
            phase = 2 * np.pi * frequency * normalized_time * self.span_ / self.period_unit
            result.append(np.column_stack([np.cos(phase), np.sin(phase)]))
        return result

    def _unpack(self, parameters):
        blocks, position = [], 2
        for count in self.block_sizes_:
            size = self.width * count
            weights = parameters[position:position + size].reshape(self.width, count)
            position += size
            bias = parameters[position:position + self.width]
            position += self.width
            output = parameters[position:position + self.width]
            position += self.width
            blocks.append((weights, bias, output))
        return parameters[:2], blocks

    def _raw_forward(self, parameters, bases):
        global_weights, blocks = self._unpack(parameters)
        components = [np.full(len(bases[0]), global_weights[1])]
        activations = []
        for basis, (weights, bias, output) in zip(bases, blocks):
            activation = np.tanh(basis @ weights.T + bias)
            activations.append(activation)
            components.append(activation @ output)
        return np.sum(components, axis=0), activations, components

    def _backward(self, parameters, bases, activations, sensitivity, smooth_only=False):
        _, blocks = self._unpack(parameters)
        gradients = [np.asarray([0.0, sensitivity.sum()])]
        for level, (basis, activation, (_, _, output)) in enumerate(zip(bases, activations, blocks)):
            if smooth_only and level >= len(self.knots):
                gradients.extend([np.zeros(self.width * basis.shape[1]), np.zeros(self.width), np.zeros(self.width)])
                continue
            hidden = sensitivity[:, None] * output * (1 - activation ** 2)
            gradients.extend([(hidden.T @ basis).ravel(), hidden.sum(axis=0), activation.T @ sensitivity])
        return np.concatenate(gradients)

    def _slopes(self, raw):
        return np.maximum(raw - self.deadzone, 0) - np.maximum(-raw - self.deadzone, 0)

    def _prediction_design(self, x):
        time = self._time(x)
        relative = (time - self.origin_) / self.period_unit
        if np.any(relative < -1e-10):
            raise ValueError("Funkcja jest zdefiniowana od początku historii treningowej.")
        count = max(1, int(np.ceil(relative.max())))
        intervals = np.minimum(np.floor(relative).astype(int), count - 1)
        fractions = relative - intervals
        midpoints = (np.arange(count) + 0.5) * self.period_unit / self.span_
        return intervals, fractions, self._basis(midpoints)

    @staticmethod
    def _integrate_slopes(slopes, intervals, fractions):
        cumulative = np.concatenate([[0.0], np.cumsum(slopes)])
        return cumulative[intervals] + fractions * slopes[intervals]

    def _objective(self, parameters):
        raw, activations, parts = self._raw_forward(parameters, self.training_bases_)
        slopes = self._slopes(raw)
        cumulative = np.concatenate([[0.0], np.cumsum(slopes)])
        prediction = parameters[0] + cumulative[self.observation_intervals_] + self.observation_fractions_ * slopes[self.observation_intervals_]
        if self.objective == "points":
            loss, output_gradient = mixed_loss(prediction, self.targets_, self.distance_weights_,
                                               self.direction_weight, self.value_weight, self.direction_temperature)
        else:
            error = prediction - self.targets_
            loss = float(np.mean(error ** 2))
            output_gradient = 2 * error / len(error)
        # Równoważne A.T @ gradient, ale bez kwadratowej macierzy całkowania.
        ending = np.bincount(self.observation_intervals_, weights=output_gradient, minlength=len(slopes))
        sensitivity = np.cumsum(ending[::-1])[::-1] - ending
        sensitivity += np.bincount(self.observation_intervals_,
                                   weights=output_gradient * self.observation_fractions_, minlength=len(slopes))
        sensitivity *= (np.abs(raw) > self.deadzone)
        gradient = self._backward(parameters, self.training_bases_, activations, sensitivity)
        gradient[0] = output_gradient.sum()

        # Regularyzacja zmienności nachylenia NIEOKRESOWEGO kontekstu.
        # Powtarzalne, ostre przejścia w części okresowej nie płacą tej kary.
        context = np.sum(parts[:len(self.knots) + 1], axis=0)
        changes = np.diff(context)
        if len(changes):
            loss += self.smoothness * float(np.mean(changes ** 2))
            local = 2 * self.smoothness * changes / len(changes)
            sensitivity = np.zeros_like(context)
            sensitivity[:-1] -= local
            sensitivity[1:] += local
            gradient += self._backward(parameters, self.training_bases_, activations, sensitivity, smooth_only=True)
        loss += float(np.sum(self.penalty_ * parameters ** 2))
        gradient += 2 * self.penalty_ * parameters
        return loss, gradient

    def _find_frequencies(self, time, targets):
        if not self.periodic_count:
            return []
        t = (time - self.origin_) / self.period_unit
        if t[-1] <= 2:
            return []
        residual = targets - np.polyval(np.polyfit(t, targets, 1), t)
        candidates = np.unique(np.concatenate([
            np.linspace(1 / t[-1], 0.5, max(512, 2 * len(t))),
            1 / np.arange(2, int(t[-1]) + 1, dtype=float),
        ]))
        powers = []
        for frequency in candidates:
            phase = 2 * np.pi * frequency * t
            design = np.column_stack([np.cos(phase), np.sin(phase), np.ones(len(t))])
            fitted = design @ np.linalg.lstsq(design, residual, rcond=None)[0]
            powers.append(float(np.sum(fitted ** 2)))
        selected = []
        for index in np.argsort(powers)[::-1]:
            frequency = float(candidates[index])
            if all(abs(frequency - previous) >= 1 / t[-1] for previous in selected):
                selected.append(frequency)
                if len(selected) == self.periodic_count:
                    break
        return selected

    def fit(self, x, y, combination_counts=None):
        time = self._time(x)
        targets = np.asarray(y, dtype=float)
        if targets.shape != time.shape or len(time) < 8 or not np.isfinite(targets).all():
            raise ValueError("Wymagane co najmniej 8 poprawnych par czas–wartość.")
        if np.any(np.diff(time) <= 0):
            raise ValueError("Czas treningu musi być ściśle rosnący.")
        if self.width < 1 or not self.knots or any(n < 4 for n in self.knots):
            raise ValueError("Niepoprawna architektura sieci splajnowej.")
        if min(self.smoothness, self.weight_decay, self.deadzone) < 0:
            raise ValueError("Kary regularyzacyjne i próg stałości muszą być nieujemne.")
        if self.period_unit <= 0 or self.periodic_count < 0:
            raise ValueError("Niepoprawne ustawienia okresowości.")
        if (self.objective not in ("mse", "points") or self.direction_weight < 0
                or self.value_weight <= 0 or self.direction_temperature <= 0):
            raise ValueError("Niepoprawna konfiguracja celu uczenia.")
        self.origin_, self.span_ = float(time[0]), float(time[-1] - time[0])
        self.targets_ = targets
        counts = np.asarray(combination_counts, dtype=float) if combination_counts is not None else np.full(len(time), np.inf)
        if counts.shape != targets.shape or np.any(counts < 1) or np.any(np.isnan(counts)):
            raise ValueError("Niepoprawne liczby kombinacji.")
        self.distance_weights_ = np.where(np.isfinite(counts), 1 - 1 / counts, 1.0)
        self.frequencies_ = self._find_frequencies(time, targets)
        self.block_sizes_ = self.knots + (2,) * len(self.frequencies_)
        self.splines_ = [CubicSpline(np.linspace(0, 1, n), np.eye(n), bc_type="natural") for n in self.knots]
        relative = (time - self.origin_) / self.period_unit
        count = max(1, int(np.ceil(relative.max())))
        self.observation_intervals_ = np.minimum(np.floor(relative).astype(int), count - 1)
        self.observation_fractions_ = relative - self.observation_intervals_
        midpoints = (np.arange(count) + 0.5) * self.period_unit / self.span_
        self.training_bases_ = self._basis(midpoints)
        rng = np.random.default_rng(self.seed)
        initial = [np.asarray([targets.mean(), 0.0])]
        penalties = [np.asarray([0.0, self.weight_decay])]
        for level, count in enumerate(self.block_sizes_):
            initial.extend([rng.normal(0, 0.3, self.width * count),
                            np.zeros(self.width), rng.normal(0, 0.05, self.width)])
            size = self.width * (count + 2)
            strength = 4 ** level if level < len(self.knots) else 1
            penalties.append(np.full(size, self.weight_decay * strength / size))
        self.penalty_ = np.concatenate(penalties)
        self.initial_parameters_ = np.concatenate(initial)
        result = minimize(self._objective, self.initial_parameters_, jac=True, method="L-BFGS-B",
                          options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-6, "maxls": 40})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise ValueError("Uczenie sieci zakończyło się niepoprawnymi wartościami.")
        self.parameters_ = result.x
        self.n_iter_ = int(result.nit)
        self.loss_ = float(result.fun)
        self.converged_ = bool(result.success)
        self.optimizer_message_ = str(result.message)
        return self

    def predict(self, x):
        intervals, fractions, bases = self._prediction_design(x)
        raw = self._raw_forward(self.parameters_, bases)[0]
        return self.parameters_[0] + self._integrate_slopes(self._slopes(raw), intervals, fractions)

    def components(self, x):
        intervals, fractions, bases = self._prediction_design(x)
        _, _, parts = self._raw_forward(self.parameters_, bases)
        names = (["global"] + [f"knots_{n}" for n in self.knots]
                 + [f"periodic_{i + 1}" for i in range(len(self.frequencies_))])
        cumulative = np.zeros_like(parts[0])
        previous = np.zeros(len(intervals))
        result = {}
        for i, (name, part) in enumerate(zip(names, parts)):
            cumulative += part
            curve = self.parameters_[0] + self._integrate_slopes(self._slopes(cumulative), intervals, fractions)
            result[name] = curve if i == 0 else curve - previous
            previous = curve
        return result

    def derivative(self, x, order=1):
        if order not in (1, 2):
            raise ValueError("Dostępna jest pierwsza lub druga pochodna.")
        time = self._time(x)
        relative = (time - self.origin_) / self.period_unit
        if np.any(relative < 0):
            raise ValueError("Data poprzedza początek funkcji.")
        interval = np.floor(relative).astype(int)
        bases = self._basis((interval + 0.5) * self.period_unit / self.span_)
        slopes = self._slopes(self._raw_forward(self.parameters_, bases)[0]) / self.period_unit
        if order == 1:
            # Na łączeniu zwracamy jawną konwencję pochodnej prawostronnej.
            return slopes
        result = np.zeros(len(time))
        is_join = np.isclose(relative, np.rint(relative), atol=1e-9, rtol=0)
        result[is_join] = np.nan  # klasyczna druga pochodna na łączeniach nie jest gwarantowana
        return result

    def states(self, x):
        return np.sign(self.derivative(x)).astype(int)

    def integral(self, start, end):
        if not np.isfinite([start, end]).all():
            raise ValueError("Granice całkowania muszą być skończone.")
        sign = 1 if end >= start else -1
        lower, upper = sorted([start, end])
        if lower < self.origin_:
            raise ValueError("Granica poprzedza początek funkcji.")
        joins = self.origin_ + np.arange(int(np.floor((lower - self.origin_) / self.period_unit)) + 1,
                                         int(np.ceil((upper - self.origin_) / self.period_unit))) * self.period_unit
        points = np.concatenate([[lower], joins, [upper]])
        values = self.predict(points)
        return sign * float(np.sum(np.diff(points) * (values[1:] + values[:-1]) / 2))

    def details(self):
        return {"type": "three_state_integrated_spline_network", "input": "date_in_days",
                "knots_per_scale": list(self.knots), "neurons_per_scale": self.width,
                "activation": "tanh context; three-state soft threshold slopes",
                "parameter_count": len(self.parameters_), "segment_days": self.period_unit,
                "flat_deadzone": self.deadzone, "smoothness": self.smoothness,
                "weight_decay": self.weight_decay,
                "periods_in_input_units": [self.period_unit / f for f in self.frequencies_],
                "periodic_count": len(self.frequencies_), "optimizer": "L-BFGS-B",
                "optimizer_iterations": self.n_iter_, "converged": self.converged_,
                "optimizer_message": self.optimizer_message_, "training_objective": self.loss_,
                "objective": self.objective, "direction_weight": self.direction_weight,
                "value_weight": self.value_weight, "direction_temperature": self.direction_temperature}

    def function_spec(self):
        global_weights, blocks = self._unpack(self.parameters_)
        branches = []
        for i, (weights, bias, output) in enumerate(blocks):
            basis = ({"type": "natural_cubic_cardinal_splines", "knots": np.linspace(0, 1, self.knots[i]).tolist(),
                      "extrapolation": "linear continuation of basis functions"}
                     if i < len(self.knots) else
                     {"type": "cos_sin", "frequency_cycles_per_input_unit": self.frequencies_[i - len(self.knots)] / self.period_unit})
            branches.append({"basis": basis, "weights": weights.tolist(),
                             "bias": bias.tolist(), "output_weights": output.tolist()})
        return {"formula": "F(x) = level + sum_i slope_i * clip((x-origin)/segment_days - i, 0, 1)",
                "slope_rule": "slope_i = ReLU(z_i-deadzone) - ReLU(-z_i-deadzone)",
                "context_rule": "z_i = global_slope + sum_s v_s @ tanh(W_s @ B_s(midpoint_i) + c_s)",
                "coordinate": "u=(x-origin)/span; x=Gregorian ordinal in days; midpoint_i=origin+(i+0.5)*segment_days",
                "origin": self.origin_, "span": self.span_, "segment_days": self.period_unit,
                "deadzone": self.deadzone, "level": float(global_weights[0]),
                "global_slope": float(global_weights[1]), "branches": branches, "details": self.details()}

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("splines_", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.splines_ = [CubicSpline(np.linspace(0, 1, n), np.eye(n), bc_type="natural") for n in self.knots]
