"""Trainable number relations and causal relations between historical draws.

Records have 101 columns: original features 0..96, historical index delta,
direction, predecessor flag, and normalized date. All enter the combination
encoder before attention. The legal autoregressive decoder and index head are
shared with AutoregressiveSetNetwork; no older implementation is modified.
"""

import math

import numpy as np
from scipy.special import expit

from autoregressive_network import AutoregressiveSetNetwork, _integer


class RelationalSetNetwork(AutoregressiveSetNetwork):
    def __init__(self, latent=12, hidden=24, number_dim=8, key_dim=8, l2=0.003,
                 index_loss_weight=0.1, max_iter=250, max_seconds=40.0,
                 threads=4, seed=42):
        super().__init__(latent=latent, hidden=hidden, l2=l2,
                         index_loss_weight=index_loss_weight, max_iter=max_iter,
                         max_seconds=max_seconds, threads=threads, seed=seed)
        self.number_dim = _integer(number_dim, "number_dim")
        self.key_dim = _integer(key_dim, "key_dim")
        self.attention_epsilon = 1e-3

    def _initialize(self, record_width, query_width=3):
        if record_width != 101:
            raise ValueError("Relational records require 101 columns, including historical changes before the date.")
        super()._initialize(record_width, query_width)
        self.shapes_["encoder_weight"] = (record_width + 2 * self.number_dim, self.latent)
        self.shapes_.update({
            "number_embedding": (45, self.number_dim),
            "attention_query_weight": (self.latent, self.key_dim),
            "attention_query_bias": (self.key_dim,),
            "attention_key_weight": (self.latent, self.key_dim),
            "attention_key_bias": (self.key_dim,),
            "attention_value_weight": (self.latent, self.latent),
            "attention_value_bias": (self.latent,),
            "relation_weight": (self.latent, self.latent),
            "relation_bias": (self.latent,),
        })
        rng = np.random.default_rng(self.seed)
        arrays, offset = [], 0
        self.slices_ = {}
        for name, shape in self.shapes_.items():
            size = math.prod(shape)
            self.slices_[name] = slice(offset, offset + size)
            offset += size
            if name.endswith("bias"):
                values = np.zeros(size)
            else:
                scale = 1 / math.sqrt(shape[0])
                if name in ("output_weight", "index_weight"):
                    scale *= 0.05
                elif name == "relation_weight":
                    scale *= 0.1
                elif name == "number_embedding":
                    scale = 1 / math.sqrt(self.number_dim)
                values = rng.normal(0.0, scale, size)
            arrays.append(values)
        self.theta_ = np.concatenate(arrays)

    @staticmethod
    def _validate_context(records, prefixes, queries):
        x, p, q = AutoregressiveSetNetwork._validate_context(records, prefixes, queries)
        if x.shape[1] != 101:
            raise ValueError("Relational records require exactly 101 features.")
        if np.any(np.diff(x[:, -1]) < 0):
            raise ValueError("Relational records must be in chronological order.")
        return x, p, q

    @staticmethod
    def _number_indices(x):
        """Recover five actual numbers, including the zero-centered pool N=5."""
        raw_maxima = x[:, 96] * 45
        maxima = np.rint(raw_maxima).astype(np.int64)
        if (np.any(maxima < 5) or np.any(maxima > 45)
                or not np.allclose(raw_maxima, maxima, atol=2e-6, rtol=0)):
            raise ValueError("Record pool features must represent an integer pool size 5..45.")
        availability = x[:, 45:90]
        expected = np.arange(45)[None, :] < maxima[:, None]
        if not np.allclose(availability, expected, atol=2e-6, rtol=0):
            raise ValueError("Availability features must match each record's pool.")
        raw_membership = x[:, :45] + availability * (5 / maxima[:, None])
        membership = np.rint(raw_membership).astype(np.int64)
        if (not np.allclose(raw_membership, membership, atol=2e-6, rtol=0)
                or np.any((membership < 0) | (membership > 1))
                or np.any(membership.sum(axis=1) != 5)
                or np.any(membership > expected)):
            raise ValueError("Centered record features must encode five distinct eligible numbers.")
        return np.flatnonzero(membership).reshape(len(x), 5) % 45

    def _relational_states(self, weights, x):
        indices = self._number_indices(x)
        embedded = weights["number_embedding"][indices]
        embedding_sum = embedded.sum(axis=1)
        embedding_mean = embedding_sum / 5
        # Average of the ten unordered pairwise elementwise products.
        pair_mean = (embedding_sum * embedding_sum - np.sum(embedded * embedded, axis=1)) / 20
        encoded_input = np.concatenate([x, embedding_mean, pair_mean], axis=1)
        state = np.tanh(encoded_input @ weights["encoder_weight"] + weights["encoder_bias"])
        query_tanh = np.tanh(state @ weights["attention_query_weight"] + weights["attention_query_bias"])
        key_tanh = np.tanh(state @ weights["attention_key_weight"] + weights["attention_key_bias"])
        query = query_tanh + 1 + self.attention_epsilon
        key = key_tanh + 1 + self.attention_epsilon
        value = np.tanh(state @ weights["attention_value_weight"] + weights["attention_value_bias"])

        products = key[:, :, None] * value[:, None, :]
        key_prefix = np.concatenate([np.zeros((1, self.key_dim)), np.cumsum(key[:-1], axis=0)], axis=0)
        product_prefix = np.concatenate([np.zeros((1, self.key_dim, self.latent)),
                                          np.cumsum(products[:-1], axis=0)], axis=0)
        denominator = np.einsum("nk,nk->n", query, key_prefix)
        denominator[0] = 1.0  # The first record has no predecessors and receives zero attention.
        attention = np.einsum("nk,nkl->nl", query, product_prefix) / denominator[:, None]
        relational = np.tanh(state + attention @ weights["relation_weight"] + weights["relation_bias"])
        return relational, {
            "indices": indices, "embedded": embedded, "embedding_sum": embedding_sum,
            "pair_mean": pair_mean, "encoded_input": encoded_input, "state": state,
            "query": query, "key": key, "value": value,
            "query_tanh": query_tanh, "key_tanh": key_tanh,
            "key_prefix": key_prefix, "product_prefix": product_prefix,
            "denominator": denominator, "attention": attention, "relational": relational,
        }

    def _context(self, weights, x, prefixes, queries):
        relational, cache = self._relational_states(weights, x)
        offsets = np.clip(x[:, -1] - self.date_reference_,
                          -self.date_exponent_clip_, self.date_exponent_clip_)
        date_weights = np.exp(np.clip(offsets[:, None] * np.asarray(self.date_scales_),
                                      -self.date_exponent_clip_, self.date_exponent_clip_))
        sums = np.vstack([np.zeros((1, self.latent)), np.cumsum(relational, axis=0)])
        square_sums = np.vstack([np.zeros((1, self.latent)), np.cumsum(relational * relational, axis=0)])
        weighted_sums = np.concatenate([np.zeros((1, 2, self.latent)),
                                        np.cumsum(relational[:, None, :] * date_weights[:, :, None], axis=0)], axis=0)
        weight_sums = np.vstack([np.zeros((1, 2)), np.cumsum(date_weights, axis=0)])
        denominators = weight_sums[prefixes]
        weighted_means = weighted_sums[prefixes] / denominators[:, :, None]
        context = np.concatenate([sums[prefixes] / prefixes[:, None],
                                  square_sums[prefixes] / prefixes[:, None],
                                  weighted_means[:, 0], weighted_means[:, 1], queries], axis=1)
        cache.update(date_weights=date_weights, pool_denominators=denominators)
        return context, cache

    def _context_gradient(self, weights, x, prefixes, dcontext, cache):
        blocks = dcontext[:, :4 * self.latent].reshape(len(prefixes), 4, self.latent)
        divisors = np.column_stack([prefixes, prefixes, cache["pool_denominators"]])
        adjoints = np.zeros((len(x) + 1, 4, self.latent))
        np.add.at(adjoints, prefixes, blocks / divisors[:, :, None])
        suffix = np.cumsum(adjoints[::-1], axis=0)[::-1][1:]
        relational = cache["relational"]
        drelational = suffix[:, 0] + 2 * relational * suffix[:, 1]
        drelational += np.sum(cache["date_weights"][:, :, None] * suffix[:, 2:], axis=1)
        dresidual = drelational * (1 - relational * relational)
        gradient = {
            "relation_weight": cache["attention"].T @ dresidual,
            "relation_bias": dresidual.sum(axis=0),
        }
        dstate = dresidual.copy()
        dattention = dresidual @ weights["relation_weight"].T
        dnumerator = dattention / cache["denominator"][:, None]
        ddenominator = -np.sum(dattention * cache["attention"], axis=1) / cache["denominator"]
        dquery = np.einsum("nkl,nl->nk", cache["product_prefix"], dnumerator)
        dquery += ddenominator[:, None] * cache["key_prefix"]
        dproduct_prefix = cache["query"][:, :, None] * dnumerator[:, None, :]
        dkey_prefix = ddenominator[:, None] * cache["query"]
        # Record j affects attention queries strictly AFTER j, never its own.
        product_suffix = np.cumsum(dproduct_prefix[::-1], axis=0)[::-1]
        key_suffix = np.cumsum(dkey_prefix[::-1], axis=0)[::-1]
        dproducts = np.concatenate([product_suffix[1:], np.zeros((1, self.key_dim, self.latent))], axis=0)
        dkeys = np.concatenate([key_suffix[1:], np.zeros((1, self.key_dim))], axis=0)
        dkeys += np.einsum("nkl,nl->nk", dproducts, cache["value"])
        dvalues = np.einsum("nk,nkl->nl", cache["key"], dproducts)
        projection_gradients = {
            "query": dquery * (1 - cache["query_tanh"] ** 2),
            "key": dkeys * (1 - cache["key_tanh"] ** 2),
            "value": dvalues * (1 - cache["value"] ** 2),
        }
        for name, delta in projection_gradients.items():
            gradient[f"attention_{name}_weight"] = cache["state"].T @ delta
            gradient[f"attention_{name}_bias"] = delta.sum(axis=0)
            dstate += delta @ weights[f"attention_{name}_weight"].T
        dencoder = dstate * (1 - cache["state"] ** 2)
        gradient["encoder_weight"] = cache["encoded_input"].T @ dencoder
        gradient["encoder_bias"] = dencoder.sum(axis=0)
        dinput = dencoder @ weights["encoder_weight"].T
        dmean = dinput[:, self.record_width_:self.record_width_ + self.number_dim]
        dpair = dinput[:, self.record_width_ + self.number_dim:]
        dembedded = dmean[:, None, :] / 5 + dpair[:, None, :] * (
            cache["embedding_sum"][:, None, :] - cache["embedded"]) / 10
        gradient["number_embedding"] = np.zeros_like(weights["number_embedding"])
        np.add.at(gradient["number_embedding"], cache["indices"].ravel(), dembedded.reshape(-1, self.number_dim))
        return gradient

    def _objective(self, theta, x, prefixes, queries, targets, maxima, index_targets=None):
        weights = self._unpack(theta)
        context, cache = self._context(weights, x, prefixes, queries)
        hidden, logp = self._teacher_forward(weights, context, targets, maxima)
        selected_logp = np.take_along_axis(logp, (targets - 1)[:, :, None], axis=2)[:, :, 0]
        if index_targets is None:
            index_targets = self._index_targets(targets, maxima)
        index_prediction = expit(context @ weights["index_weight"] + weights["index_bias"][0])
        error = index_prediction - index_targets
        loss = (-float(np.mean(selected_logp.sum(axis=1)))
                + self.index_loss_weight * float(np.mean(error * error))
                + 0.5 * self.l2 * float(np.mean(theta * theta)))
        dlogits = np.exp(logp)
        dlogits[np.arange(len(targets))[:, None], np.arange(5)[None, :], targets - 1] -= 1.0
        dlogits /= len(targets)
        dhidden = (dlogits @ weights["output_weight"].T) * (1 - hidden * hidden)
        hidden_sum = dhidden.sum(axis=1)
        dindex = (2 * self.index_loss_weight / len(targets)) * error * index_prediction * (1 - index_prediction)
        gradient = {
            "output_weight": hidden.reshape(-1, self.hidden).T @ dlogits.reshape(-1, 45),
            "output_bias": dlogits.sum(axis=(0, 1)),
            "context_weight": context.T @ hidden_sum,
            "decoder_bias": hidden_sum.sum(axis=0),
            "step_weight": dhidden.sum(axis=0),
            "prefix_weight": np.zeros_like(weights["prefix_weight"]),
            "index_weight": context.T @ dindex,
            "index_bias": np.asarray([dindex.sum()]),
        }
        future_hidden = np.cumsum(dhidden[:, ::-1], axis=1)[:, ::-1]
        for step in range(4):
            np.add.at(gradient["prefix_weight"], targets[:, step] - 1, future_hidden[:, step + 1])
        dcontext = hidden_sum @ weights["context_weight"].T
        dcontext += dindex[:, None] * weights["index_weight"][None, :]
        gradient.update(self._context_gradient(weights, x, prefixes, dcontext, cache))
        packed = np.concatenate([gradient[name].ravel() for name in self.shapes_])
        packed += self.l2 * theta / len(theta)
        return loss, packed

    def details(self):
        result = super().details()
        result.update({
            "architecture": "Learned number embeddings and pair products, causal linear attention between draws, multiscale history pooling and legal autoregressive decoder",
            "number_nodes": 45, "number_embedding_dimension": self.number_dim,
            "within_draw_relations": "Mean embedding and mean of all ten unordered elementwise pair products; shared learned embeddings",
            "combination_input_features": self.record_width_ + 2 * self.number_dim,
            "attention_key_dimension": self.key_dim,
            "attention_features": "tanh plus 1 plus epsilon; learned query, key and value projections",
            "attention_epsilon": self.attention_epsilon,
            "attention_scope": "Each historical draw attends strictly to earlier draws, excluding itself; no window cutoff",
            "attention_complexity": "O(records * key_dimension * latent_dimension), no quadratic attention matrix",
            "record_order": "Chronological; appended observations do not revise earlier relational states under fixed weights and features",
            "historical_change_features": {"normalized_index": 95, "index_delta": 97,
                                           "index_direction": 98, "has_previous": 99, "date": 100},
            "change_features_enter_before_relations": True,
            "direction_output": "Implied by predicted normalized index minus the last actual normalized index; no separate direction head",
        })
        return result
