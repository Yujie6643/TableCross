"""Parameter-preserving controls for order-routing ablations."""
import torch


def routing_spec(config, routed_orders):
    strategy = getattr(config, "order_routing_strategy", "dynamic")
    if strategy not in ("dynamic", "fixed", "uniform"):
        raise ValueError("order_routing_strategy must be dynamic, fixed, or uniform")
    if not routed_orders or len(set(routed_orders)) != len(routed_orders):
        raise ValueError("routed_orders must be nonempty and unique")
    k = int(getattr(config, "order_top_k", 2))
    fixed = getattr(config, "order_fixed_orders", "")
    if isinstance(fixed, str):
        fixed = [name.strip().lower() for name in fixed.split(",") if name.strip()]
    if strategy == "fixed":
        if not 1 <= k <= len(routed_orders):
            raise ValueError("fixed routing requires 1 <= order_top_k <= number of routed orders")
        fixed = fixed or routed_orders[:k]
        if len(fixed) != k or len(set(fixed)) != k or any(n not in routed_orders for n in fixed):
            raise ValueError("order_fixed_orders must contain exactly order_top_k unique routed orders")
    return strategy, [routed_orders.index(n) for n in fixed] if strategy == "fixed" else []


def order_routing_weights(scores, top_k, strategy, fixed_indices):
    if strategy == "dynamic":
        values, indices = torch.topk(scores, k=top_k, dim=-1)
        values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-10)
        gates = torch.zeros_like(scores).scatter(-1, indices, values)
        return scores, indices, gates
    selected = fixed_indices if strategy == "fixed" else list(range(scores.shape[-1]))
    indices = torch.tensor(selected, device=scores.device, dtype=torch.long)
    indices = indices.expand(*scores.shape[:-1], len(selected))
    # Retain the router in the autograd graph with exactly zero gradient.
    # No straight-through estimator: these controls are input-independent.
    gates = (scores * 0.0).scatter(-1, indices, 1.0 / len(selected))
    return gates, indices, gates
