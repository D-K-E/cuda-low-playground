"""ir.py: a tiny ONNX-like graph IR and a numpy interpreter (drills 27-32; copied from edge-ml-prep).

A Graph is a list of Nodes. Every value is a named tensor: a graph input (fed at run
time), an initializer (a constant array, e.g. a weight), or a node output. Each tensor is
produced exactly once.

Ops: Add Sub Mul Div MatMul Relu Sigmoid Identity Transpose(perm) Reshape(shape)
     Conv(stride, pad) BatchNormalization(eps) ConvRelu(stride, pad)
Conv / ConvRelu inputs: x (N,C,H,W), w (O,C,kh,kw), optional b (O,).
BatchNormalization inputs: x, gamma, beta, mean, var; normalises axis 1.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    name: str
    op: str
    inputs: list
    outputs: list
    attrs: dict = field(default_factory=dict)


@dataclass
class Graph:
    nodes: list
    inputs: list
    outputs: list
    initializers: dict = field(default_factory=dict)

    def copy(self) -> "Graph":
        """A deep copy: change the copy freely, the original stays as it was."""
        return copy.deepcopy(self)

    def producers(self) -> dict:
        """tensor name -> the Node that produces it."""
        return {t: n for n in self.nodes for t in n.outputs}

    def consumers(self) -> dict:
        """tensor name -> list of Nodes that read it (in node order)."""
        out: dict = {}
        for n in self.nodes:
            for t in n.inputs:
                out.setdefault(t, []).append(n)
        return out

    def count(self, op: str) -> int:
        return sum(n.op == op for n in self.nodes)


def conv2d(x, w, b=None, stride=1, pad=0):
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    kh, kw = w.shape[2:]
    cols = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
    cols = cols[:, :, ::stride, ::stride]
    y = np.einsum("nchwij,ocij->nohw", cols, w)
    return y if b is None else y + b.reshape(1, -1, 1, 1)


def _channel(v, ndim):
    return v.reshape((1, -1) + (1,) * (ndim - 2))


def run_node(node: Node, args: list) -> list:
    """Evaluate one node on numpy arrays; returns its outputs as a list."""
    op, a = node.op, node.attrs
    if op == "Add":
        r = args[0] + args[1]
    elif op == "Sub":
        r = args[0] - args[1]
    elif op == "Mul":
        r = args[0] * args[1]
    elif op == "Div":
        r = args[0] / args[1]
    elif op == "MatMul":
        r = args[0] @ args[1]
    elif op == "Relu":
        r = np.maximum(args[0], 0)
    elif op == "Sigmoid":
        r = 1 / (1 + np.exp(-args[0]))
    elif op == "Identity":
        r = args[0]
    elif op == "Transpose":
        r = np.transpose(args[0], a.get("perm"))
    elif op == "Reshape":
        r = np.reshape(args[0], a["shape"])
    elif op in ("Conv", "ConvRelu"):
        r = conv2d(args[0], args[1], args[2] if len(args) > 2 else None,
                   a.get("stride", 1), a.get("pad", 0))
        if op == "ConvRelu":
            r = np.maximum(r, 0)
    elif op == "BatchNormalization":
        x, g, beta, mean, var = args
        nd = x.ndim
        r = _channel(g, nd) * (x - _channel(mean, nd)) / np.sqrt(_channel(var, nd) + a.get("eps", 1e-5)) \
            + _channel(beta, nd)
    else:
        raise ValueError(f"unknown op {op}")
    return [r]


def validate(g: Graph):
    """Raise ValueError if a tensor is read but never defined, or defined twice."""
    defined = set(g.inputs) | set(g.initializers)
    for n in g.nodes:
        for t in n.outputs:
            if t in defined:
                raise ValueError(f"tensor {t} defined twice")
            defined.add(t)
    for n in g.nodes:
        for t in n.inputs:
            if t not in defined:
                raise ValueError(f"node {n.name} reads undefined tensor {t}")
    for t in g.outputs:
        if t not in defined:
            raise ValueError(f"graph output {t} is never produced")


def run(g: Graph, feeds: dict) -> dict:
    """Execute the graph (in any valid order) and return {output name: array}."""
    validate(g)
    values = dict(g.initializers)
    values.update(feeds)
    pending = list(g.nodes)
    while pending:
        ready = [n for n in pending if all(t in values for t in n.inputs)]
        if not ready:
            raise ValueError("graph has a cycle")
        for n in ready:
            for t, v in zip(n.outputs, run_node(n, [values[t] for t in n.inputs])):
                values[t] = v
            pending.remove(n)
    return {t: values[t] for t in g.outputs}
