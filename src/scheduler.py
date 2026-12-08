"""Own layering + noise insertion.

Pipeline:  CodeCircuit --layerize--> [Layer] --build_noisy_circuit--> qiskit circuit for Aer.

Layering
  * measure(q) immediately followed (on q) by reset(q) is ONE fused 'meas' operation.
    A circuit whose reset does not directly follow a measure on the same qubit is rejected.
  * A barrier forces everything after it into a later moment than everything before it; the
    code builders put one before each round's ancilla measurement and one before the final
    data readout, so a circuit has exactly rounds + 1 measurement layers.
  * ASAP moments from per-qubit dependencies; 1q gates are then delayed to sit directly
    before their next operation on that qubit, but never across a barrier (jit_1q=True,
    default; e.g. the opening H of an X-type ancilla is not left idling in |+> while Z-type
    checks run).
  * Each moment becomes at most two layers: a measurement layer (measurements only; always
    separate, 10 lam) and a gate layer (1q and 2q gates in parallel; duration = the longest
    gate in it, 2q = lam if it holds any CNOT else 1q = 0.5 lam; units of T1). Within a moment
    the measurement layer comes first (no dependencies exist inside a moment; this keeps a
    just-finished ancilla from waiting through an unrelated gate layer before its readout).

Noise placement (identical for every channel; only the channel type differs)
  * gate layers: after the layer, the channel for the layer duration is applied to EVERY
    qubit, idle or not (gating qubits too: they get the full layer duration).
  * meas layers (measure+reset, and the final data readout, both 10 lam): the channel for the
    full 10 lam is applied BEFORE the measurement on every measured qubit, and to idle qubits
    for the full duration; nothing is applied after the measurement/reset.
  * retired qubits (final operation is a measurement with no reset) get no channel in any later
    layer; nothing at all acts on them after that measurement.
  * noise_mode 'all_ops': every layer; 'meas_only': only meas layers; 'no_final_readout' (EXPLORATORY, mechanism check):
    as 'all_ops' except that the final data-readout layer (the last measurement layer) carries no channel at all,
    neither on the measured qubits nor as a measurement-window channel on idle ones; 'data_only' / 'ancilla_only' (E8):
    the 'all_ops' placements restricted to the data qubits / to the ancilla qubits (needs n_data).
  * Every inserted channel is an instruction labelled  noise|<layer>|<qubit>|<role>|<tau>,
    role in {post, pre_meas, idle_meas}; the label does not mention the channel type.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from qiskit import QuantumCircuit
from qiskit.quantum_info import Kraus
from qiskit_aer.noise import QuantumError, pauli_error

from . import noise, timing
from .codes.base import CodeCircuit

KIND_OF = {"h": "1q", "x": "1q", "y": "1q", "z": "1q", "cx": "2q", "measure": "meas"}
CHANNELS = ("exact", "pta", "reset")
NOISE_MODES = ("all_ops", "meas_only", "no_final_readout", "data_only", "ancilla_only")


@dataclass(frozen=True)
class Op:
    idx: int
    kind: str
    name: str
    qubits: tuple[int, ...]
    clbits: tuple[int, ...]
    operation: object
    reset_after: bool = False      # fused measure+reset


@dataclass
class Layer:
    index: int
    moment: int
    kind: str
    ops: list[Op]
    duration: float = 0.0          # units of T1 (set by layerize)

    @property
    def qubits(self) -> set[int]:
        return {q for op in self.ops for q in op.qubits}


@dataclass(frozen=True)
class Placement:
    layer: int
    qubit: int
    role: str          # 'post' | 'pre_meas' | 'idle_meas'
    tau: float         # duration in units of T1

    @property
    def label(self) -> str:
        return f"noise|{self.layer}|{self.qubit}|{self.role}|{self.tau:.9e}"


@dataclass
class NoisyCircuit:
    circuit: QuantumCircuit
    layers: list[Layer]
    placements: list[Placement]
    total_time: float              # sum of layer durations (units of T1)
    channel: str | None = None
    noise_mode: str = "all_ops"
    lam: float = 0.0
    t2_over_t1: float = 1.0


# ------------------------------------------------------------------ layering
def _parse_ops(circuit: QuantumCircuit) -> tuple[list[Op], list[int]]:
    """Ops (reset fused into its measure) and, per barrier, the number of ops preceding it."""
    qidx = {q: i for i, q in enumerate(circuit.qubits)}
    cidx = {c: i for i, c in enumerate(circuit.clbits)}
    ops: list[Op] = []
    barriers: list[int] = []
    last: dict[int, int] = {}      # qubit -> index (into ops) of the last op touching it
    for inst in circuit.data:
        name = inst.operation.name
        if name == "barrier":
            barriers.append(len(ops))
            continue
        qs = tuple(qidx[q] for q in inst.qubits)
        cs = tuple(cidx[c] for c in inst.clbits)
        if name == "reset":
            (q,) = qs
            prev = ops[last[q]] if q in last else None
            if prev is None or prev.name != "measure" or prev.reset_after:
                raise ValueError(f"reset on qubit {q} does not directly follow a measure on it")
            ops[last[q]] = replace(prev, reset_after=True)
            continue
        if name not in KIND_OF:
            raise ValueError(f"unsupported instruction {name!r}")
        ops.append(Op(len(ops), KIND_OF[name], name, qs, cs, inst.operation))
        for q in qs:
            last[q] = len(ops) - 1
    return ops, barriers


def layerize(cc: CodeCircuit, lam: float, jit_1q: bool = True) -> list[Layer]:
    dur = timing.durations(lam)
    ops, barriers = _parse_ops(cc.circuit)
    moment = [0] * len(ops)
    seg_end: list[int] = []                      # last moment before each barrier
    seg_of = [0] * len(ops)
    seq: dict[int, list[int]] = {}               # qubit -> op indices in program order
    floor, maxm, bi = 0, -1, 0
    for o in ops:
        while bi < len(barriers) and barriers[bi] <= o.idx:
            floor = maxm + 1
            seg_end.append(floor - 1)
            bi += 1
        moment[o.idx] = max(floor, 1 + max((moment[seq[q][-1]] for q in o.qubits if q in seq), default=-1))
        seg_of[o.idx] = bi
        maxm = max(maxm, moment[o.idx])
        for q in o.qubits:
            seq.setdefault(q, []).append(o.idx)
    if jit_1q:
        for o in reversed(ops):
            if o.kind != "1q":
                continue
            (q,) = o.qubits
            sq = seq[q]
            pos = sq.index(o.idx)
            if pos + 1 < len(sq):                # successors are already final
                target = moment[sq[pos + 1]] - 1
                if seg_of[o.idx] < len(seg_end):
                    target = min(target, seg_end[seg_of[o.idx]])   # never across a barrier
                moment[o.idx] = max(moment[o.idx], target)
    layers: list[Layer] = []
    for m in sorted(set(moment)):
        msel = [o for o in ops if moment[o.idx] == m and o.kind == "meas"]
        gsel = [o for o in ops if moment[o.idx] == m and o.kind != "meas"]
        if msel:
            layers.append(Layer(len(layers), m, "meas", msel, dur.of("meas")))
        if gsel:
            kind = max((o.kind for o in gsel), key=lambda k: dur.of(k))
            layers.append(Layer(len(layers), m, kind, gsel, dur.of(kind)))
    return layers


def retirement(layers: list[Layer]) -> dict[int, int]:
    """qubit -> index of the layer holding its final measurement, for retired qubits (their last
    operation is a measurement without reset). Other qubits are absent."""
    last: dict[int, tuple[int, Op]] = {}
    for L in layers:
        for o in L.ops:
            for q in o.qubits:
                last[q] = (L.index, o)
    return {q: li for q, (li, o) in last.items() if o.name == "measure" and not o.reset_after}


# --------------------------------------------------------------- noise placement
def noise_placement(layers: list[Layer], n_qubits: int, noise_mode: str = "all_ops",
                    n_data: int | None = None) -> list[Placement]:
    """Channel-independent list of (layer, qubit, role, duration), in circuit emission order. n_data (qubits 0..n_data-1
    are data qubits) is needed only by the E8 modes 'data_only' and 'ancilla_only'."""
    if noise_mode not in NOISE_MODES:
        raise ValueError(f"unknown noise_mode {noise_mode!r}")
    if noise_mode in ("data_only", "ancilla_only"):
        if n_data is None:
            raise ValueError(f"{noise_mode} needs n_data")
        keep = (lambda q: q < n_data) if noise_mode == "data_only" else (lambda q: q >= n_data)
        return [pl for pl in noise_placement(layers, n_qubits, "all_ops") if keep(pl.qubit)]
    retired = retirement(layers)
    final_readout = max((L.index for L in layers if L.kind == "meas"), default=None)
    out = []
    for L in layers:
        live = [q for q in range(n_qubits) if q not in retired or L.index <= retired[q]]
        if L.kind == "meas":
            if noise_mode == "no_final_readout" and L.index == final_readout:
                continue
            measured = L.qubits
            for q in live:
                out.append(Placement(L.index, q, "pre_meas" if q in measured else "idle_meas", L.duration))
        elif noise_mode in ("all_ops", "no_final_readout"):
            for q in live:
                out.append(Placement(L.index, q, "post", L.duration))
    return out


# ------------------------------------------------------------------- channels
def _clip_probs(p: dict[str, float]) -> dict[str, float]:
    out = {}
    for k, v in p.items():
        if v < 0:
            if v < -1e-12:
                raise ValueError(f"negative Pauli probability {k}={v}")
            v = 0.0
        out[k] = v
    out["I"] = max(0.0, 1.0 - out["X"] - out["Y"] - out["Z"])
    return out


FORMS = ("auto", "kraus")


def _mixture_error(weights: dict[str, float]) -> QuantumError:
    """Aer probabilistic mixture of {I, Z, reset to |0>} (zero weights dropped, sum renormalised)."""
    items = []
    for name, w in weights.items():
        if w < -1e-12:
            raise ValueError(f"negative mixture weight {name}={w}")
        if w <= 0:
            continue
        qc = QuantumCircuit(1)
        {"I": qc.id, "Z": qc.z, "Reset": qc.reset}[name](0)
        items.append((qc, w))
    total = sum(w for _, w in items)
    return QuantumError([(qc, w / total) for qc, w in items])


def channel_error(channel: str, tau: float, t2_over_t1: float = 1.0, form: str = "auto") -> QuantumError:
    """Aer QuantumError for one single-qubit channel of duration tau (units of T1, T1 = 1).

    form='auto' (what experiments use), cheapest exact representation:
      exact: T2 <= T1 -> probabilistic mixture {I: q+, Z: q-, Reset: p_gamma} (Garner Eq. 28-29;
             at T2 = T1, q- = 0 and it is just {I, Reset}); T2 > T1 -> 3-operator Kraus form.
      pta:   Pauli mixture {I, X, Y, Z}.
      reset: mixture {I: q+, Reset: 1 - q+} (Eq. 30).
    form='kraus': plain Kraus operators (exact: the original 4, pta: sqrt(p) P, reset: 3) -- the
    reference used by the equivalence tests.
    """
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}")
    T1, T2 = 1.0, t2_over_t1
    if channel == "exact":
        if form == "kraus":
            return QuantumError(Kraus(noise.exact_kraus(tau, T1, T2)))
        if T2 <= T1 * (1 + 1e-12):
            return _mixture_error(noise.decomposition_weights(tau, T1, T2))
        return QuantumError(Kraus(noise.exact_kraus_compact(tau, T1, T2)))
    if channel == "pta":
        if form == "kraus":
            return QuantumError(Kraus(noise.pta_kraus(tau, T1, T2)))
        p = _clip_probs(noise.pta_probs(tau, T1, T2))
        return pauli_error([(k, p[k]) for k in "IXYZ"])
    if channel == "reset":
        if form == "kraus":
            return QuantumError(Kraus(noise.reset_approx_kraus(tau, T1, T2)))
        return _mixture_error(noise.reset_approx_weights(tau, T1, T2))
    raise ValueError(f"unknown channel {channel!r}")


def channel_instruction(channel: str, tau: float, t2_over_t1: float = 1.0, form: str = "auto"):
    """Aer instruction wrapping channel_error(...)."""
    return channel_error(channel, tau, t2_over_t1, form).to_instruction()


# ------------------------------------------------------------------- assembly
def build_noisy_circuit(cc: CodeCircuit, lam: float, channel: str | None,
                        noise_mode: str = "all_ops", t2_over_t1: float = 1.0,
                        jit_1q: bool = True, form: str = "auto") -> NoisyCircuit:
    """channel=None gives the same layered circuit with no noise at all. `form` selects the Aer
    representation of the channel (see channel_error); it never changes placement or the channel."""
    if channel is not None and channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}")
    layers = layerize(cc, lam, jit_1q)
    placements = noise_placement(layers, cc.n_qubits, noise_mode, n_data=cc.n_data)
    by_layer: dict[int, list[Placement]] = {}
    for pl in placements:
        by_layer.setdefault(pl.layer, []).append(pl)
    cache: dict[float, object] = {}

    def noise_op(pl: Placement):
        if pl.tau not in cache:
            cache[pl.tau] = channel_instruction(channel, pl.tau, t2_over_t1, form)
        ins = cache[pl.tau].copy()
        ins.label = pl.label
        return ins

    qc = QuantumCircuit(cc.circuit.num_qubits, cc.circuit.num_clbits, name=cc.circuit.name + "_noisy")
    for L in layers:
        pls = by_layer.get(L.index, [])
        if L.kind == "meas":                  # channel BEFORE measurement; nothing after reset
            if channel:
                for pl in pls:
                    qc.append(noise_op(pl), [pl.qubit])
            for o in L.ops:
                qc.append(o.operation, list(o.qubits), list(o.clbits))
                if o.reset_after:
                    qc.reset(o.qubits[0])
        else:                                 # channel after the layer, on every qubit
            for o in L.ops:
                qc.append(o.operation, list(o.qubits), list(o.clbits))
            if channel:
                for pl in pls:
                    qc.append(noise_op(pl), [pl.qubit])
    return NoisyCircuit(qc, layers, placements if channel else [], sum(L.duration for L in layers),
                        channel, noise_mode, lam, t2_over_t1)
