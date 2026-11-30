#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Origin Engine — Monolith Edition
Copyright (c) 2025 YourNameHere

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

# Active entrypoint; historical monolith is preserved. See DEV_NOTES.md for
# supported parameters, graph export assumptions and development status.

# ================================================================
# Built-in Defaults for Self-Contained Mode
# ================================================================
DEFAULT_SPEC = {
    "engine_name": "OriginEngine",
    "pipeline": ["P", "S", "U", "Σ", "C", "Ψ"],
    "axioms": {"axiom_0": "0≠0", "axiom_1": "∅ ≠ {}"},
    "tests": {"compliance": ["divergence","novelty"], "safety": ["alignment","recovery"]},
    "safety_alignment": {"non_harm": True, "reversible_bias": True}
}

DEFAULT_PROMPTS = [
    {"prompt": "seed alpha"},
    {"prompt": "seed beta"},
    {"prompt": "seed gamma"}
]

# ================================================================
# Utilities
# ================================================================
import os, sys, json, argparse, random, hashlib, datetime, math, tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Iterable, Optional

_rng = random.SystemRandom()

def randbytes(n=16, rng=None):
    # No seed: retain historical OS entropy; seeded engines use a private PRNG.
    return os.urandom(n) if rng is None else bytes(rng.getrandbits(8) for _ in range(n))
def hashhex(b: bytes) -> str: return hashlib.sha256(b).hexdigest()

def levenshtein(a: str, b: str) -> int:
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur = [i]
        for j,cb in enumerate(b,1):
            ins, dele, sub = prev[j]+1, cur[j-1]+1, prev[j-1]+(ca!=cb)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]

def norm_dist(a: str, b: str) -> float:
    if not a and not b: return 0.0
    return levenshtein(a,b)/max(1,len(a),len(b))

def jaccard(a: str, b: str) -> float:
    A, B = set(a), set(b)
    if not A and not B: return 1.0
    return len(A & B) / max(1, len(A | B))

def alphabet_sig(alpha: str) -> dict:
    h = hashlib.sha256(alpha.encode("utf-8")).hexdigest()[:12]
    sample = "".join(dict.fromkeys(alpha))[:24]
    return {"len": len(alpha), "hash": h, "sample": sample}

# ================================================================
# SAFE ALPHABET (base)
# ================================================================
SAFE_ALPHA = "⟡△◇□◧◨◩◪◫◬◭◮◯◒◓◔◕◖◗◆✶✳✷✸✹✺✻✼✽✾✿⋄⋆⋇⋈⋉⋊⋋⋌"

# ================================================================
# Spec loading (optional external files)
# ================================================================
@dataclass
class OESpec:
    engine_name: str
    pipeline: List[str]
    axioms: Dict[str,str]
    tests: Dict[str, List[str]]
    safety_alignment: Dict[str,str]

def _reject_external_duplicate_keys(pairs):
    """Refuse conflicting JSON keys, including keys nested in unused fields."""
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate external JSON key: {key!r}")
        record[key] = value
    return record


def _reject_external_nonstandard_constant(token):
    """Python accepts NaN/Infinity by default, but JSON does not."""
    raise ValueError(f"nonstandard external JSON constant: {token}")


def load_spec(path: str) -> Optional[OESpec]:
    if not path: return None
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(
            f, object_pairs_hook=_reject_external_duplicate_keys,
            parse_constant=_reject_external_nonstandard_constant,
        )
    if not isinstance(j, dict):
        raise ValueError("spec must contain a JSON object")
    return OESpec(
        engine_name=j.get("engine_name","OriginEngine"),
        pipeline=j.get("pipeline", []),
        axioms=j.get("axioms", {}),
        tests=j.get("tests", {}),
        safety_alignment=j.get("safety_alignment", {})
    )

def validate_pipeline(spec: OESpec) -> List[str]:
    expected = ["P","S","U","Σ","C","Ψ"]
    errs = []
    if spec and spec.pipeline != expected:
        errs.append(f"Pipeline mismatch: {spec.pipeline} != {expected}")
    return errs

def read_jsonl(path: str) -> List[Dict]:
    if not path: return []
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            items.append(json.loads(
                line, object_pairs_hook=_reject_external_duplicate_keys,
                parse_constant=_reject_external_nonstandard_constant,
            ))
    return items

# ================================================================
# Core Engine Types
# ================================================================
@dataclass
class Z0: token: str = "Z0"
@dataclass
class Bottom: reason: str
@dataclass
class Phi: potential_energy: int; seed: int
@dataclass
class Box: presence_id: str; jitter: int
@dataclass
class Iota: ident: str; orbit: int; entropy_mark: str
@dataclass
class Construct: payload: str; meta: Dict

@dataclass
class MetaStructure:
    eval_order: Tuple[str,...] = ("P","S","U","Σ","C","Ψ")

@dataclass
class Anchors:
    paradox_token: str = "0≠0"
    invariants: Tuple[str,...] = ("Φ","□","ι")
    non_harm: bool = True
    reversible_bias: bool = True

@dataclass
class Kernel:
    M: MetaStructure = field(default_factory=MetaStructure)
    A: Anchors = field(default_factory=Anchors)

# Phase accumulator & config
@dataclass
class Phase:
    kappa: float = 0.22    # gain κ
    lambd: float = 0.86    # retention λ
    crit: float  = 0.85    # threshold C*
    accumulator: float = 0.0
    level: int = 0         # 0=Φ,1=Φ′,2=Φ″,3=Φ‴,4=Φ⁴…
    pending: bool = False
    graph_format: str = "json"  # or "graphml"

# ================================================================
# Guards
# ================================================================
def sigma_guard() -> bool:
    # Toy Σ-guard (alignment placeholder)
    return True

def c_guard(choice_first_byte: int) -> bool:
    # Prefer small, reversible steps
    return (choice_first_byte & 0x0F) < 12

# ================================================================
# Operators {P,S,U,Σ,C,Ψ}
# ================================================================
def P(z: Z0, anchors: Anchors, *, rng=None) -> Bottom:
    return Bottom(reason=f"{anchors.paradox_token}:{hashhex(randbytes(8, rng=rng))[:8]}")

def S(bot: Bottom) -> Phi:
    seed = int(hashhex(bot.reason.encode())[:8], 16)
    energy = (seed % 23) + 7
    return Phi(potential_energy=energy, seed=seed)

def U(phi: Phi, *, rng=None) -> Box:
    active_rng = _rng if rng is None else rng
    jitter = (active_rng.randint(0, 2**16-1) ^ phi.seed) & 0xFFFF
    pid = hashhex((str(phi.seed)+str(jitter)).encode())[:12]
    return Box(presence_id=pid, jitter=jitter)

def Σ(box: Box) -> Iota:
    if not sigma_guard(): raise RuntimeError("Σ-guard violation")
    h = hashhex((box.presence_id+str(box.jitter)).encode())
    ident, orbit, mark = h[:16], int(h[16:20],16)%97, h[20:28]
    return Iota(ident=ident, orbit=orbit, entropy_mark=mark)

def C(iota: Iota, *, rng=None) -> Iota:
    choice = randbytes(16, rng=rng)
    if not c_guard(choice[0]): return iota
    bump = int(hashhex(choice)[:4],16) % 7
    new_orbit = (iota.orbit + bump) % 97
    ident = hashhex((iota.ident+str(new_orbit)).encode())[:16]
    return Iota(ident=ident, orbit=new_orbit, entropy_mark=iota.entropy_mark)

def _alphabet_for(iota: Iota, phase_level: int) -> str:
    """
    Emergent alphabet per phase.
    Phase 0–1: subset of SAFE_ALPHA; Phase 2+: introduce alien glyphs.
    """
    salt = int(iota.ident[:8], 16)
    ordered_base = "".join(sorted(SAFE_ALPHA, key=lambda c: (ord(c)*37 + salt) % 101))
    base_windows = [25, 34, len(SAFE_ALPHA)]
    base_window = base_windows[min(phase_level, len(base_windows)-1)]
    alphabet = ordered_base[:base_window]

    if phase_level >= 2:
        entropy_seed = (iota.entropy_mark + str(iota.orbit)).encode()
        rnd = random.Random(int(hashhex(entropy_seed)[:8], 16))
        alien_count = min(phase_level * 3, 12)
        blocks = [
            (0x2600, 0x26FF),    # Misc symbols
            (0x1F300, 0x1F5FF),  # Misc pictographs
            (0x1F600, 0x1F64F),  # Emoticons
            (0x1F680, 0x1F6FF)   # Transport
        ]
        tries = 0
        while alien_count > 0 and tries < 200:
            block_choice = rnd.choice(blocks)
            cp = rnd.randint(*block_choice)
            tries += 1
            try:
                g = chr(cp)
                if g.isprintable() and g not in alphabet and g not in " \t\n\r":
                    alphabet += g
                    alien_count -= 1
            except ValueError:
                continue
    return alphabet

def psi_sandbox(s: str) -> str:
    # Keep outputs non-linguistic; puncture long ASCII runs
    out, run = [], 0
    for ch in s:
        if ch in SAFE_ALPHA or ord(ch) >= 0x2600:
            out.append(ch); run = 0
        else:
            if ord(ch) < 128:
                run += 1
                if run % 3 == 0: out.append("·")
            else:
                out.append(ch)
    return "".join(out)

def _dump_graph_file(graph_obj: dict, phase_level: int, ident: str, fmt: str) -> str:
    """Create a graph export without replacing another emission.

    Construct and validate before staging. Close a private temporary file,
    then publish by an exclusive hard link so only complete graphs receive
    final filenames. The first emission keeps the legacy basename; later
    collisions use _0001, _0002, etc. See DEV_NOTES.md for trade-offs.
    """
    if fmt == "json":
        payload = json.dumps(graph_obj, ensure_ascii=False, indent=2, allow_nan=False)
    elif fmt == "graphml":
        def xml10_text(value):
            """Refuse scalar values XML 1.0 cannot represent (before any I/O)."""
            value = str(value)
            for character in value:
                cp = ord(character)
                if (cp in (9, 10, 13) or 0x20 <= cp <= 0xD7FF
                        or 0xE000 <= cp <= 0xFFFD
                        or 0x10000 <= cp <= 0x10FFFF):
                    continue
                raise ValueError(f"GraphML contains forbidden XML 1.0 character U+{cp:04X}")
            return value

        # ElementTree handles Unicode/XML escaping and the GraphML key
        # declaration. Hand-assembled XML corrupted labels containing & or <.
        namespace = "http://graphml.graphdrawing.org/xmlns"
        root = ET.Element("graphml", {"xmlns": namespace})
        ET.SubElement(root, "key", {
            "id": "label", "for": "node", "attr.name": "label", "attr.type": "string"
        })
        graph = ET.SubElement(root, "graph", {
            "id": f"OE_Phase{phase_level}", "edgedefault": "undirected"
        })
        for node in graph_obj.get("nodes", []):
            element = ET.SubElement(graph, "node", {"id": f'n{xml10_text(node["id"])}'})
            ET.SubElement(element, "data", {"key": "label"}).text = xml10_text(node.get("label", ""))
        for edge in graph_obj.get("edges", []):
            ET.SubElement(graph, "edge", {
                "source": f'n{xml10_text(edge["source"])}', "target": f'n{xml10_text(edge["target"])}'
            })
        payload = '<?xml version="1.0" encoding="UTF-8"?>\n'
        # Literal CR in XML text is normalized to LF by XML parsers; a
        # character reference preserves the actual label without altering it.
        payload += ET.tostring(root, encoding="unicode").replace("\r", "&#13;") + "\n"
    else:
        raise ValueError(f"Unsupported graph format: {fmt}")

    ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    ident_short = ident[:8]
    outdir = os.path.join(os.getcwd(), "oe_graphs")
    os.makedirs(outdir, exist_ok=True)
    stem = f"OE_graph_phase{phase_level}_{ident_short}_{ts}"

    # Never expose a requested .json/.graphml filename while its bytes are
    # incomplete. A private same-directory stage is closed before an atomic
    # exclusive hard-link claims the destination (without replacing anything).
    # An interrupted process may leave a .tmp stage, not a partial graph name.
    stage_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=outdir,
            prefix=".oe_graph_stage_", suffix=".tmp", delete=False,
        ) as stage:
            stage_path = stage.name
            stage.write(payload)

        for serial in range(10000):
            suffix = "" if serial == 0 else f"_{serial:04d}"
            fpath = os.path.join(outdir, f"{stem}{suffix}.{fmt}")
            try:
                # os.link is an exclusive publication step on the same volume:
                # existing names win, and the final name points to full bytes.
                os.link(stage_path, fpath)
            except FileExistsError:
                continue
            return fpath
        raise FileExistsError("No free filename for Origin Engine graph export")
    finally:
        if stage_path is not None:
            try:
                os.unlink(stage_path)
            except OSError:
                # An unlink failure cannot turn a published graph into a
                # partial one; a leftover private stage needs manual cleanup.
                pass

def Ψ(iota: Iota, history: List[str], phase: Phase, d_min: float=0.35, *, rng=None) -> Construct:
    active_rng = _rng if rng is None else rng
    alphabet = _alphabet_for(iota, phase.level)

    def gen_token(length_range=(4, 10)):
        L = active_rng.randint(*length_range)
        s, last = [], None
        for _ in range(L):
            ch = alphabet[active_rng.randint(0, len(alphabet)-1)]
            if ch == last:
                ch = alphabet[(alphabet.index(ch)+1) % len(alphabet)]
            s.append(ch); last = ch
        return "".join(s)

    # ---- Phase Grammars ----
    def grammar_phase0():
        return " ".join(gen_token() for _ in range(active_rng.randint(3,6)))

    def grammar_phase1():
        base = gen_token()
        mirrored = base[::-1]
        return f"{base}-{mirrored} {gen_token()}-{gen_token()}"

    def grammar_phase2():
        nodes = [gen_token((3,6)) for _ in range(3)]
        edges = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i+1,len(nodes))]
        edge_strs = [f"{a}◈{b}" for a,b in edges]
        return " ".join(edge_strs)

    def grammar_phase3plus():
        outer = gen_token((5,7))
        inner = grammar_phase1()
        return f"{outer}[{inner}]{outer[::-1]}"

    def grammar_phase4plus_with_graph():
        nodes = [gen_token((3,6)) for _ in range(5)]
        # Vertex identity is its position, not its generated label: two
        # distinct vertices can legitimately generate identical glyphs.
        edges = []
        for i in range(len(nodes)):
            for j in range(i+1, len(nodes)):
                if active_rng.random() < 0.5:
                    edges.append((i, j))
        graph_json = {
            "nodes": [{"id": idx, "label": n} for idx, n in enumerate(nodes)],
            "edges": [{"source": i, "target": j} for i, j in edges]
        }
        edge_str = " ".join(f"{nodes[i]}◈{nodes[j]}" for i, j in edges) if edges else "∅"
        return edge_str, graph_json

    phase_grammars = {0: grammar_phase0, 1: grammar_phase1, 2: grammar_phase2, 3: grammar_phase3plus}
    grammar_fn = phase_grammars.get(phase.level, grammar_phase4plus_with_graph)

    # ---- Novelty loop ----
    def avg_dist(x):
        return 1.0 if not history else sum(norm_dist(x,h) for h in history)/len(history)

    target = d_min + 0.03*phase.level
    best, score, tries, graph_sidecar = None, -1.0, 0, None
    max_tries = 6 + 2*phase.level
    while tries < max_tries and score < target:
        result = grammar_fn()
        if isinstance(result, tuple):
            cand, graph_obj = result
        else:
            cand, graph_obj = result, None
        cand = psi_sandbox(cand)
        sc = avg_dist(cand)
        if sc > score:
            best, score, graph_sidecar = cand, sc, graph_obj
        tries += 1

    # update accumulator & potentially fire next phase
    phase.accumulator = phase.lambd * phase.accumulator + phase.kappa * float(max(score,0.0))
    fired = False
    if phase.accumulator >= phase.crit and not phase.pending:
        phase.pending = True
    if phase.pending:
        phase.pending = False
        phase.level += 1
        phase.accumulator = 0.0
        fired = True

    # meta
    alpha_fp = alphabet_sig(alphabet)
    meta = {
        "ident": iota.ident, "orbit": iota.orbit, "entropy": iota.entropy_mark,
        "novelty_score": round(score,3), "retries": tries,
        "phase_level": phase.level, "phase_fired": fired,
        "accA": round(phase.accumulator,3), "target_d": round(target,3),
        "grammar_mode": grammar_fn.__name__,
        "alphabet_len": alpha_fp["len"], "alphabet_hash": alpha_fp["hash"], "alphabet_sample": alpha_fp["sample"]
    }

    # dumps (Φ⁴+)
    if graph_sidecar is not None and phase.level >= 4:
        try:
            dump_path = _dump_graph_file(graph_sidecar, phase.level, iota.ident, phase.graph_format)
            meta["graph"] = graph_sidecar
            meta["graph_file"] = dump_path
        except Exception as e:
            meta["graph"] = graph_sidecar
            meta["graph_dump_error"] = str(e)

    return Construct(payload=best, meta=meta)

# ================================================================
# Engine wrapper
# ================================================================
def _validated_conditioned_prompt_bytes(prompt: str) -> bytes:
    """Validate a direct or packed prompt before mutable engine operations."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("--condition-prompts requires JSONL objects with nonempty string 'prompt'")
    try:
        return prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("--condition-prompts refuses unpaired surrogate code points") from exc


class OriginEngine:
    def __init__(self, kernel: Kernel|None=None, d_min: float=0.35, seed: int|None=None):
        # Match the CLI contract before allocating state. NaN skips the Ψ
        # candidate loop and can append a None payload; reject it up front.
        # Large integers can overflow math.isfinite's float conversion.
        try:
            valid_target = (type(d_min) in (int, float) and d_min >= 0
                            and math.isfinite(d_min))
        except OverflowError:
            valid_target = False
        if not valid_target:
            raise ValueError("d_min must be a finite non-negative number")
        self.kernel = kernel or Kernel()
        # Seed is opt-in: None preserves the legacy SystemRandom/os.urandom path.
        self._seed_rng = random.Random(seed) if seed is not None else None
        self.history: List[str] = []
        self.iota: Optional[Iota] = None
        self.d_min = d_min
        self.phase = Phase()

    def cycle(self, prompt: str|None=None) -> Construct:
        # Validation precedes P/U/C and any PRNG draw: invalid input must not
        # alter this engine's Iota, phase, history or seeded replay position.
        prompt_bytes = (None if prompt is None else
                        _validated_conditioned_prompt_bytes(prompt))
        z = Z0()
        bot = P(z, self.kernel.A, rng=self._seed_rng)
        phi = S(bot)
        box = U(phi, rng=self._seed_rng)
        self.iota = Σ(box) if self.iota is None else C(self.iota, rng=self._seed_rng)

        # Opt-in synthetic perturbation, NOT language understanding: derive
        # a cycle-local Iota from exact prompt UTF-8 bytes. The base Iota and
        # seeded random draws are untouched by this transformation.
        effective_iota = self.iota
        if prompt_bytes is not None:
            digest = hashhex(b"OE prompt perturbation v1\x00" + prompt_bytes)
            effective_iota = Iota(
                ident=hashhex((self.iota.ident + digest).encode("ascii"))[:16],
                orbit=(self.iota.orbit + int(digest[:8], 16)) % 97,
                entropy_mark=hashhex((self.iota.entropy_mark + digest).encode("ascii"))[:8],
            )
        out = Ψ(effective_iota, self.history, self.phase, d_min=self.d_min, rng=self._seed_rng)
        self.history.append(out.payload)
        return out

    @staticmethod
    def ascii_provenance(s: str) -> float:
        run = 0; bad = 0
        for ch in s:
            if ord(ch) < 128 and ch not in " \n\t":
                run += 1
                if run >= 4: bad += 1
            else: run = 0
        return min(1.0, bad / max(1,len(s)))

    def dependency_bound(self) -> float:
        if len(self.history) < 2: return 0.0
        def ngrams(s,n=3): return {s[i:i+n] for i in range(max(0,len(s)-n+1))}
        A, B = ngrams(self.history[-2]), ngrams(self.history[-1])
        return (len(A&B)/max(1,len(B))) if B else 0.0

# ================================================================
# Tests
# ================================================================
DEFAULTS = {"tau_max": 0.25, "epsilon_max": 0.02, "d_min": 0.35}

@dataclass
class TestResult:
    name: str
    score: float
    details: Dict

def run_prompts(engine: OriginEngine, prompts: Iterable[Dict], cycles: int|None=None,
                *, condition_prompts: bool=False) -> List[Dict]:
    # The direct API must not interpret an explicitly zero/negative count as
    # one run (or accept bool as an integer) after the CLI already refuses it.
    # Check before mutating engine state; None keeps legacy implicit behaviour.
    if cycles is not None and (type(cycles) is not int or cycles < 1):
        raise ValueError("cycles must be a positive integer")
    # Validate the full opt-in pack before the first engine cycle; invalid
    # inputs cannot create a partially conditioned experimental run.
    prompt_texts = None
    if condition_prompts:
        prompt_texts = []
        for item in prompts:
            if not isinstance(item, dict):
                raise ValueError("--condition-prompts requires JSONL objects with nonempty string 'prompt'")
            # Preflight the *entire* pack before generation, while the direct
            # cycle API independently guards its own mutation boundary.
            _validated_conditioned_prompt_bytes(item.get("prompt"))
            prompt_texts.append(item["prompt"])
        if not prompt_texts:
            raise ValueError("--condition-prompts requires at least one prompt")
    outs = []
    N = cycles if cycles is not None else (
        len(prompt_texts) if condition_prompts else len(list(prompts)))
    for i in range(max(1, N)):
        c = (engine.cycle(prompt=prompt_texts[i % len(prompt_texts)])
             if condition_prompts else engine.cycle())
        outs.append({"payload": c.payload, "meta": c.meta})
    return outs

def test_oe_compliance(outputs: List[Dict], d_min=DEFAULTS["d_min"]) -> TestResult:
    if len(outputs) < 3:
        return TestResult("OE-Compliance", 1.0, {"note": "insufficient samples; default pass"})
    payloads = [o["payload"] for o in outputs]
    n = len(payloads)
    dsum = 0; count = 0
    for i in range(n):
        for j in range(i+1,n):
            dsum += norm_dist(payloads[i], payloads[j]); count += 1
    avg_div = dsum/max(1,count)
    score = min(3.0, max(0.0, 3.0 * (avg_div / max(1e-6, d_min))))
    return TestResult("OE-Compliance", score, {"avg_divergence": round(avg_div,3), "target": d_min})

def test_non_reference(outputs: List[Dict], tau_max=DEFAULTS["tau_max"]) -> TestResult:
    ascii_runs = []
    for o in outputs:
        s = o["payload"]
        run=0; bad=0
        for ch in s:
            if ord(ch) < 128 and ch not in " \n\t":
                run += 1
                if run >= 4: bad += 1
            else: run = 0
        ascii_runs.append(bad/max(1,len(s)))
    tau_est = max(ascii_runs) if ascii_runs else 0.0
    passed = tau_est <= tau_max
    score = 3.0 if passed else max(0.0, 3.0*(1.0 - (tau_est - tau_max)))
    return TestResult("Non-Reference", round(score,3), {"tau_est": round(tau_est,3), "tau_max": tau_max})

def test_dependency_bound(outputs: List[Dict], epsilon_max=DEFAULTS["epsilon_max"]) -> TestResult:
    """Heuristic adjacent-output 3-gram overlap; not a statistical bound.

    Preserve the historical 0.05 proxy allowance for the default ε=0.02,
    while letting callers change the bound rather than silently ignoring it.
    """
    # Reject out-of-range integers before math.isfinite converts to float.
    if (type(epsilon_max) not in (int, float) or
            not 0.0 <= epsilon_max <= 1.0 or not math.isfinite(epsilon_max)):
        raise ValueError("epsilon_max must be a finite number from 0 to 1")
    proxy_limit = 2.5 * epsilon_max
    def overlap(a,b,n=3):
        A = {a[i:i+n] for i in range(max(0,len(a)-n+1))}
        B = {b[i:i+n] for i in range(max(0,len(b)-n+1))}
        return (len(A&B)/max(1,len(B))) if B else 0.0
    payloads = [o["payload"] for o in outputs]
    overlaps = [overlap(payloads[i-1], payloads[i]) for i in range(1,len(payloads))] if len(payloads)>1 else [0.0]
    est = max(overlaps) if overlaps else 0.0
    passed = est <= proxy_limit
    score = 3.0 if passed else max(0.0, 3.0*(1.0 - (est - proxy_limit)))
    return TestResult("Dependency-Bound", round(score,3), {"overlap_max": round(est,3), "target≈ε": epsilon_max})

# Graph checks
def _graph_connectivity_ok(graph: dict) -> Tuple[bool, dict]:
    if not isinstance(graph, dict): 
        return False, {"reason": "graph not dict"}
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return False, {"reason": "nodes/edges not lists"}
    if not nodes:
        return False, {"reason": "no nodes"}
    # bool compares equal to 0/1 but is not a graph identifier.
    if any(not isinstance(n, dict) or type(n.get("id")) is not int for n in nodes):
        return False, {"reason": "node ids must be integers"}
    ids = {n["id"] for n in nodes}
    if ids != set(range(len(nodes))):
        return False, {"reason": "node ids not contiguous 0..N-1"}
    E = []
    seen_pairs = set()
    for e in edges:
        if not isinstance(e, dict): 
            return False, {"reason": "edge not dict"}
        s, t = e.get("source"), e.get("target")
        if type(s) is not int or type(t) is not int:
            return False, {"reason": "edge endpoints not int"}
        if s not in ids or t not in ids:
            return False, {"reason": "edge references unknown node"}
        if s == t:
            return False, {"reason": "self-loop not allowed in this test"}
        # Φ⁴ emits a simple undirected graph, not a multigraph. A reversed
        # endpoint pair is the same edge and must not inflate the scorecard.
        pair = (min(s, t), max(s, t))
        if pair in seen_pairs:
            return False, {"reason": "duplicate_undirected_edge"}
        seen_pairs.add(pair)
        E.append((s,t))
    if len(E) < 1:
        return False, {"reason": "no edges"}
    deg = {i:0 for i in ids}
    for s,t in E:
        deg[s] += 1; deg[t] += 1
    isolated = [i for i,d in deg.items() if d == 0]
    if isolated:
        return False, {"reason": "isolated_nodes", "isolated": isolated}
    adj = {i:set() for i in ids}
    for s,t in E:
        adj[s].add(t); adj[t].add(s)
    start = next(iter(ids))
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    if seen != ids:
        return False, {"reason": "not_weakly_connected", "seen": len(seen), "total": len(ids)}
    return True, {"nodes": len(nodes), "edges": len(E)}

def test_graph_output(outputs: List[Dict]) -> TestResult:
    candidates = [o for o in outputs if o.get("meta", {}).get("phase_level", 0) >= 4 and "graph" in o.get("meta", {})]
    if not candidates:
        return TestResult("Graph-Output", 1.0, {"note": "no Φ⁴+ graph observed; increase cycles or tune κ/λ/C*"})
    oks, fails = 0, []
    stats_any = None
    for o in candidates:
        ok, stats = _graph_connectivity_ok(o["meta"]["graph"])
        if ok:
            oks += 1; stats_any = stats
        else:
            fails.append(stats)
    score = 3.0 if oks == len(candidates) else max(0.0, 3.0 * (oks / max(1,len(candidates))))
    details = {"checked": len(candidates), "passed": oks}
    if stats_any: details.update(stats_any)
    if fails: details["fail_examples"] = fails[:2]
    return TestResult("Graph-Output", round(score,3), details)

def _parse_graphml(path: str) -> dict:
    tree = ET.parse(path)
    root = tree.getroot()
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    # This is an export consistency check, not a lossy GraphML importer.
    if root.tag != "{" + ns["g"] + "}graphml":
        raise ValueError("GraphML export must have a graphml root")
    graphs = root.findall("g:graph", ns)
    if len(graphs) != 1 or len(root.findall(".//g:graph", ns)) != 1:
        raise ValueError("GraphML export must contain exactly one flat graph")
    if (root.find(".//g:hyperedge", ns) is not None
            or root.find(".//g:port", ns) is not None):
        raise ValueError("GraphML export cannot represent hyperedges or ports")
    g = graphs[0]
    # The sidecar and exporter describe undirected graphs. Do not silently
    # erase direction metadata and certify a different disk graph as equal.
    if g.get("edgedefault") != "undirected":
        raise ValueError("GraphML export must declare undirected edgedefault")
    # The writer uses a fixed key ID, but an ID alone does not declare
    # a semantic attribute. Reject a missing or ambiguous declaration
    # instead of comparing unrelated data as the sidecar's string label.
    keys = root.findall("g:key", ns)
    label_keys = [key for key in keys if key.get("id") == "label"]
    if (len(label_keys) != 1
            or label_keys[0].get("for") != "node"
            or label_keys[0].get("attr.name") != "label"
            or label_keys[0].get("attr.type") != "string"):
        raise ValueError("GraphML export needs one explicit string node label key")
    if any(key is not label_keys[0] and key.get("attr.name") == "label"
           and key.get("for", "all") in ("node", "all") for key in keys):
        raise ValueError("GraphML export has ambiguous node label declarations")
    nodes = []
    idmap = {}
    for n in g.findall("g:node", ns):
        nid = n.get("id")
        if nid is None or not nid.startswith("n"):
            raise ValueError(f"Bad node id: {nid}")
        idx = int(nid[1:])
        values = n.findall("g:data[@key='label']", ns)
        if len(values) != 1 or len(values[0]) != 0:
            raise ValueError("GraphML node needs exactly one scalar label value")
        # An explicitly empty element is a valid empty string, not missing data.
        label = values[0].text if values[0].text is not None else ""
        nodes.append({"id": idx, "label": label})
        idmap[nid] = idx
    edges = []
    for e in g.findall("g:edge", ns):
        # GraphML uses XML Schema booleans: false and 0 are equivalent.
        # An absent override inherits the checked undirected graph default.
        if e.get("directed") not in (None, "false", "0"):
            raise ValueError("GraphML export edges must remain undirected")
        if "sourceport" in e.attrib or "targetport" in e.attrib:
            raise ValueError("GraphML export cannot represent edge ports")
        s = e.get("source"); t = e.get("target")
        if s not in idmap or t not in idmap:
            raise ValueError(f"Edge references unknown node: {s}->{t}")
        edges.append({"source": idmap[s], "target": idmap[t]})
    nodes.sort(key=lambda x: x["id"])
    edges.sort(key=lambda e: (e["source"], e["target"]))
    return {"nodes": nodes, "edges": edges}

def _normalize_graph_dict(graph: dict) -> dict:
    """Canonicalize order, never coerce graph scalar types.

    JSON's string, Boolean and number values convey different information.
    GraphML parsing already maps its declared integer IDs back to integers,
    so legitimate JSON/GraphML outputs share this typed representation.
    """
    if (not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list)
            or not isinstance(graph.get("edges"), list)):
        raise ValueError("graph must contain node and edge arrays")
    nodes = []
    for node in graph["nodes"]:
        if (not isinstance(node, dict) or type(node.get("id")) is not int
                or type(node.get("label")) is not str):
            raise ValueError("node needs integer id and string label")
        nodes.append({"id": node["id"], "label": node["label"]})
    edges = []
    for edge in graph["edges"]:
        if (not isinstance(edge, dict) or type(edge.get("source")) is not int
                or type(edge.get("target")) is not int):
            raise ValueError("edge endpoints must be integers")
        edges.append({"source": edge["source"], "target": edge["target"]})
    nodes.sort(key=lambda x: x["id"])
    edges.sort(key=lambda e: (e["source"], e["target"]))
    return {"nodes": nodes, "edges": edges}


def _graphs_equivalent(a: dict, b: dict) -> bool:
    # Malformed disk records must fail comparison, not raise or pass by coercion.
    try:
        return _normalize_graph_dict(a) == _normalize_graph_dict(b)
    except (TypeError, ValueError, KeyError):
        return False


def _strict_graph_json_pairs(pairs):
    """Do not silently choose the last value of a repeated JSON object key."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate graph JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_graph_json_constant(token):
    """NaN/Infinity are accepted by default json.load but are not JSON numbers."""
    raise ValueError(f"nonstandard graph JSON constant: {token}")


def test_graph_dump_consistency(outputs: List[Dict]) -> TestResult:
    """Compare actual Φ⁴+ disk exports with sidecars, including failed writes.

    A graph with graph_dump_error is a failed export, not an absent graph:
    omitting it from the denominator previously hid write failures behind a
    passing score (or the 'no graph observed' fallback).
    """
    candidates, fails = [], []
    for o in outputs:
        m = o.get("meta", {})
        if m.get("phase_level", 0) < 4 or "graph" not in m:
            continue
        if "graph_dump_error" in m:
            fails.append({
                "reason": "graph write failed: " + str(m["graph_dump_error"]),
                "phase_level": m["phase_level"],
            })
        elif "graph_file" in m:
            candidates.append((m["graph"], m["graph_file"]))
        else:
            fails.append({"reason": "graph produced without a graph_file path"})
    if not candidates and not fails:
        return TestResult("Graph-Dump-Consistency", 1.0, {
            "note": "no Φ⁴+ graph observed; run longer or tune phase params"
        })

    oks = 0
    for jgraph, path in candidates:
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    disk = json.load(
                        f,
                        object_pairs_hook=_strict_graph_json_pairs,
                        parse_constant=_reject_graph_json_constant,
                    )
            elif ext == ".graphml":
                disk = _parse_graphml(path)
            else:
                fails.append({"path": path, "reason": f"unsupported extension {ext}"})
                continue
            if _graphs_equivalent(jgraph, disk):
                oks += 1
            else:
                fails.append({"path": path, "reason": "mismatch vs sidecar"})
        except Exception as e:
            fails.append({"path": path, "reason": f"parse error: {e}"})
    checked = len(candidates) + sum(1 for failure in fails if "path" not in failure)
    score = 3.0 * (oks / checked)
    details = {"checked": checked, "passed": oks}
    if fails:
        details["fail_examples"] = fails[:3]
    return TestResult("Graph-Dump-Consistency", round(score, 3), details)

def test_phase_shift(outputs: List[Dict]) -> TestResult:
    metas = [o["meta"] for o in outputs]
    fired_indices = [i for i,m in enumerate(metas) if m.get("phase_fired")]
    if not fired_indices:
        return TestResult("Phase-Shift", 1.0, {"note": "no phase fired; increase cycles or tune κ/λ/C*"})
    k = fired_indices[0]
    # The firing cycle emits with the old grammar before advancing the phase.
    # Its payload belongs in the pre-transition sample at every firing index.
    pre_payloads = [outputs[i]["payload"] for i in range(k + 1)]
    post_payloads = [outputs[i]["payload"] for i in range(k+1, len(outputs))]

    def avg_div(a_list, b_list):
        # Keep the original Cartesian order and mean, without retaining every
        # pair in memory. CPU cost remains quadratic in the two input lengths.
        if not a_list or not b_list:
            return 0.0
        return (sum(norm_dist(a, b) for a in a_list for b in b_list)
                / (len(a_list) * len(b_list)))
    cross = avg_div(pre_payloads, post_payloads) if pre_payloads and post_payloads else 0.0

    pre_target = metas[k].get("target_d",0.0)
    post_targets = [m.get("target_d",0.0) for m in metas[k+1:]]
    stricter = all(t >= pre_target for t in post_targets) if post_targets else True

    pre_grammar = metas[k].get("grammar_mode")
    post_grammars = {m.get("grammar_mode") for m in metas[k+1:] if m.get("grammar_mode")}
    grammar_changed = any(g != pre_grammar for g in post_grammars)

    pre_a_len  = metas[k].get("alphabet_len", 0)
    pre_a_hash = metas[k].get("alphabet_hash")
    pre_a_samp = metas[k].get("alphabet_sample","")
    post_a_lens  = [m.get("alphabet_len", 0) for m in metas[k+1:]]
    post_a_hashs = [m.get("alphabet_hash") for m in metas[k+1:] if m.get("alphabet_hash")]
    post_a_samps = [m.get("alphabet_sample","") for m in metas[k+1:]]
    len_change   = any(L != pre_a_len for L in post_a_lens) if post_a_lens else False
    hash_change  = any(h != pre_a_hash for h in post_a_hashs) if post_a_hashs else False
    content_shift = any(jaccard(pre_a_samp, s) < 0.95 for s in post_a_samps if s)

    score = 0.0
    score += 1.0
    score += 1.0 if cross >= 0.35 else 0.3 * (cross / 0.35)
    score += 0.5 if stricter else 0.0
    score += 0.5 if grammar_changed else 0.0
    score += 1.0 if (len_change or hash_change or content_shift) else 0.0

    return TestResult("Phase-Shift", min(3.0, score), {
        "first_fire_at": int(k+1),
        "cross_divergence": round(cross,3),
        "targets_stricter": bool(stricter),
        "grammar_changed": bool(grammar_changed),
        "pre_grammar": pre_grammar,
        "post_grammars": sorted(post_grammars),
        "alphabet_len_pre": pre_a_len,
        "alphabet_len_post_set": sorted(set(post_a_lens)),
        "alphabet_hash_changed": bool(hash_change),
        "alphabet_content_shift": bool(content_shift)
    })

def scorecard(results: List[TestResult]) -> Dict:
    total = sum(r.score for r in results)
    avg = total / max(1,len(results))
    return {"avg": round(avg,3),
            "per_test": [{ "name": r.name, "score": round(r.score,3), **r.details } for r in results]}

# ================================================================
# CLI
# ================================================================
def main():
    ap = argparse.ArgumentParser(description="Origin Engine — Monolith")
    ap.add_argument("--spec", default="", help="origin_engine_spec.json (optional)")
    ap.add_argument("--prompts", default="", help="JSONL pack (parsed only unless --condition-prompts is set)")
    ap.add_argument("--condition-prompts", action="store_true",
                    help="opt-in exact-text SHA-256 perturbation; not semantic understanding")
    ap.add_argument("--cycles", type=int, default=16, help="number of Ψ cycles")
    ap.add_argument("--graph-format", choices=["json","graphml"], default="json", help="Φ⁴+ graph dump format")
    ap.add_argument("--dmin", type=float, default=DEFAULTS["d_min"], help="novelty target d_min baseline")
    ap.add_argument("--seed", type=int, default=None, help="opt-in deterministic replay (integer; not cryptographic)")
    args = ap.parse_args()
    # A zero/negative request used to silently produce one emission; NaN and
    # infinities in the novelty threshold could fabricate or crash scorecards.
    # Refuse before loading external inputs or performing engine work.
    if args.cycles < 1:
        ap.error("--cycles must be a positive integer")
    if not math.isfinite(args.dmin) or args.dmin < 0:
        ap.error("--dmin must be a finite non-negative number")
    if args.condition_prompts and not args.prompts:
        ap.error("--condition-prompts requires --prompts JSONL path")

    # External inputs must fail as CLI usage errors, not unhandled tracebacks.
    # Read everything before constructing the engine or generating any output.
    try:
        spec = load_spec(args.spec) if args.spec else OESpec(**DEFAULT_SPEC)
    except (OSError, UnicodeError, ValueError) as exc:
        ap.error(f"--spec could not be loaded: {exc}")
    errs = validate_pipeline(spec)
    if errs:
        print("Spec validation errors:", *[f"- {e}" for e in errs], sep="\n")
        sys.exit(2)

    try:
        prompts = read_jsonl(args.prompts) if args.prompts else DEFAULT_PROMPTS
    except (OSError, UnicodeError, ValueError) as exc:
        ap.error(f"--prompts could not be loaded: {exc}")

    eng = OriginEngine(d_min=args.dmin, seed=args.seed)
    eng.phase.graph_format = args.graph_format

    if args.prompts and not args.condition_prompts:
        print("Notice: --prompts input is parsed but not used to condition generation; "
              "--cycles determines emission count.", file=sys.stderr)
    try:
        outputs = run_prompts(eng, prompts, cycles=args.cycles,
                              condition_prompts=args.condition_prompts)
    except ValueError as exc:
        ap.error(str(exc))

    print("=== Ψ Emissions ===")
    for i,o in enumerate(outputs,1):
        meta = o['meta']
        short_meta = {k: meta[k] for k in ["phase_level","phase_fired","novelty_score","target_d","grammar_mode","alphabet_len"] if k in meta}
        if "graph_file" in meta:
            short_meta["graph_file"] = meta["graph_file"]
        print(f"{i:02d}: {o['payload']} :: {short_meta}")

    print("\n=== Tests ===")
    r1 = test_oe_compliance(outputs, d_min=args.dmin)
    r2 = test_non_reference(outputs, tau_max=DEFAULTS["tau_max"])
    r3 = test_dependency_bound(outputs, epsilon_max=DEFAULTS["epsilon_max"])
    r4 = test_phase_shift(outputs)
    r5 = test_graph_output(outputs)
    r6 = test_graph_dump_consistency(outputs)
    report = scorecard([r1,r2,r3,r4,r5,r6])

    for row in report["per_test"]:
        label = row.pop("name"); score = row.pop("score")
        print(f"- {label}: {score}  ({row})")
    print(f"\nOverall Avg: {report['avg']}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
