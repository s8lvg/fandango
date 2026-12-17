from __future__ import annotations

import ast
import math
import random
import re
import types
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from fandango.constraints.comparison import ComparisonConstraint
from fandango.constraints.conjunction import ConjunctionConstraint
from fandango.constraints.constraint import Constraint
from fandango.constraints.expression import ExpressionConstraint
from fandango.constraints.failing_tree import Comparison
from fandango.language.grammar.grammar import Grammar
from fandango.language.grammar.nodes.node import Node, NodeType
from fandango.language.search import AnnotatedSearch, NonTerminalSearch, StarSearch
from fandango.language.symbols.non_terminal import NonTerminal
from fandango.language.symbols.terminal import Terminal
from fandango.language.tree import DerivationTree
from fandango.language.tree_value import TreeValueType


@dataclass(frozen=True)
class CodecMatch:
    nt: NonTerminal
    encode: Callable[[int], str | bytes]
    domain: tuple[int, int]  # inclusive (lo, hi), or (-10**18, 10**18) if unbounded
    direct_byte_width: Optional[int] = None  # if set, <nt> is provably N unconstrained <byte>s


@dataclass(frozen=True)
class Codec:
    name: str
    matcher: Callable[[ast.AST, dict[str, NonTerminal], Grammar], Optional[CodecMatch]]


_CODEC_REGISTRY: list[Codec] = []


def register_codec(codec: Codec) -> None:
    """Register a custom AST-to-integer codec for startup constraint pre-optimization."""
    _CODEC_REGISTRY.append(codec)


def _infer_fixed_byte_width(nt: NonTerminal, grammar: Grammar) -> Optional[int]:
    """Return N if `nt` is provably N unconstrained <byte>s (no child NTs other than <byte>)."""
    if grammar.get_byte_coalesce_cost() is None or nt not in grammar.rules:
        return None
    cur = nt
    seen: set[NonTerminal] = set()
    for _ in range(4):
        if cur in seen or cur not in grammar.rules or cur in grammar.generators:
            return None
        seen.add(cur)
        rule = grammar.rules[cur]
        if rule.node_type == NodeType.NON_TERMINAL:
            if str(rule.symbol) == "<byte>":
                return 1
            cur = rule.symbol
            continue
        if (
            rule.node_type == NodeType.REPETITION
            and rule.bounds_constraint is None
            and rule.node.node_type == NodeType.NON_TERMINAL
            and str(rule.node.symbol) == "<byte>"
            and rule.internal_max is not None
            and rule.min == rule.internal_max
            and rule.min > 0
        ):
            return rule.min
        if rule.node_type == NodeType.CONCATENATION:
            kids = rule.children()
            if kids and all(
                c.node_type == NodeType.NON_TERMINAL and str(c.symbol) == "<byte>"
                for c in kids
            ):
                return len(kids)
        return None
    return None


def _match_nt_ref(node: ast.AST, var_map: dict[str, NonTerminal]) -> Optional[NonTerminal]:
    if isinstance(node, ast.Name) and node.id in var_map:
        return var_map[node.id]
    return None


def _match_decimal_int(
    node: ast.AST, var_map: dict[str, NonTerminal], grammar: Grammar
) -> Optional[CodecMatch]:
    # Matches int(<x>) or int(str(<x>))
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "int" and len(node.args) == 1 and not node.keywords):
        return None
    arg = node.args[0]
    nt = _match_nt_ref(arg, var_map)
    if nt is None and isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "str" and len(arg.args) == 1:
        nt = _match_nt_ref(arg.args[0], var_map)
    if nt is None:
        return None
    return CodecMatch(nt=nt, encode=str, domain=(-10**18, 10**18))


def _match_from_bytes(
    node: ast.AST, var_map: dict[str, NonTerminal], grammar: Grammar
) -> Optional[CodecMatch]:
    # Matches int.from_bytes(bytes(<x>), 'big'|'little', signed=...)
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_bytes"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "int"
        and len(node.args) >= 2
    ):
        return None
    b_arg = node.args[0]
    nt = _match_nt_ref(b_arg, var_map)
    if nt is None and isinstance(b_arg, ast.Call) and isinstance(b_arg.func, ast.Name) and b_arg.func.id == "bytes" and len(b_arg.args) == 1:
        nt = _match_nt_ref(b_arg.args[0], var_map)
    if nt is None:
        return None
    if not (isinstance(node.args[1], ast.Constant) and node.args[1].value in ("big", "little")):
        return None
    endian = str(node.args[1].value)
    signed = False
    for kw in node.keywords:
        if kw.arg == "signed" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
            signed = kw.value.value
        else:
            return None
    width = _infer_fixed_byte_width(nt, grammar)
    if width is None or width > 8:
        return None
    lo = -(1 << (8 * width - 1)) if signed else 0
    hi = (1 << (8 * width - 1)) - 1 if signed else (1 << (8 * width)) - 1
    return CodecMatch(
        nt=nt,
        encode=lambda v, _w=width, _e=endian, _s=signed: int(v).to_bytes(_w, _e, signed=_s),
        domain=(lo, hi),
        direct_byte_width=width,
    )


register_codec(Codec("decimal_int", _match_decimal_int))
register_codec(Codec("int_from_bytes", _match_from_bytes))


def _bare_single_nt_map(constraint: Constraint) -> Optional[dict[str, NonTerminal]]:
    searches = getattr(constraint, "searches", None)
    if not searches or len(searches) != 1:
        return None
    var_name, search = next(iter(searches.items()))
    if isinstance(search, AnnotatedSearch):
        search = search.inner
    if isinstance(search, StarSearch) or not isinstance(search, NonTerminalSearch):
        return None
    if getattr(search, "parent", None) is not None:
        return None
    aps = search.get_access_points(include_base=True)
    if len(aps) != 1:
        return None
    return {var_name: aps[0]}


def _match_registered_codec(
    node: ast.AST, var_map: dict[str, NonTerminal], grammar: Grammar
) -> Optional[CodecMatch]:
    for codec in _CODEC_REGISTRY:
        m = codec.matcher(node, var_map, grammar)
        if m is not None:
            return m
    return None


def _ast_to_sympy(
    node: ast.AST,
    sym: Any,
    var_map: dict[str, NonTerminal],
    grammar: Grammar,
    sp: Any,
    found_codec: list[CodecMatch],
) -> Any:
    cm = _match_registered_codec(node, var_map, grammar)
    if cm is not None:
        if found_codec and found_codec[0].nt != cm.nt:
            return None
        if not found_codec:
            found_codec.append(cm)
        return sym
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return sp.Integer(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _ast_to_sympy(node.operand, sym, var_map, grammar, sp, found_codec)
        if v is None:
            return None
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
        return None
    if isinstance(node, ast.BinOp):
        l = _ast_to_sympy(node.left, sym, var_map, grammar, sp, found_codec)
        r = _ast_to_sympy(node.right, sym, var_map, grammar, sp, found_codec)
        if l is None or r is None:
            return None
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        return None
    return None


def _solve_single_constraint(
    constraint: Constraint, grammar: Grammar, sp: Any
) -> Optional[tuple[CodecMatch, Any]]:
    if not isinstance(constraint, (ComparisonConstraint, ExpressionConstraint)):
        return None
    var_map = _bare_single_nt_map(constraint)
    if var_map is None:
        return None
    nt = next(iter(var_map.values()))
    if nt in grammar.generators or nt not in grammar.rules:
        return None

    # Parse constraint Python expression AST
    if isinstance(constraint, ExpressionConstraint):
        expr_src = constraint.expression
    else:
        expr_src = f"{constraint._left} {constraint._operator.value} {constraint._right}"
    try:
        tree = ast.parse(expr_src, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(tree, ast.Compare) or len(tree.ops) != 1:
        return None

    x = sp.Symbol("x", integer=True)
    op = tree.ops[0]
    found: list[CodecMatch] = []

    if isinstance(op, (ast.In, ast.NotIn)):
        lhs = _ast_to_sympy(tree.left, x, var_map, grammar, sp, found)
        if lhs is None or not found or lhs != x:
            return None
        rhs_node = tree.comparators[0]
        if not isinstance(rhs_node, (ast.Tuple, ast.List, ast.Set)):
            return None
        vals: list[int] = []
        for elt in rhs_node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int) and not isinstance(elt.value, bool):
                vals.append(elt.value)
            elif isinstance(elt, ast.UnaryOp) and isinstance(elt.op, ast.USub) and isinstance(elt.operand, ast.Constant) and isinstance(elt.operand.value, int):
                vals.append(-elt.operand.value)
            else:
                return None
        fset = sp.FiniteSet(*vals)
        sol = fset if isinstance(op, ast.In) else sp.Complement(sp.S.Integers, fset)
        return (found[0], sol)

    lhs = _ast_to_sympy(tree.left, x, var_map, grammar, sp, found)
    rhs = _ast_to_sympy(tree.comparators[0], x, var_map, grammar, sp, found)
    if lhs is None or rhs is None or not found:
        return None

    try:
        if isinstance(op, ast.Eq):
            sol = sp.solveset(sp.Eq(lhs, rhs), x, domain=sp.S.Integers)
        elif isinstance(op, ast.NotEq):
            eq_sol = sp.solveset(sp.Eq(lhs, rhs), x, domain=sp.S.Integers)
            sol = sp.Complement(sp.S.Integers, eq_sol)
        elif isinstance(op, ast.Lt):
            sol = sp.solveset(lhs < rhs, x, domain=sp.S.Integers)
        elif isinstance(op, ast.LtE):
            sol = sp.solveset(lhs <= rhs, x, domain=sp.S.Integers)
        elif isinstance(op, ast.Gt):
            sol = sp.solveset(lhs > rhs, x, domain=sp.S.Integers)
        elif isinstance(op, ast.GtE):
            sol = sp.solveset(lhs >= rhs, x, domain=sp.S.Integers)
        else:
            return None
    except Exception:
        return None
    return (found[0], sol)


def _build_int_sampler(sol_set: Any, lo_dom: int, hi_dom: int, sp: Any) -> Optional[Callable[[], int]]:
    bounded = sp.Intersection(sol_set, sp.Range(lo_dom, hi_dom + 1))
    if bounded is sp.EmptySet:
        return None
    if isinstance(bounded, sp.FiniteSet):
        vals = tuple(int(v) for v in bounded if v.is_Integer)
        if not vals or len(vals) != len(bounded):
            return None
        if len(vals) == 1:
            v0 = vals[0]
            return lambda _v=v0: _v
        return lambda _vs=vals, _ch=random.choice: _ch(_vs)

    excl: set[int] = set()
    base = bounded
    if isinstance(base, sp.Complement) and isinstance(base.args[1], sp.FiniteSet):
        excl = {int(v) for v in base.args[1] if v.is_Integer}
        base = base.args[0]
    try:
        inf_v, sup_v = base.inf, base.sup
        if inf_v in (sp.oo, -sp.oo) or sup_v in (sp.oo, -sp.oo):
            return None
        lo, hi = math.ceil(float(inf_v)), math.floor(float(sup_v))
    except Exception:
        return None
    while lo <= hi and not base.contains(sp.Integer(lo)):
        lo += 1
    while hi >= lo and not base.contains(sp.Integer(hi)):
        hi -= 1
    if lo > hi:
        return None
    if not excl:
        if lo == hi:
            return lambda _v=lo: _v
        return lambda _lo=lo, _hi=hi, _ri=random.randint: _ri(_lo, _hi)

    def _sample_excl(_lo: int = lo, _hi: int = hi, _ex: set[int] = excl, _ri: Any = random.randint) -> int:
        for _ in range(32):
            v = _ri(_lo, _hi)
            if v not in _ex:
                return v
        return _lo

    return _sample_excl


def _flatten_top_conjunctions(constraints: list[Constraint]) -> list[Constraint]:
    out: list[Constraint] = []
    for c in constraints:
        if isinstance(c, ConjunctionConstraint):
            out.extend(_flatten_top_conjunctions(list(c.constraints)))
        else:
            out.append(c)
    return out


def build_fast_samplers(
    grammar: Grammar, hard_constraints: list[Constraint]
) -> dict[NonTerminal, Callable[[], Optional[DerivationTree]]]:
    """
    Sound startup pre-optimizer using registered codecs + SymPy.
    Returns fast DerivationTree samplers for constrained non-terminals without
    removing any constraints from Evaluator (constraints remain as guards).
    """
    if not hard_constraints:
        return {}

    flat = _flatten_top_conjunctions(hard_constraints)
    # Fast pre-check: avoid importing SymPy (~300ms) if no constraint has a single bare NT
    candidates = [
        c
        for c in flat
        if isinstance(c, (ComparisonConstraint, ExpressionConstraint))
        and _bare_single_nt_map(c) is not None
    ]
    if not candidates:
        return {}

    try:
        import sympy as sp  # type: ignore[import-untyped]
    except ImportError:
        return {}

    by_nt: dict[NonTerminal, tuple[CodecMatch, list[Any]]] = {}
    for c in candidates:
        res = _solve_single_constraint(c, grammar, sp)
        if res is None:
            continue
        cm, sol = res
        if cm.nt in by_nt:
            prev_cm, sols = by_nt[cm.nt]
            if prev_cm.direct_byte_width != cm.direct_byte_width:
                continue
            sols.append(sol)
        else:
            by_nt[cm.nt] = (cm, [sol])

    samplers: dict[NonTerminal, Callable[[], Optional[DerivationTree]]] = {}
    for nt, (cm, sols) in by_nt.items():
        combined = sols[0]
        for s in sols[1:]:
            combined = sp.Intersection(combined, s)
        int_sampler = _build_int_sampler(combined, cm.domain[0], cm.domain[1], sp)
        if int_sampler is None:
            continue

        if cm.direct_byte_width is not None:
            cost = grammar.get_byte_coalesce_cost() or 1
            width = cm.direct_byte_width
            encode = cm.encode

            def _make_byte_tree(
                _nt: NonTerminal = nt,
                _samp: Callable[[], int] = int_sampler,
                _enc: Callable[[int], str | bytes] = encode,
                _ls: int = cost * width,
            ) -> Optional[DerivationTree]:
                raw = _enc(_samp())
                leaf = DerivationTree(Terminal(raw))
                leaf._logical_size = _ls
                return DerivationTree(_nt, [leaf])

            samplers[nt] = _make_byte_tree
        else:
            # Verify grammar compliance with grammar.parse() (fast-pathed for regexes!)
            sample_tree = grammar.parse(cm.encode(int_sampler()), start=nt)
            if sample_tree is None:
                continue
            encode = cm.encode

            def _make_parsed_tree(
                _nt: NonTerminal = nt,
                _samp: Callable[[], int] = int_sampler,
                _enc: Callable[[int], str | bytes] = encode,
                _g: Grammar = grammar,
            ) -> Optional[DerivationTree]:
                return _g.parse(_enc(_samp()), start=_nt)

            samplers[nt] = _make_parsed_tree

    return samplers


_NT_STR_RE = re.compile(r"<[A-Za-z0-9_.:-]+>")


def _extract_helper_nt_names(obj: Any, seen: set[int], out: set[str]) -> None:
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(obj, str):
        for m in _NT_STR_RE.findall(obj):
            out.add(m)
    elif isinstance(obj, types.CodeType):
        for c in obj.co_consts:
            _extract_helper_nt_names(c, seen, out)
    elif isinstance(obj, types.FunctionType):
        _extract_helper_nt_names(obj.__code__, seen, out)
    elif isinstance(obj, (tuple, list, set, frozenset)):
        for item in obj:
            _extract_helper_nt_names(item, seen, out)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _extract_helper_nt_names(k, seen, out)
            _extract_helper_nt_names(v, seen, out)


def build_unobserved_subtree_samplers(
    grammar: Grammar,
    pinned_symbols: set[NonTerminal],
) -> dict[NonTerminal, Callable[[], Optional[DerivationTree]]]:
    """
    Compile maximal unobserved, non-recursive subtrees into flat Python samplers
    (constant folding + <byte> run fusion + regex/concatenation/alt collapse).
    Never mutates grammar.rules and skips any symbol referenced by constraints,
    generators, or Python helper code.
    """
    pinned: set[NonTerminal] = (
        set(pinned_symbols)
        | set(grammar.generators.keys())
        | {NonTerminal("<start>")}
    )
    # Pin any <nt> name referenced as a string literal in Python helpers (tree walkers)
    seen_objs: set[int] = set()
    helper_names: set[str] = set()
    for ns in (
        getattr(grammar, "_local_variables", None),
        getattr(grammar, "_global_variables", None),
    ):
        if isinstance(ns, dict):
            for k, v in ns.items():
                if k != "__builtins__" and isinstance(
                    v, (types.FunctionType, types.CodeType, str, tuple, list, dict, set)
                ):
                    _extract_helper_nt_names(v, seen_objs, helper_names)
    for name in helper_names:
        nt = NonTerminal(name)
        if nt in grammar.rules:
            pinned.add(nt)

    byte_cost = grammar.get_byte_coalesce_cost()
    byte_nt = NonTerminal("<byte>")

    # Build call graph & check local compatibility
    children_of: dict[NonTerminal, list[NonTerminal]] = {}
    parents_of: dict[NonTerminal, set[NonTerminal]] = {}
    blocked: set[NonTerminal] = set(pinned)
    local_vtypes: dict[NonTerminal, set[TreeValueType]] = {}

    for nt, rule in grammar.rules.items():
        kids: list[NonTerminal] = []
        vts: set[TreeValueType] = set()
        ok = nt not in blocked
        stack: list[Node] = [rule]
        while stack:
            nd = stack.pop()
            nt_t = nd.node_type
            if nt_t == NodeType.NON_TERMINAL:
                sym = nd.symbol
                kids.append(sym)
                if sym not in grammar.rules or getattr(nd, "sender", None) is not None or getattr(nd, "recipient", None) is not None:
                    ok = False
                elif sym == byte_nt:
                    if byte_cost is None:
                        ok = False
                    else:
                        vts.add(TreeValueType.BYTES)
            elif nt_t == NodeType.TERMINAL:
                tv = nd.symbol.value()
                if tv.is_type(TreeValueType.BYTES):
                    vts.add(TreeValueType.BYTES)
                elif tv.is_type(TreeValueType.STRING):
                    vts.add(TreeValueType.STRING)
                else:
                    ok = False
            elif nt_t == NodeType.REPETITION:
                if getattr(nd, "bounds_constraint", None) is not None:
                    ok = False
                elif nd.internal_max is None and not (
                    nd.node.node_type == NodeType.NON_TERMINAL
                    and nd.node.symbol == byte_nt
                    and byte_cost is not None
                ):
                    ok = False
                stack.append(nd.node)
            elif nt_t in (NodeType.CONCATENATION, NodeType.ALTERNATIVE):
                stack.extend(nd.children())
            else:
                ok = False
        children_of[nt] = kids
        for k in kids:
            parents_of.setdefault(k, set()).add(nt)
        if not ok:
            blocked.add(nt)
        else:
            local_vtypes[nt] = vts

    # Detect cycles (block any rule that can reach a cycle so max_nodes is respected)
    state: dict[NonTerminal, int] = {}  # 0=unvisited, 1=visiting, 2=done
    for nt in grammar.rules:
        if state.get(nt, 0) != 0:
            continue
        dfs: list[tuple[NonTerminal, int]] = [(nt, 0)]
        state[nt] = 1
        while dfs:
            cur, idx = dfs[-1]
            kids = children_of.get(cur, ())
            if idx < len(kids):
                dfs[-1] = (cur, idx + 1)
                nxt = kids[idx]
                if nxt == byte_nt and byte_cost is not None:
                    continue
                st = state.get(nxt, 0)
                if st == 1:
                    blocked.add(cur)
                    blocked.add(nxt)
                elif st == 0 and nxt in grammar.rules:
                    state[nxt] = 1
                    dfs.append((nxt, 0))
            else:
                state[cur] = 2
                dfs.pop()

    # Propagate blocked upward along reverse call edges
    q = deque(blocked)
    while q:
        cur = q.popleft()
        for p in parents_of.get(cur, ()):
            if p not in blocked:
                blocked.add(p)
                q.append(p)

    eligible = set(grammar.rules.keys()) - blocked
    if byte_nt in eligible:
        eligible.discard(byte_nt)
    if not eligible:
        return {}

    # Propagate value types & filter mixed STR/BYTES subtrees
    vtypes: dict[NonTerminal, set[TreeValueType]] = {
        nt: set(local_vtypes.get(nt, set())) for nt in eligible
    }
    changed = True
    while changed:
        changed = False
        for nt in eligible:
            before = len(vtypes[nt])
            for k in children_of.get(nt, ()):
                if k in vtypes:
                    vtypes[nt].update(vtypes[k])
            if len(vtypes[nt]) != before:
                changed = True
    mixed = {nt for nt in eligible if len(vtypes[nt]) != 1}
    if mixed:
        q = deque(mixed)
        while q:
            cur = q.popleft()
            if cur in eligible:
                eligible.remove(cur)
                blocked.add(cur)
                for p in parents_of.get(cur, ()):
                    if p in eligible:
                        q.append(p)
    if not eligible:
        return {}

    # Compile each eligible rule into a flat (fn, is_const, const_val, logical_size)
    compiled: dict[NonTerminal, tuple[Callable[[], Any], bool, Any, int]] = {}

    def compile_node(nd: Node, is_bytes: bool) -> tuple[Callable[[], Any], bool, Any, int]:
        nt_t = nd.node_type
        joiner: Any = b"".join if is_bytes else "".join
        empty: Any = b"" if is_bytes else ""
        if nt_t == NodeType.TERMINAL:
            if not nd.symbol.is_regex:
                v = nd.symbol.value()
                val: Any = bytes(v) if is_bytes else str(v)
                return (lambda _v=val: _v), True, val, 1
            sampler = nd._get_regex_sampler()
            return sampler, False, None, 1
        if nt_t == NodeType.NON_TERMINAL:
            sym = nd.symbol
            if sym == byte_nt and byte_cost is not None:
                return (lambda _rb=random.randbytes: _rb(1)), False, None, byte_cost
            return compile_nt(sym)
        if nt_t == NodeType.CONCATENATION:
            kids = nd.children()
            parts: list[Callable[[], Any]] = []
            const_buf: list[Any] = []
            byte_run = 0
            total_sz = 0
            all_const = True

            def flush_const() -> None:
                if const_buf:
                    cval = joiner(const_buf)
                    parts.append(lambda _v=cval: _v)
                    const_buf.clear()

            def flush_bytes() -> None:
                nonlocal byte_run
                if byte_run > 0:
                    n = byte_run
                    parts.append(lambda _n=n, _rb=random.randbytes: _rb(_n))
                    byte_run = 0

            for ch in kids:
                if is_bytes and ch.node_type == NodeType.NON_TERMINAL and ch.symbol == byte_nt and byte_cost is not None:
                    flush_const()
                    byte_run += 1
                    total_sz += byte_cost
                    all_const = False
                    continue
                flush_bytes()
                fn, ic, cv, sz = compile_node(ch, is_bytes)
                total_sz += sz
                if ic:
                    const_buf.append(cv)
                else:
                    flush_const()
                    parts.append(fn)
                    all_const = False
            flush_bytes()
            if all_const:
                cval = joiner(const_buf)
                return (lambda _v=cval: _v), True, cval, max(1, total_sz)
            flush_const()
            if len(parts) == 1:
                return parts[0], False, None, max(1, total_sz)
            pts = tuple(parts)
            return (lambda _ps=pts, _j=joiner: _j(f() for f in _ps)), False, None, max(1, total_sz)
        if nt_t == NodeType.ALTERNATIVE:
            brs = [compile_node(ch, is_bytes) for ch in nd.children()]
            if len(brs) == 1:
                return brs[0]
            fns = tuple(b[0] for b in brs)
            min_sz = min(b[3] for b in brs)
            return (lambda _fs=fns, _ch=random.choice: _ch(_fs)()), False, None, max(1, min_sz)
        if nt_t == NodeType.REPETITION:
            lo = nd.min
            hi = nd.max
            if is_bytes and nd.node.node_type == NodeType.NON_TERMINAL and nd.node.symbol == byte_nt and byte_cost is not None:
                sz = max(1, byte_cost * max(1, lo))
                if lo == hi:
                    return (lambda _n=lo, _rb=random.randbytes: _rb(_n)), False, None, sz
                return (lambda _lo=lo, _hi=hi, _ri=random.randint, _rb=random.randbytes: _rb(_ri(_lo, _hi))), False, None, sz
            sub_fn, _, _, sub_sz = compile_node(nd.node, is_bytes)
            sz = max(1, sub_sz * max(1, lo))
            if lo == hi:
                return (lambda _n=lo, _fn=sub_fn, _j=joiner: _j(_fn() for _ in range(_n))), False, None, sz
            return (lambda _lo=lo, _hi=hi, _fn=sub_fn, _ri=random.randint, _j=joiner: _j(_fn() for _ in range(_ri(_lo, _hi)))), False, None, sz
        return (lambda _e=empty: _e), True, empty, 1

    def compile_nt(nt: NonTerminal) -> tuple[Callable[[], Any], bool, Any, int]:
        if nt in compiled:
            return compiled[nt]
        is_bytes = TreeValueType.BYTES in vtypes[nt]
        fn, ic, cv, sz = compile_node(grammar.rules[nt], is_bytes)
        res = (fn, ic, cv, sz + 1)
        compiled[nt] = res
        return res

    # Only install maximal boundary rules (called by a blocked parent, or <start>)
    start_nt = NonTerminal("<start>")
    boundary: list[NonTerminal] = []
    for nt in eligible:
        if nt == start_nt or any(p in blocked for p in parents_of.get(nt, ())):
            boundary.append(nt)

    samplers: dict[NonTerminal, Callable[[], Optional[DerivationTree]]] = {}
    for nt in boundary:
        fn, ic, cv, sz = compile_nt(nt)
        # Only worthwhile if it collapses at least 2 nodes or is a constant/byte-run
        if sz < 3 and not ic:
            continue
        if ic:
            def _const_tree(_nt: NonTerminal = nt, _val: Any = cv, _sz: int = sz) -> DerivationTree:
                leaf = DerivationTree(Terminal(_val))
                leaf._logical_size = _sz
                return DerivationTree(_nt, [leaf])
            samplers[nt] = _const_tree
        else:
            def _dyn_tree(_nt: NonTerminal = nt, _fn: Callable[[], Any] = fn, _sz: int = sz) -> DerivationTree:
                leaf = DerivationTree(Terminal(_fn()))
                leaf._logical_size = _sz
                return DerivationTree(_nt, [leaf])
            samplers[nt] = _dyn_tree

    return samplers


def topological_sort_constraints(constraints: list[Constraint]) -> list[Constraint]:
    """
    Order hard constraints so constraints that repair symbol X run before
    constraints that read X on the RHS to repair Y (OAG dependency order).
    """
    n = len(constraints)
    if n <= 1:
        return constraints

    # Extract (writes, reads) for equality ComparisonConstraints
    writes: list[set[NonTerminal]] = []
    reads: list[set[NonTerminal]] = []
    for c in constraints:
        if isinstance(c, ComparisonConstraint) and c._operator == Comparison.EQUAL:
            l_aps = set(
                ap
                for s in c.searches.values()
                if isinstance(s, AnnotatedSearch) and s.annotation == "l"
                for ap in s.get_access_points(include_base=True)
            )
            r_aps = set(
                ap
                for s in c.searches.values()
                if isinstance(s, AnnotatedSearch) and s.annotation == "r"
                for ap in s.get_access_points(include_base=True)
            )
            if len(l_aps) == 1 and r_aps and not (l_aps & r_aps):
                writes.append(l_aps)
                reads.append(r_aps)
                continue
        writes.append(set())
        reads.append(set())

    writers_of: dict[NonTerminal, list[int]] = {}
    for idx, ws in enumerate(writes):
        for sym in ws:
            writers_of.setdefault(sym, []).append(idx)

    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for idx, rs in enumerate(reads):
        for sym in rs:
            for w_idx in writers_of.get(sym, ()):
                if w_idx != idx:
                    adj[w_idx].append(idx)
                    indeg[idx] += 1

    ready = deque(i for i in range(n) if indeg[i] == 0)
    order: list[int] = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)

    if len(order) < n:
        seen = set(order)
        order.extend(i for i in range(n) if i not in seen)
    return [constraints[i] for i in order]
