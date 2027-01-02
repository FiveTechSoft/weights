"""Harbour -> Rust transpiler with WSPLang weight dispatch.

Declared subset only (see laterales/harbour-rust-wsplang-20270102/
PLAN.md). The construct-to-template rules are learned in closed form
(ridge, no gradient, no donor weights) from lived Harbour programs
into a weight matrix; every AST node of a new program is dispatched
through those weights, unknown constructs abstain, and editing a
rule is a sparse weight patch with byte-exact rollback. Templates
are designer-given; the law lives here in Python+numpy and the
.wspl program declares and guards the result.
"""
import hashlib
import re

import numpy as np


class AbstainError(Exception):
    """Unsupported construct: abstain, never silently mistranspile."""


UNSUPPORTED = {"CLASS", "USE", "DEFINE", "ACTIVATE", "DBCREATE",
               "APPEND", "REPLACE", "SEEK", "INDEX",
               "BEGIN", "TRY", "METHOD",
               "DATA", "ENDCLASS", "CREATE", "FROM", "INHERIT", "FIELD"}

# ---------------------------------------------------------------- lexer
TOKEN_RE = re.compile(r"""
    (?P<nl>\n)
  | (?P<ws>[ \t\r]+)
  | (?P<comment>//[^\n]*|&&[^\n]*|/\*.*?\*/)
  | (?P<str>"[^"\n]*"|'[^'\n]*')
  | (?P<num>\d+\.\d+|\d+|\.\d+)
  | (?P<logic>\.(?:T|F|AND|OR|NOT)\.)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>:=|==|!=|<>|<=|>=|\+\+|--|\+=|-=|\*=|/=|=>|->|\*\*|.)
""", re.VERBOSE | re.IGNORECASE | re.DOTALL)


def _strip_block_comments(src):
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = src.find(c, i + 1)
            j = n if j < 0 else j + 1
            out.append(src[i:j]); i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(ch if ch == "\n" else " "
                               for ch in src[i:j]))
            i = j
        else:
            out.append(c); i += 1
    return "".join(out)


def _preprocess(src):
    src = _strip_block_comments(src)
    src = re.sub(r";[ \t]*\n", " ", src)  # line continuation
    defines = {"__HARBOUR__": "1"}
    funcs = {}
    out = []
    stack = []  # (parent_active, branch_taken, active)
    active = True
    for ln in src.split("\n"):
        st = ln.strip()
        m = re.match(r"(?i)#\s*(ifdef|ifndef)\s+([A-Za-z_]\w*)", st)
        if m:
            cond = m.group(2) in defines or m.group(2) in funcs
            if m.group(1).lower() == "ifndef":
                cond = not cond
            stack.append((active, cond, active and cond))
            active = stack[-1][2]; out.append(""); continue
        m = re.match(r"(?i)#\s*if\s+(.*)$", st)
        if m:
            expr = m.group(1)
            cond = None
            dm = re.fullmatch(r"!?\s*defined\s*\(?\s*([A-Za-z_]\w*)\s*\)?",
                              expr)
            if dm:
                cond = dm.group(1) in defines
                if expr.strip().startswith("!"):
                    cond = not cond
            elif re.fullmatch(r"[A-Za-z_]\w*", expr.strip()):
                cond = defines.get(expr.strip(), "0") not in ("0", "")
            if cond is None:
                out.append(ln); continue  # lex abstains honestly
            stack.append((active, cond, active and cond))
            active = stack[-1][2]; out.append(""); continue
        em = re.match(r"(?i)#\s*elif\s+(.*)$", st)
        if em and stack:
            parent, taken, _a = stack[-1]
            dm = re.fullmatch(r"!?\s*defined\s*\(?\s*([A-Za-z_]\w*)\s*\)?",
                              em.group(1).strip())
            cond = (dm.group(1) in defines) if dm else False
            if em.group(1).strip().startswith("!"):
                cond = not cond
            stack[-1] = (parent, taken or cond,
                         parent and not taken and cond)
            active = stack[-1][2]; out.append(""); continue
        if re.match(r"(?i)#\s*else\b", st) and stack:
            parent, taken, _a = stack[-1]
            stack[-1] = (parent, True, parent and not taken)
            active = stack[-1][2]; out.append(""); continue
        if re.match(r"(?i)#\s*endif\b", st) and stack:
            active = stack.pop()[0]; out.append(""); continue
        if not active:
            out.append(""); continue
        if st.startswith("*") or re.match(r"(?i)NOTE\b", st):
            out.append(""); continue
        cm = re.match(r"(?i)#\s*(?:x?command|x?translate)\s+([A-Za-z_]\w*)",
                      st)
        if cm:
            rest = "\n".join(src.split("\n"))
            uses = len(re.findall(r"(?i)\b" + re.escape(cm.group(1))
                                  + r"\b", rest))
            if uses <= 1:
                out.append(""); continue
            out.append(ln); continue
        if re.match(r"(?i)#\s*(include|pragma|warning|require)\b", st):
            out.append(""); continue
        m = re.match(r"(?i)#\s*undef\s+([A-Za-z_]\w*)", st)
        if m:
            defines.pop(m.group(1), None); funcs.pop(m.group(1), None)
            out.append(""); continue
        m = re.match(r"(?i)#\s*define\s+([A-Za-z_]\w*)\(([^)]*)\)\s*(.*)$",
                     st)
        if m:
            params = [p.strip() for p in m.group(2).split(",") if p.strip()]
            funcs[m.group(1)] = (params, m.group(3).strip())
            out.append(""); continue
        m = re.match(r"(?i)#\s*define\s+([A-Za-z_]\w*)\s*(.*)$", st)
        if m:
            defines[m.group(1)] = m.group(2).strip(); out.append(""); continue
        out.append(ln)
    src = "\n".join(out)
    for _ in range(4):
        changed = False
        for name, (params, body) in funcs.items():
            pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
            while True:
                m = pat.search(src)
                if not m:
                    break
                depth, j, args, cur = 1, m.end(), [], ""
                while j < len(src) and depth:
                    ch = src[j]
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if not depth:
                            break
                    if ch == "," and depth == 1:
                        args.append(cur); cur = ""
                    else:
                        cur += ch
                    j += 1
                args.append(cur)
                exp = body
                for p, a in zip(params, args):
                    exp = re.sub(r"\b" + re.escape(p) + r"\b",
                                 "(" + a.strip() + ")", exp)
                src = src[:m.start()] + "(" + exp + ")" + src[j + 1:]
                changed = True
        for name, val in defines.items():
            if name == "__HARBOUR__":
                continue
            new = re.sub(r"\b" + re.escape(name) + r"\b", val, src)
            changed = changed or new != src
            src = new
        if not changed:
            break
    return src


def line_start_hash(src, pos):
    bol = src.rfind("\n", 0, pos) + 1
    return src[bol:pos].strip() == ""


def lex(src):
    src = _preprocess(src)
    toks, line = [], 1
    for m in TOKEN_RE.finditer(src):
        kind = m.lastgroup
        val = m.group()
        if kind == "nl":
            toks.append(("NL", val, line)); line += 1
        elif kind in ("ws", "comment"):
            line += val.count("\n")
        elif kind == "str":
            toks.append(("STR", val[1:-1], line))
        elif kind == "num":
            toks.append(("NUM", val, line))
        elif kind == "logic":
            toks.append(("LOGIC", val.upper(), line))
        elif kind == "id":
            toks.append(("ID", val, line))
        else:
            if val == "&":
                raise AbstainError("macro & not supported")
            if val == "#" and line_start_hash(src, m.start()):
                raise AbstainError("preprocessor directive not supported")
            toks.append(("OP", val, line))
    toks.append(("EOF", "", line))
    return toks


# ---------------------------------------------------------------- parser
# AST node = (kind, ...) tuples; kind strings carry the variant that
# the weight dispatch must choose a template for.
class Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self, k=0):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def next(self):
        x = self.t[self.i]; self.i += 1; return x

    def skip_nl(self):
        while self.peek()[0] == "NL":
            self.next()

    def at_kw(self, *words):
        t = self.peek()
        return t[0] == "ID" and t[1].upper() in words

    def eat_kw(self, *words):
        if self.at_kw(*words):
            return self.next()
        return None

    def expect_op(self, val):
        t = self.next()
        if t[1] != val:
            raise SyntaxError(f"line {t[2]}: expected {val}, got {t[1]}")

    def expect_id(self):
        t = self.next()
        if t[0] != "ID":
            raise SyntaxError(f"line {t[2]}: expected name, got {t[1]}")
        return t[1]


def parse_program(src):
    p = Parser(lex(src))
    funcs = []
    p.skip_nl()
    while p.peek()[0] != "EOF":
        before = p.i
        if p.at_kw(*UNSUPPORTED):
            raise AbstainError(f"{p.peek()[1].upper()} not supported")
        if p.at_kw("INIT", "EXIT") and p.peek(1)[0] == "ID" and \
                p.peek(1)[1].upper() in ("FUNCTION", "PROCEDURE",
                                            "FUNC", "PROC"):
            prefix = p.next()[1].lower()
            f = parse_function(p)
            funcs.append((f"func:{prefix}", f[1], f[2], f[3]))
        elif p.at_kw("FUNCTION", "PROCEDURE", "FUNC", "PROC"):
            funcs.append(parse_function(p))
        else:
            body = parse_block(p, ())
            for f in funcs:
                if f[1].lower() == "main" and f[0] == "func:main":
                    f[3].extend(body); break
            else:
                funcs.append(("func:main", "Main", [], body))
        p.skip_nl()
        if p.i == before:
            raise SyntaxError(
                f"line {p.peek()[2]}: unexpected {p.peek()[1]}")
    if not funcs:
        raise SyntaxError("empty program")
    mains = [f for f in funcs if f[1].lower() == "main"]
    if len(mains) > 1:
        top = [f for f in mains if f[0] == "func:main"]
        real = [f for f in mains if f[0] != "func:main"]
        if top and real:
            real[0][3][:0] = top[0][3]
            funcs.remove(top[0])
    return funcs


def parse_function(p):
    kw = p.next()[1].upper()
    name = p.expect_id()
    params = []
    if p.peek()[1] == "(":
        p.next()
        while p.peek()[1] != ")":
            params.append(p.expect_id())
            if p.peek()[1] == ",":
                p.next()
        p.next()
    p.skip_nl()
    body = parse_block(p, ("FUNCTION", "PROCEDURE"))
    return (f"func:{kw.lower()}", name, params, body)


STOP = ("ENDIF", "ELSE", "ELSEIF", "ENDDO", "NEXT", "ENDCASE",
        "CASE", "OTHERWISE", "FUNCTION", "PROCEDURE", "ENDSWITCH")


def parse_block(p, stop):
    stmts = []
    p.skip_nl()
    while p.peek()[0] != "EOF" and not p.at_kw(*(stop or STOP)):
        if p.at_kw("INIT", "EXIT") and p.peek(1)[0] == "ID" and \
                p.peek(1)[1].upper() in ("FUNCTION", "PROCEDURE",
                                            "FUNC", "PROC"):
            break
        stmts.append(parse_stmt(p))
        p.skip_nl()
    return stmts


def parse_stmt(p):
    t = p.peek()
    if t[0] == "ID" and t[1].upper() in UNSUPPORTED:
        raise AbstainError(f"{t[1].upper()} not supported")
    if p.at_kw("LOCAL", "STATIC", "PRIVATE", "PUBLIC",
                   "PARAMETERS"):
        kw = p.next()[1].upper()
        decls = []
        while True:
            name = p.expect_id()
            init = None
            if p.peek()[1] == "[":
                dims = []
                while p.peek()[1] == "[":
                    p.next(); dims.append(parse_expr(p)); p.expect_op("]")
                init = ("call", "ARRAY", dims)
            if p.peek()[1] == ":=":
                p.next(); init = parse_expr(p)
            decls.append((name, init))
            if p.peek()[1] == ",":
                p.next(); continue
            break
        return (f"decl:{kw.lower()}", decls)
    if p.at_kw("IF") and p.peek(1)[1] != "(":
        p.next(); cond = parse_expr(p); p.skip_nl()
        arms = [(cond, parse_block(p, STOP))]
        while p.at_kw("ELSEIF"):
            p.next(); c = parse_expr(p); p.skip_nl()
            arms.append((c, parse_block(p, STOP)))
        other = []
        if p.at_kw("ELSE"):
            p.next(); p.skip_nl(); other = parse_block(p, STOP)
        if not p.eat_kw("ENDIF"):
            raise SyntaxError("IF without ENDIF")
        return ("if", arms, other)
    if p.at_kw("WHILE"):
        p.next(); cond = parse_expr(p); p.skip_nl()
        body = parse_block(p, STOP)
        if not p.eat_kw("ENDDO"):
            raise SyntaxError("WHILE without ENDDO")
        return ("while", cond, body)
    if p.at_kw("DO"):
        p.next()
        if p.eat_kw("WHILE"):
            cond = parse_expr(p); p.skip_nl()
            body = parse_block(p, STOP)
            if not p.eat_kw("ENDDO"):
                raise SyntaxError("DO WHILE without ENDDO")
            return ("while", cond, body)
        if p.eat_kw("CASE"):
            p.skip_nl(); arms, other = [], []
            while p.at_kw("CASE"):
                p.next(); c = parse_expr(p); p.skip_nl()
                arms.append((c, parse_block(p, STOP)))
            if p.at_kw("OTHERWISE"):
                p.next(); p.skip_nl(); other = parse_block(p, STOP)
            if not p.eat_kw("ENDCASE"):
                raise SyntaxError("DO CASE without ENDCASE")
            return ("case", arms, other)
        name = p.expect_id(); args = []
        if p.eat_kw("WITH"):
            args.append(parse_expr(p))
            while p.peek()[1] == ",":
                p.next(); args.append(parse_expr(p))
        return ("callstmt", ("call", name.upper(), args))
    if p.at_kw("FOR"):
        p.next()
        if p.eat_kw("EACH"):
            var = p.expect_id()
            if not p.eat_kw("IN"):
                raise SyntaxError("FOR EACH without IN")
            arr = parse_expr(p); p.skip_nl()
            body = parse_block(p, STOP)
            if not p.eat_kw("NEXT"):
                raise SyntaxError("FOR EACH without NEXT")
            return ("foreach", var, arr, body)
        var = p.expect_id(); p.expect_op(":=")
        lo = parse_expr(p)
        if not p.eat_kw("TO"):
            raise SyntaxError("FOR without TO")
        hi = parse_expr(p); step = None
        if p.eat_kw("STEP"):
            step = parse_expr(p)
        p.skip_nl(); body = parse_block(p, STOP)
        if not p.eat_kw("NEXT"):
            raise SyntaxError("FOR without NEXT")
        return ("for:step" if step else "for", var, lo, hi, step, body)
    if p.at_kw("SET") and p.peek(1)[1] != "(":
        p.next()
        words = []
        while p.peek()[0] not in ("NL", "EOF"):
            words.append(p.next()[1])
        head = words[0].upper() if words else ""
        if head in ("CURSOR", "COLOR", "CENTURY", "DATE", "TYPEAHEAD",
                    "CONFIRM", "EXACT", "FIXED", "DECIMALS", "BELL",
                    "CONSOLE", "ESCAPE", "INTENSITY", "SCOREBOARD",
                    "WRAP", "MESSAGE", "PATH", "DEFAULT", "DELIMITERS",
                    "EVENTMASK", "IDLE", "SCROLL"):
            return ("set:noop", head)
        raise AbstainError(f"SET {head} not supported")
    if p.at_kw("MEMVAR"):
        p.next(); names = []
        while p.peek()[0] == "ID":
            names.append(p.next()[1])
            if p.peek()[1] == ",":
                p.next()
        return ("decl:memvar", [(n, None) for n in names])
    if p.at_kw("SWITCH"):
        p.next(); expr = parse_expr(p); p.skip_nl()
        arms, other = [], []
        while p.at_kw("CASE"):
            p.next(); c = parse_expr(p); p.skip_nl()
            arms.append((c, parse_block(p, STOP + ("ENDSWITCH",))))
        if p.at_kw("OTHERWISE", "DEFAULT"):
            p.next(); p.skip_nl()
            other = parse_block(p, STOP + ("ENDSWITCH",))
        if not (p.eat_kw("ENDSWITCH") or p.eat_kw("END")):
            raise SyntaxError("SWITCH without ENDSWITCH")
        return ("switch", expr, arms, other)
    if p.at_kw("REQUEST"):
        p.next()
        while p.peek()[0] == "ID":
            p.next()
            if p.peek()[1] == ",":
                p.next()
        return ("request",)
    if p.at_kw("QUIT"):
        p.next(); return ("quit",)
    if p.at_kw("RETURN"):
        p.next()
        if p.peek()[0] in ("NL", "EOF"):
            return ("return:nil", None)
        return ("return:val", parse_expr(p))
    if p.at_kw("EXIT"):
        p.next(); return ("exit",)
    if p.at_kw("LOOP"):
        p.next(); return ("loop",)
    if t[1] == "?" and p.peek(1)[1] == "?":
        p.next(); p.next(); args = []
        if p.peek()[0] not in ("NL", "EOF"):
            args.append(parse_expr(p))
            while p.peek()[1] == ",":
                p.next(); args.append(parse_expr(p))
        return ("qqout", args)
    if t[1] == "?":
        p.next(); args = []
        if p.peek()[0] not in ("NL", "EOF"):
            args.append(parse_expr(p))
            while p.peek()[1] == ",":
                p.next(); args.append(parse_expr(p))
        return (f"qout:{min(len(args), 2)}", args)
    # assignment / compound / inc-dec / call statement
    expr = parse_expr(p)
    if p.peek()[1] in (":=", "+=", "-=", "*=", "/="):
        op = p.next()[1]
        rhs = parse_expr(p)
        kind = "assign" if op == ":=" else f"compound:{op[0]}"
        return (kind, expr, rhs)
    if expr[0] in ("postinc", "postdec"):
        return ("incdec", expr)
    return ("callstmt", expr)


# expression grammar, Harbour precedence (low -> high)
def parse_expr(p):
    x = parse_or(p)
    if p.peek()[1] == ":=" and x[0] in ("var", "index"):
        p.next()
        return ("assignexpr", x, parse_expr(p))
    return x


def parse_or(p):
    x = parse_and(p)
    while p.peek()[1] == ".OR.":
        p.next(); x = ("bin:or", x, parse_and(p))
    return x


def parse_and(p):
    x = parse_not(p)
    while p.peek()[1] == ".AND.":
        p.next(); x = ("bin:and", x, parse_not(p))
    return x


def parse_not(p):
    if p.peek()[1] == ".NOT.":
        p.next(); return ("un:not", parse_not(p))
    return parse_cmp(p)


CMP = {"==": "eq_exact", "=": "eq_prefix", "!=": "ne", "<>": "ne",
       "#": "ne",
       "<": "lt", ">": "gt", "<=": "le", ">=": "ge", "$": "contains"}


def parse_cmp(p):
    x = parse_add(p)
    while p.peek()[1] in CMP:
        op = p.next()[1]
        x = (f"bin:{CMP[op]}", x, parse_add(p))
    return x


def parse_add(p):
    x = parse_mul(p)
    while p.peek()[1] in ("+", "-"):
        op = p.next()[1]
        x = (f"bin:{'add' if op == '+' else 'sub'}", x, parse_mul(p))
    return x


def parse_mul(p):
    x = parse_unary(p)
    while p.peek()[1] in ("*", "/", "%", "**"):
        op = p.next()[1]
        name = {"*": "mul", "/": "div", "%": "mod", "**": "pow"}[op]
        x = (f"bin:{name}", x, parse_unary(p))
    return x


def parse_unary(p):
    if p.peek()[0] == "OP" and p.peek()[1] == "++":
        p.next(); return ("postinc", parse_unary(p))
    if p.peek()[0] == "OP" and p.peek()[1] == "--":
        p.next(); return ("postdec", parse_unary(p))
    if p.peek()[0] == "OP" and p.peek()[1] == "!":
        p.next(); return ("un:not", parse_unary(p))
    if p.peek()[0] == "OP" and p.peek()[1] == "-":
        p.next(); return ("un:neg", parse_unary(p))
    if p.peek()[0] == "OP" and p.peek()[1] == "+":
        p.next(); return parse_unary(p)
    return parse_postfix(p)


def parse_postfix(p):
    x = parse_atom(p)
    while True:
        if p.peek()[1] == "[":
            p.next(); idx = parse_expr(p); x = ("index", x, idx)
            while p.peek()[1] == ",":
                p.next(); x = ("index", x, parse_expr(p))
            p.expect_op("]")
        elif p.peek()[0] == "OP" and p.peek()[1] == "++":
            p.next(); x = ("postinc", x)
        elif p.peek()[0] == "OP" and p.peek()[1] == "--":
            p.next(); x = ("postdec", x)
        else:
            return x


def parse_atom(p):
    t = p.next()
    if t[0] == "NUM":
        return ("lit:num", t[1])
    if t[0] == "STR":
        return ("lit:str", t[1])
    if t[0] == "LOGIC":
        if t[1] in (".T.", ".F."):
            return ("lit:bool", t[1] == ".T.")
        raise SyntaxError(f"unexpected {t[1]}")
    if t[1] == "(":
        x = parse_expr(p); p.expect_op(")"); return x
    if t[1] == "[":
        parts = []
        while p.peek()[1] != "]" and p.peek()[0] != "EOF":
            parts.append(p.next()[1])
        p.expect_op("]")
        return ("lit:str", " ".join(parts))
    if t[1] == "{":
        if p.peek()[1] == "|":
            p.next(); params = []
            while p.peek()[1] != "|":
                params.append(p.expect_id())
                if p.peek()[1] == ",":
                    p.next()
            p.next(); exprs = []
            if p.peek()[1] != "}":
                exprs.append(parse_expr(p))
                while p.peek()[1] == ",":
                    p.next(); exprs.append(parse_expr(p))
            p.expect_op("}")
            return ("lit:code", params, exprs)
        items, is_hash = [], False
        if p.peek()[1] != "}":
            while True:
                if p.peek()[1] in (",", "}"):
                    items.append(("lit:nil",))
                    if p.peek()[1] == ",":
                        p.next(); continue
                    break
                first = parse_expr(p)
                if p.peek()[1] == "=>":
                    p.next(); is_hash = True
                    items.append((first, parse_expr(p)))
                else:
                    items.append(first)
                if p.peek()[1] == ",":
                    p.next(); continue
                break
        p.expect_op("}")
        return ("lit:hash", items) if is_hash else ("lit:array", items)
    if t[0] == "ID":
        up = t[1].upper()
        if up == "NIL":
            return ("lit:nil",)
        if up in UNSUPPORTED and not (up == "SET"
                                      and p.peek()[1] == "("):
            raise AbstainError(f"{up} not supported")
        if p.peek()[1] == "(":
            p.next(); args = []
            if p.peek()[1] != ")":
                args.append(parse_expr(p) if p.peek()[1] not in (",", ")")
                            else ("lit:nil",))
                while p.peek()[1] == ",":
                    p.next()
                    args.append(parse_expr(p) if p.peek()[1] not in (",", ")")
                                else ("lit:nil",))
            p.expect_op(")")
            return ("call", "IIF" if up == "IF" else up, args)
        return ("var", t[1])
    raise SyntaxError(f"line {t[2]}: unexpected {t[1]}")


# ---------------------------------------------------------------- nodes
def walk(node, ctx=()):
    """Yield (node, context-flags) for every dispatchable node."""
    if not isinstance(node, tuple) or not node:
        return
    kind = node[0]
    if isinstance(kind, str) and (":" in kind or kind in (
            "if", "while", "case", "foreach", "for", "assign",
            "exit", "loop", "callstmt", "incdec", "index", "call",
            "request", "quit", "qqout", "switch", "set:noop",
            "assignexpr",
            "var", "postinc", "postdec")):
        yield node, ctx
    child_ctx = ctx
    if kind in ("while", "for", "for:step", "foreach"):
        child_ctx = ctx + ("in_loop",)
    elif kind in ("if", "case"):
        child_ctx = ctx + ("in_branch",)
    for ch in node[1:]:
        yield from _walk_value(ch, child_ctx)


def _walk_value(v, ctx):
    if isinstance(v, tuple):
        if v and isinstance(v[0], str):
            yield from walk(v, ctx)
        else:  # arm (cond, body) or decl (name, init) pair
            for sub in v:
                yield from _walk_value(sub, ctx)
    elif isinstance(v, list):
        for item in v:
            yield from _walk_value(item, ctx)


def node_kind(node):
    return node[0]


# Correct template per kind: designer-given ground truth used only to
# build lived pairs; at transpile time dispatch goes through weights.
def correct_template(kind):
    return "tpl:" + kind


# ---------------------------------------------------------------- weights
class RuleWeights:
    def __init__(self, kinds, templates, W):
        self.kinds, self.templates, self.W = kinds, templates, W

    @classmethod
    def learn(cls, lived_sources, ridge=1e-3):
        pairs = []
        for src in lived_sources:
            for node, ctx in walk_program(parse_program(src)):
                pairs.append((node_kind(node), ctx,
                              correct_template(node_kind(node))))
        kinds = sorted({k for k, _, _ in pairs})
        templates = sorted({t for _, _, t in pairs})
        X = np.array([cls._feat(k, ctx, kinds) for k, ctx, _ in pairs])
        Y = np.zeros((len(pairs), len(templates)))
        for i, (_, _, t) in enumerate(pairs):
            Y[i, templates.index(t)] = 1.0
        A = X.T @ X + ridge * np.eye(X.shape[1])
        W = np.linalg.solve(A, X.T @ Y)
        return cls(kinds, templates, W)

    @staticmethod
    def _feat(kind, ctx, kinds):
        v = np.zeros(len(kinds) + 2)
        if kind in kinds:
            v[kinds.index(kind)] = 1.0
        v[-2] = 1.0 if "in_loop" in ctx else 0.0
        v[-1] = 1.0 if "in_branch" in ctx else 0.0
        return v

    def dispatch(self, node, ctx=()):
        kind = node_kind(node)
        if kind not in self.kinds:
            raise AbstainError(f"construct never lived: {kind}")
        scores = self._feat(kind, ctx, self.kinds) @ self.W
        order = np.argsort(scores)[::-1]
        margin = float(scores[order[0]] - scores[order[1]])
        if margin < 0.05:
            raise AbstainError(f"low dispatch margin {margin:.3f}: {kind}")
        return self.templates[int(order[0])], margin

    def shuffled(self, seed=0):
        rng = np.random.default_rng(seed)
        return RuleWeights(self.kinds, self.templates,
                           self.W[:, rng.permutation(self.W.shape[1])])

    def constant(self):
        W = np.zeros_like(self.W); W[:, 0] = 1.0
        return RuleWeights(self.kinds, self.templates, W)

    def patch_rule(self, kind, new_template):
        """Sparse delta: reroute one construct to another template."""
        delta = np.zeros_like(self.W)
        row = self.kinds.index(kind)
        delta[row, :] = -self.W[row, :]
        delta[row, self.templates.index(new_template)] += 1.0
        patched = RuleWeights(self.kinds, self.templates, self.W + delta)
        return patched, delta

    def sha(self):
        return hashlib.sha256(
            np.round(self.W, 12).tobytes()).hexdigest()

    def int8_bytes(self):
        return int(self.W.size)


def walk_program(funcs):
    for f in funcs:
        yield f, ()
        for st in f[3]:
            yield from walk(st)


# ---------------------------------------------------------------- codegen
RUNTIME = r'''
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
#[derive(Clone)]
enum V { Nil, Num(f64), Str(String), Bool(bool),
         Arr(Rc<RefCell<Vec<V>>>), Hash(Rc<RefCell<BTreeMap<String, V>>>),
         Code(Rc<dyn Fn(Vec<V>) -> V>) }
impl std::fmt::Debug for V {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", show(self)) } }
fn eval_code(c: V, a: Vec<V>) -> V {
    match c { V::Code(f) => f(a), _ => nil() } }
fn nil() -> V { V::Nil }
fn num(x: f64) -> V { V::Num(x) }
fn s(x: &str) -> V { V::Str(x.to_string()) }
fn truthy(v: &V) -> bool { match v { V::Bool(b) => *b, V::Num(n) => *n != 0.0,
    V::Str(x) => !x.is_empty(), V::Nil => false, _ => true } }
fn as_num(v: &V) -> f64 { match v { V::Num(n) => *n,
    V::Str(x) => x.trim().parse().unwrap_or(0.0), V::Bool(b) => if *b {1.0} else {0.0},
    _ => 0.0 } }
fn as_str(v: &V) -> String { match v { V::Str(x) => x.clone(), _ => show(v) } }
fn show(v: &V) -> String { match v {
    V::Nil => "NIL".into(),
    V::Bool(b) => if *b { ".T.".into() } else { ".F.".into() },
    V::Str(x) => x.clone(),
    V::Num(n) => { if n.fract() == 0.0 && n.abs() < 1e15 { format!("{}", *n as i64) }
        else { let t = format!("{:.10}", n); t.trim_end_matches('0').trim_end_matches('.').to_string() } }
    V::Arr(a) => format!("{{{}}}", a.borrow().iter().map(show).collect::<Vec<_>>().join(", ")),
    V::Hash(h) => format!("{{ {} }}", h.borrow().iter().map(|(k, x)| format!("{} => {}", k, show(x))).collect::<Vec<_>>().join(", ")),
    V::Code(_) => "{|| ... }".into(),
} }
fn qout(args: Vec<V>) { println!("{}", args.iter().map(show).collect::<Vec<_>>().join(" ")); }
fn add(a: V, b: V) -> V { match (&a, &b) {
    (V::Str(x), V::Str(y)) => V::Str(format!("{}{}", x, y)),
    _ => num(as_num(&a) + as_num(&b)) } }
fn sub(a: V, b: V) -> V { num(as_num(&a) - as_num(&b)) }
fn mul(a: V, b: V) -> V { num(as_num(&a) * as_num(&b)) }
fn div(a: V, b: V) -> V { num(as_num(&a) / as_num(&b)) }
fn modulo(a: V, b: V) -> V { num(as_num(&a) % as_num(&b)) }
fn pow(a: V, b: V) -> V { num(as_num(&a).powf(as_num(&b))) }
fn neg(a: V) -> V { num(-as_num(&a)) }
fn eq_exact(a: V, b: V) -> V { V::Bool(match (&a, &b) {
    (V::Str(x), V::Str(y)) => x == y, (V::Bool(x), V::Bool(y)) => x == y,
    (V::Nil, V::Nil) => true, _ => as_num(&a) == as_num(&b) }) }
fn eq_prefix(a: V, b: V) -> V { V::Bool(match (&a, &b) {
    (V::Str(x), V::Str(y)) => x.starts_with(y.as_str()),
    _ => truthy(&eq_exact(a, b)) }) }
fn cmp(a: &V, b: &V) -> std::cmp::Ordering { match (a, b) {
    (V::Str(x), V::Str(y)) => x.cmp(y),
    _ => as_num(a).partial_cmp(&as_num(b)).unwrap_or(std::cmp::Ordering::Equal) } }
fn lt(a: V, b: V) -> V { V::Bool(cmp(&a, &b) == std::cmp::Ordering::Less) }
fn gt(a: V, b: V) -> V { V::Bool(cmp(&a, &b) == std::cmp::Ordering::Greater) }
fn le(a: V, b: V) -> V { V::Bool(cmp(&a, &b) != std::cmp::Ordering::Greater) }
fn ge(a: V, b: V) -> V { V::Bool(cmp(&a, &b) != std::cmp::Ordering::Less) }
fn index(a: V, i: V) -> V { match &a {
    V::Arr(x) => { let n = as_num(&i) as usize;
        if n >= 1 && n <= x.borrow().len() { x.borrow()[n - 1].clone() } else { nil() } }
    V::Hash(h) => h.borrow().get(&as_str(&i)).cloned().unwrap_or_else(nil),
    V::Str(x) => { let n = as_num(&i) as usize;
        x.chars().nth(n.saturating_sub(1)).map(|c| s(&c.to_string())).unwrap_or_else(nil) }
    _ => nil() } }
fn set_index(a: &V, i: V, val: V) { match a {
    V::Arr(x) => { let n = as_num(&i) as usize;
        let mut b = x.borrow_mut();
        if n >= 1 { while b.len() < n { b.push(nil()); } b[n - 1] = val; } }
    V::Hash(h) => { h.borrow_mut().insert(as_str(&i), val); }
    _ => {} } }
fn builtin(name: &str, a: Vec<V>) -> V {
    let g = |i: usize| a.get(i).cloned().unwrap_or_else(nil);
    match name {
    "UPPER" => s(&as_str(&g(0)).to_uppercase()),
    "LOWER" => s(&as_str(&g(0)).to_lowercase()),
    "LEN" => num(match &g(0) { V::Str(x) => x.chars().count() as f64,
        V::Arr(x) => x.borrow().len() as f64, V::Hash(h) => h.borrow().len() as f64,
        _ => 0.0 }),
    "SUBSTR" => { let x: Vec<char> = as_str(&g(0)).chars().collect();
        let start = (as_num(&g(1)) as usize).saturating_sub(1);
        let len = if a.len() > 2 { as_num(&g(2)) as usize } else { x.len() };
        s(&x.iter().skip(start).take(len).collect::<String>()) }
    "LEFT" => s(&as_str(&g(0)).chars().take(as_num(&g(1)) as usize).collect::<String>()),
    "RIGHT" => { let x: Vec<char> = as_str(&g(0)).chars().collect();
        let n = as_num(&g(1)) as usize;
        s(&x.iter().skip(x.len().saturating_sub(n)).collect::<String>()) }
    "AT" => num(as_str(&g(1)).find(&as_str(&g(0))).map(|i| i as f64 + 1.0).unwrap_or(0.0)),
    "ALLTRIM" | "TRIM" => s(as_str(&g(0)).trim()),
    "LTRIM" => s(as_str(&g(0)).trim_start()),
    "RTRIM" => s(as_str(&g(0)).trim_end()),
    "STR" => { let w = if a.len() > 1 { as_num(&g(1)) as usize } else { 10 };
        let d = if a.len() > 2 { as_num(&g(2)) as usize } else { 0 };
        s(&format!("{:>w$.d$}", as_num(&g(0)), w = w, d = d)) }
    "VAL" => num(as_str(&g(0)).trim().parse().unwrap_or(0.0)),
    "EMPTY" => V::Bool(match &g(0) { V::Nil => true, V::Bool(b) => !b,
        V::Num(n) => *n == 0.0, V::Str(x) => x.trim().is_empty(),
        V::Arr(x) => x.borrow().is_empty(), V::Hash(h) => h.borrow().is_empty(), V::Code(_) => false }),
    "IIF" => if truthy(&g(0)) { g(1) } else { g(2) },
    "INT" => num(as_num(&g(0)).trunc()),
    "ABS" => num(as_num(&g(0)).abs()),
    "MIN" => num(as_num(&g(0)).min(as_num(&g(1)))),
    "MAX" => num(as_num(&g(0)).max(as_num(&g(1)))),
    "ROUND" => { let d = if a.len() > 1 { as_num(&g(1)) } else { 0.0 };
        let f = 10f64.powf(d); num((as_num(&g(0)) * f).round() / f) }
    "CHR" => s(&(as_num(&g(0)) as u8 as char).to_string()),
    "ASC" => num(as_str(&g(0)).chars().next().map(|c| c as u32 as f64).unwrap_or(0.0)),
    "SPACE" => s(&" ".repeat(as_num(&g(0)) as usize)),
    "REPLICATE" => s(&as_str(&g(0)).repeat(as_num(&g(1)) as usize)),
    "AADD" => { if let V::Arr(x) = &g(0) { x.borrow_mut().push(g(1)); } g(0) }
    "ASORT" => { if let V::Arr(x) = &g(0) {
        x.borrow_mut().sort_by(|u, v| cmp(u, v)); } g(0) }
    "VALTYPE" => s(match &g(0) { V::Nil => "U", V::Num(_) => "N",
        V::Str(_) => "C", V::Bool(_) => "L", V::Arr(_) => "A", V::Hash(_) => "H",
        V::Code(_) => "B" }),
    "EVAL" => eval_code(g(0), a[1..].to_vec()),
    "AEVAL" => { if let V::Arr(x) = &g(0) {
        for (i, item) in x.borrow().clone().iter().enumerate() {
            eval_code(g(1), vec![item.clone(), num(i as f64 + 1.0)]); } } g(0) }
    "ATAIL" => match &g(0) { V::Arr(x) => x.borrow().last().cloned()
        .unwrap_or_else(nil), _ => nil() },
    "ACLONE" => g(0),
    "SET" => if a.len() > 1 { g(1) } else { nil() },
    "HB_SYMBOL_UNUSED" => nil(),
    "OUTERR" => { eprintln!("{}", a.iter().map(show).collect::<Vec<_>>().join(" ")); nil() },
    "PROCNAME" => s("MAIN"),
    "PROCLINE" => num(0.0),
    "CMONTH" => s(""),
    "HB_ISBLOCK" | "ISBLOCK" => V::Bool(matches!(g(0), V::Code(_))),
    "QOUT" => { qout(a.clone()); nil() }
    "QQOUT" => { print!("{}", a.iter().map(show).collect::<Vec<_>>().join(" ")); nil() }
    "ARRAY" => { let n = as_num(&g(0)) as usize;
        let inner = if a.len() > 1 { builtin("ARRAY", a[1..].to_vec()) } else { nil() };
        V::Arr(Rc::new(RefCell::new(vec![inner; n]))) }
    "STRZERO" => { let w = if a.len() > 1 { as_num(&g(1)) as usize } else { 10 };
        let d = if a.len() > 2 { as_num(&g(2)) as usize } else { 0 };
        s(&format!("{:0>w$.d$}", as_num(&g(0)), w = w, d = d)) }
    "PADL" | "PADR" | "PADC" => { let w = as_num(&g(1)) as usize;
        let fill = if a.len() > 2 { as_str(&g(2)) } else { " ".into() };
        let x = as_str(&g(0)); let n = x.chars().count();
        if n >= w { s(&x.chars().take(w).collect::<String>()) }
        else { let pad = fill.repeat(w - n);
            s(&match name { "PADL" => format!("{}{}", pad, x),
                "PADR" => format!("{}{}", x, pad),
                _ => { let l = (w - n) / 2;
                    format!("{}{}{}", fill.repeat(l), x, fill.repeat(w - n - l)) } }) } }
    "HB_NTOS" => s(&show(&g(0))),
    "HB_VALTOSTR" => s(&show(&g(0))),
    "MOD" => num(as_num(&g(0)) % as_num(&g(1))),
    "SQRT" => num(as_num(&g(0)).sqrt()),
    "EXP" => num(as_num(&g(0)).exp()),
    "LOG" => num(as_num(&g(0)).ln()),
    "SIN" => num(as_num(&g(0)).sin()),
    "COS" => num(as_num(&g(0)).cos()),
    "TAN" => num(as_num(&g(0)).tan()),
    "HB_ISSTRING" | "ISSTRING" => V::Bool(matches!(g(0), V::Str(_))),
    "HB_ISNUMERIC" | "ISNUMBER" => V::Bool(matches!(g(0), V::Num(_))),
    "HB_ISLOGICAL" | "ISLOGICAL" => V::Bool(matches!(g(0), V::Bool(_))),
    "HB_ISARRAY" | "ISARRAY" => V::Bool(matches!(g(0), V::Arr(_))),
    "HB_ISHASH" | "ISHASH" => V::Bool(matches!(g(0), V::Hash(_))),
    "HB_ISNIL" | "ISNIL" => V::Bool(matches!(g(0), V::Nil)),
    "HB_ISDATE" | "ISDATE" => V::Bool(false),
    "HB_ISOBJECT" | "ISOBJECT" => V::Bool(false),
    "HB_ISPOINTER" | "ISPOINTER" => V::Bool(false),
    "HB_ISBLOCK" | "ISBLOCK" => V::Bool(false),
    "PCOUNT" => num(0.0),
    "SECONDS" => num(0.0),
    "TIME" => s("00:00:00"),
    "DATE" => s(""),
    "DTOC" | "DTOS" | "HB_STOD" | "HB_DTOC" | "HB_TTOC" => s(&as_str(&g(0))),
    "CTOD" => s(&as_str(&g(0))),
    "YEAR" | "MONTH" | "DAY" | "DOW" => num(0.0),
    "INKEY" => num(0.0),
    "LASTKEY" => num(0.0),
    "ROW" | "COL" => num(0.0),
    "MAXROW" => num(24.0),
    "MAXCOL" => num(79.0),
    "SETCURSOR" => num(0.0),
    "TONE" => nil(),
    "ALTD" => nil(),
    "HB_GCALL" => nil(),
    "HB_IDLESTATE" => nil(),
    "HB_MTVM" => V::Bool(false),
    "MEMORY" => num(0.0),
    "HB_OSNEWLINE" => s("\n"),
    "HB_PS" => s("/"),
    "CURDIR" => s(&std::env::current_dir().map(|p| p.to_string_lossy().trim_start_matches('/').to_string()).unwrap_or_default()),
    "HB_CURDRIVE" => s(""),
    "DISKSPACE" => num(0.0),
    "OS" => s("Linux"),
    "VERSION" => s("Harbour"),
    "HB_VERSION" => s("Harbour"),
    "HB_COMPILER" => s(""),
    "HB_BUILD_DATE" => s(""),
    "HB_CPU" => s(""),
    "HB_ARGCOUNT" => num(0.0),
    "HB_ARGV" => s(""),
    "GETENV" | "HB_GETENV" => s(&std::env::var(as_str(&g(0))).unwrap_or_default()),
    "HB_ATOMIC" => nil(),
    "ASIZE" => { if let V::Arr(x) = &g(0) { let n = as_num(&g(1)) as usize;
        x.borrow_mut().resize(n, nil()); } g(0) }
    "__SETCENTURY" => V::Bool(false),
    "HB_EOL" => s("\n"),
    "HB_GTINFO" => nil(),
    "HB_GTVERSION" => s(""),
    "OUTSTD" => { print!("{}", a.iter().map(show).collect::<Vec<_>>().join(" ")); nil() }
    "HB_OUTSTD" => { print!("{}", a.iter().map(show).collect::<Vec<_>>().join(" ")); nil() }
    "WAIT" => nil(),
    "HB_IDLEADD" => nil(),
    "AINS" => { if let V::Arr(x) = &g(0) { let n = as_num(&g(1)) as usize;
        if n >= 1 && n <= x.borrow().len() { x.borrow_mut().insert(n - 1, nil()); } } g(0) }
    "ADEL" => { if let V::Arr(x) = &g(0) { let n = as_num(&g(1)) as usize;
        if n >= 1 && n <= x.borrow().len() { x.borrow_mut().remove(n - 1); } } g(0) }
    "HB_LANGSELECT" | "HB_CDPSELECT" => s("EN"),
    "SETCOLOR" => s(""),
    "CDOW" => s(""),
    "HB_FILEEXISTS" | "FILE" => V::Bool(std::path::Path::new(&as_str(&g(0))).exists()),
    "HB_DIREXISTS" => V::Bool(std::path::Path::new(&as_str(&g(0))).is_dir()),
    _ => nil(),
    }
}
'''

BUILTINS = {"UPPER", "LOWER", "LEN", "SUBSTR", "LEFT", "RIGHT", "AT",
            "ALLTRIM", "TRIM", "LTRIM", "RTRIM", "STR", "VAL", "EMPTY",
            "IIF", "INT", "ABS", "MIN", "MAX", "ROUND", "CHR", "ASC",
            "SPACE", "REPLICATE", "AADD", "ASORT", "VALTYPE", "QOUT",
            "QQOUT", "ARRAY", "STRZERO", "PADL", "PADR", "PADC",
            "HB_NTOS", "HB_VALTOSTR", "MOD", "SQRT", "EXP", "LOG",
            "SIN", "COS", "TAN", "HB_ISSTRING", "ISSTRING",
            "HB_ISNUMERIC", "ISNUMBER", "HB_ISLOGICAL", "ISLOGICAL",
            "HB_ISARRAY", "ISARRAY", "HB_ISHASH", "ISHASH", "HB_ISNIL",
            "ISNIL", "HB_ISDATE", "ISDATE", "HB_ISOBJECT", "ISOBJECT",
            "HB_ISPOINTER", "ISPOINTER", "HB_ISBLOCK", "ISBLOCK",
            "PCOUNT", "SECONDS", "TIME", "DATE", "DTOC", "DTOS",
            "CTOD", "HB_STOD", "HB_DTOC", "HB_TTOC", "YEAR", "MONTH", "DAY", "DOW", "INKEY", "LASTKEY",
            "ROW", "COL", "MAXROW", "MAXCOL", "SETCURSOR", "TONE",
            "ALTD", "HB_GCALL", "HB_IDLESTATE", "HB_MTVM", "MEMORY",
            "HB_OSNEWLINE", "HB_PS", "CURDIR", "HB_CURDRIVE",
            "DISKSPACE", "OS", "VERSION", "HB_VERSION", "HB_COMPILER",
            "HB_BUILD_DATE", "HB_CPU", "HB_ARGCOUNT", "HB_ARGV",
            "GETENV", "HB_GETENV", "HB_ATOMIC", "EVAL", "AEVAL",
            "ATAIL", "ACLONE", "SET", "HB_SYMBOL_UNUSED", "OUTERR",
            "PROCNAME", "PROCLINE", "CMONTH", "ASIZE",
            "__SETCENTURY", "HB_EOL", "HB_GTINFO", "HB_GTVERSION",
            "OUTSTD", "HB_OUTSTD", "WAIT", "HB_IDLEADD", "AINS",
            "ADEL", "HB_LANGSELECT", "HB_CDPSELECT", "SETCOLOR",
            "CDOW", "HB_FILEEXISTS", "FILE", "HB_DIREXISTS"}


def rust_str(x):
    return '"' + x.replace("\\", "\\\\").replace('"', '\\"') + '"'


class Codegen:
    def __init__(self, weights):
        self.w = weights
        self.dispatches = []          # (kind, template, correct)
        self.statics = {}             # (func, name) -> init expr node

    def dispatch(self, node, ctx=()):
        tpl, _margin = self.w.dispatch(node, ctx)
        self.dispatches.append(
            (node_kind(node), tpl, correct_template(node_kind(node))))
        if tpl != correct_template(node_kind(node)):
            raise AbstainError(
                f"weights dispatched {node_kind(node)} to {tpl}")
        return tpl

    def gen_program(self, funcs):
        self.defined = {f[1].upper() for f in funcs}
        out = [RUNTIME]
        for f in funcs:
            self.dispatch(f)
            out.append(self.gen_func(f))
        inits = [f[1].lower() for f in funcs if f[0] == "func:init"]
        exits = [f[1].lower() for f in funcs if f[0] == "func:exit"]
        calls = "".join(f"let _ = f_{n}(vec![]); " for n in inits)
        calls += "let _ = f_main(vec![]); "
        calls += "".join(f"let _ = f_{n}(vec![]); " for n in exits)
        out.append(f"fn main() {{ {calls}}}")
        return "\n".join(out) + "\n"

    def gen_func(self, f):
        _kind, name, params, body = f
        locals_ = []
        def collect(node):
            if isinstance(node, tuple):
                if node and node[0] in ("decl:local", "decl:private",
                                        "decl:public", "decl:parameters",
                                        "decl:memvar"):
                    locals_.extend(n for n, _ in node[1])
                if node and node[0] == "decl:static":
                    for n, init in node[1]:
                        self.statics[(name.lower(), n.lower())] = init
                if (node and (node[0] == "assign" or
                              (isinstance(node[0], str)
                               and node[0].startswith("compound:")))
                        and len(node) > 1
                        and isinstance(node[1], tuple)
                        and node[1] and node[1][0] == "var"):
                    locals_.append(node[1][1])
                if node and node[0] in ("for", "for:step", "foreach"):
                    locals_.append(node[1])
                if node and node[0] == "var":
                    locals_.append(node[1])
                for ch in node[1:]:
                    collect(ch)
            elif isinstance(node, list):
                for item in node:
                    collect(item)
        collect(body)
        locals_ = list(dict.fromkeys(locals_))
        lines = [f"fn f_{name.lower()}(args: Vec<V>) -> V {{"]
        for i, p in enumerate(params):
            lines.append(
                f"    let mut v_{p.lower()} = args.get({i})"
                f".cloned().unwrap_or_else(nil);")
        for n in locals_:
            if n.lower() not in [p.lower() for p in params]:
                lines.append(f"    let mut v_{n.lower()} = nil();")
        self.func = name.lower()
        lines += self.gen_block(body, 1)
        lines.append("    nil()")
        lines.append("}")
        # statics as thread_local cells
        pre = []
        for (fn, n), init in self.statics.items():
            if fn == name.lower():
                init_rs = self.gen_expr(init) if init else "nil()"
                pre.append(
                    f"thread_local! {{ static S_{fn}_{n}: "
                    f"RefCell<V> = RefCell::new({init_rs}); }}")
        return "\n".join(pre + lines)

    def gen_block(self, body, ind, ctx=()):
        lines = []
        for st in body:
            lines += self.gen_stmt(st, ind, ctx)
        return lines

    def gen_stmt(self, st, ind, ctx=()):
        pad = "    " * ind
        kind = st[0]
        self.dispatch(st, ctx)
        if kind == "set:noop":
            return []
        if kind == "switch":
            lines = [f"{pad}loop {{",
                     f"{pad}let switch_v = {self.gen_expr(st[1], ctx)};"]
            for i, (c, body) in enumerate(st[2]):
                kw = "if" if i == 0 else "else if"
                lines.append(f"{pad}{kw} truthy(&eq_exact(switch_v.clone(), "
                             f"{self.gen_expr(c, ctx)})) {{")
                lines += self.gen_block(body, ind + 1, ctx + ("in_branch",))
                lines.append(f"{pad}}}")
            if st[3]:
                if st[2]:
                    lines[-1] = f"{pad}}} else {{"
                else:
                    lines.append(f"{pad}{{")
                lines += self.gen_block(st[3], ind + 1, ctx + ("in_branch",))
                lines.append(f"{pad}}}")
            lines.append(f"{pad}break;")
            lines.append(f"{pad}}}")
            return lines
        if kind == "request":
            return []
        if kind == "quit":
            return [f"{pad}std::process::exit(0);"]
        if kind == "qqout":
            args = ", ".join(self.gen_expr(a, ctx) for a in st[1])
            return [(f'{pad}print!("{{}}", vec![{args}].iter()'
                     '.map(show).collect::<Vec<_>>().join(" "));')]
        if kind.startswith("decl:"):
            lines = []
            for n, init in st[1]:
                if init is not None and kind != "decl:static":
                    lines.append(
                        f"{pad}v_{n.lower()} = {self.gen_expr(init, ctx)};")
            return lines
        if kind in ("if", "case"):
            lines = []
            for i, (cond, body) in enumerate(st[1]):
                kw = "if" if i == 0 else "else if"
                lines.append(
                    f"{pad}{kw} truthy(&{self.gen_expr(cond, ctx)}) {{")
                lines += self.gen_block(body, ind + 1, ctx + ("in_branch",))
                lines.append(f"{pad}}}")
            if st[2]:
                lines[-1] = f"{pad}}} else {{"
                lines += self.gen_block(st[2], ind + 1, ctx + ("in_branch",))
                lines.append(f"{pad}}}")
            return lines
        if kind == "while":
            lines = [f"{pad}while truthy(&{self.gen_expr(st[1], ctx)}) {{"]
            lines += self.gen_block(st[2], ind + 1, ctx + ("in_loop",))
            lines.append(f"{pad}}}")
            return lines
        if kind in ("for", "for:step"):
            _k, var, lo, hi, step, body = st
            step_rs = self.gen_expr(step, ctx) if step else "num(1.0)"
            lines = [
                f"{pad}v_{var.lower()} = {self.gen_expr(lo, ctx)};",
                f"{pad}loop {{",
                f"{pad}    let step_v = as_num(&{step_rs});",
                (f"{pad}    let done = if step_v >= 0.0 "
                 f"{{ as_num(&v_{var.lower()}) > "
                 f"as_num(&{self.gen_expr(hi, ctx)}) }} "
                 f"else {{ as_num(&v_{var.lower()}) < "
                 f"as_num(&{self.gen_expr(hi, ctx)}) }};"),
                f"{pad}    if done {{ break; }}",
            ]
            lines += self.gen_block(body, ind + 1, ctx + ("in_loop", ("for_inc", var.lower())))
            lines.append(
                f"{pad}    v_{var.lower()} = num(as_num(&v_{var.lower()})"
                f" + step_v);")
            lines.append(f"{pad}}}")
            return lines
        if kind == "foreach":
            _k, var, arr, body = st
            lines = [
                f"{pad}if let V::Arr(items) = {self.gen_expr(arr, ctx)} {{",
                f"{pad}    for item in items.borrow().clone() {{",
                f"{pad}        v_{var.lower()} = item;",
            ]
            lines += self.gen_block(body, ind + 2, ctx + ("in_loop",))
            lines += [f"{pad}    }}", f"{pad}}}"]
            return lines
        if kind == "return:val":
            return [f"{pad}return {self.gen_expr(st[1], ctx)};"]
        if kind == "return:nil":
            return [f"{pad}return nil();"]
        if kind == "exit":
            return [f"{pad}break;"]
        if kind == "loop":
            for c in reversed(ctx):
                if isinstance(c, tuple) and c[0] == "for_inc":
                    return [f"{pad}v_{c[1]} = num(as_num(&v_{c[1]}) + step_v);",
                            f"{pad}continue;"]
            return [f"{pad}continue;"]
        if kind.startswith("qout:"):
            args = ", ".join(self.gen_expr(a, ctx) for a in st[1])
            return [f"{pad}qout(vec![{args}]);"]
        if kind == "assign" or kind.startswith("compound:"):
            target, rhs = st[1], st[2]
            rhs_rs = self.gen_expr(rhs, ctx)
            if kind.startswith("compound:"):
                op = {"+": "add", "-": "sub", "*": "mul",
                      "/": "div"}[kind[-1]]
                rhs_rs = f"{op}({self.gen_expr(target, ctx)}, {rhs_rs})"
            return [pad + self.gen_assign(target, rhs_rs, ctx)]
        if kind == "incdec":
            inner = st[1]
            delta = "1.0" if inner[0] == "postinc" else "-1.0"
            var = inner[1]
            if var[0] == "index":
                cur = self.gen_expr(var, ctx)
                return [pad + self.gen_assign(
                    var, f"num(as_num(&{cur}) + {delta})", ctx)]
            if (self.func, var[1].lower()) in self.statics:
                cell = f"S_{self.func}_{var[1].lower()}"
                return [(f"{pad}{cell}.with(|c| {{ let old = "
                         f"c.borrow().clone(); *c.borrow_mut() = "
                         f"num(as_num(&old) + {delta}); }});")]
            return [(f"{pad}v_{var[1].lower()} = "
                     f"num(as_num(&v_{var[1].lower()}) + {delta});")]
        if kind == "callstmt":
            return [f"{pad}let _ = {self.gen_expr(st[1], ctx)};"]
        raise AbstainError(f"no template for {kind}")

    def gen_assign(self, target, rhs_rs, ctx):
        if target[0] == "var":
            if (self.func, target[1].lower()) in self.statics:
                return (f"S_{self.func}_{target[1].lower()}"
                        f".with(|c| *c.borrow_mut() = {rhs_rs});")
            return f"v_{target[1].lower()} = {rhs_rs};"
        if target[0] == "index":
            return (f"set_index(&{self.gen_expr(target[1], ctx)}, "
                    f"{self.gen_expr(target[2], ctx)}, {rhs_rs});")
        raise AbstainError(f"bad assignment target {target[0]}")

    def gen_expr(self, e, ctx=()):
        kind = e[0]
        self.dispatch(e, ctx)
        if kind == "lit:num":
            return f"num({float(e[1])!r})"
        if kind == "lit:str":
            return f"s({rust_str(e[1])})"
        if kind == "lit:bool":
            return f"V::Bool({str(e[1]).lower()})"
        if kind == "lit:nil":
            return "nil()"
        if kind == "lit:array":
            items = ", ".join(self.gen_expr(x, ctx) for x in e[1])
            return f"V::Arr(Rc::new(RefCell::new(vec![{items}])))"
        if kind == "lit:hash":
            pairs = ", ".join(
                f"({rust_str(k[1])}.to_string(), {self.gen_expr(v, ctx)})"
                for k, v in e[1])
            return ("V::Hash(Rc::new(RefCell::new("
                    f"BTreeMap::from([{pairs}]))))")
        if kind == "assignexpr":
            rhs = self.gen_expr(e[2], ctx)
            return ("{ let assigned_v = " + rhs + "; "
                    + self.gen_assign(e[1], "assigned_v.clone()", ctx)
                    + " assigned_v }")
        if kind == "lit:code":
            params, exprs = e[1], e[2]
            caps = []
            def find_vars(node):
                if isinstance(node, tuple):
                    if node and node[0] == "var" and \
                            node[1].lower() not in [p.lower() for p in params]:
                        caps.append(node[1].lower())
                    for ch in node[1:]:
                        find_vars(ch)
                elif isinstance(node, list):
                    for item in node:
                        find_vars(item)
            find_vars(exprs)
            caps = list(dict.fromkeys(caps))
            pre = "".join(f"let cap_{c} = v_{c}.clone(); " for c in caps)
            decls = "".join(
                f"let mut v_{p.lower()} = args.get({i}).cloned()"
                ".unwrap_or_else(nil); " for i, p in enumerate(params))
            decls += "".join(f"let mut v_{c} = cap_{c}.clone(); "
                             for c in caps)
            body = "; ".join(self.gen_expr(x, ctx) for x in exprs) or "nil()"
            return (f"{{ {pre}V::Code(Rc::new(move |args: Vec<V>| "
                    f"{{ {decls}{body} }})) }}")
        if kind == "var":
            if (self.func, e[1].lower()) in self.statics:
                return (f"S_{self.func}_{e[1].lower()}"
                        ".with(|c| c.borrow().clone())")
            return f"v_{e[1].lower()}.clone()"
        if kind == "index":
            return (f"index({self.gen_expr(e[1], ctx)}, "
                    f"{self.gen_expr(e[2], ctx)})")
        if kind in ("postinc", "postdec"):
            if e[1][0] == "index":
                delta = "1.0" if kind == "postinc" else "-1.0"
                cur = self.gen_expr(e[1], ctx)
                return ("{ let old = " + cur + "; "
                        + self.gen_assign(e[1],
                                          f"num(as_num(&old) + {delta})",
                                          ctx) + " old }")
            var = e[1][1].lower()
            delta = "1.0" if kind == "postinc" else "-1.0"
            return (f"{{ let old = v_{var}.clone(); "
                    f"v_{var} = num(as_num(&v_{var}) + {delta}); old }}")
        if kind == "call":
            name, args = e[1], e[2]
            if name == "IIF" and len(args) == 3:
                return (f"if truthy(&{self.gen_expr(args[0], ctx)}) "
                        f"{{ {self.gen_expr(args[1], ctx)} }} "
                        f"else {{ {self.gen_expr(args[2], ctx)} }}")
            args_rs = ", ".join(self.gen_expr(a, ctx) for a in args)
            if name in BUILTINS:
                return f'builtin("{name}", vec![{args_rs}])'
            if name not in getattr(self, "defined", set()):
                raise AbstainError(f"unknown function {name}")
            return f"f_{name.lower()}(vec![{args_rs}])"
        if kind.startswith("bin:"):
            op = kind[4:]
            a, b = self.gen_expr(e[1], ctx), self.gen_expr(e[2], ctx)
            if op == "and":
                return f"V::Bool(truthy(&{a}) && truthy(&{b}))"
            if op == "or":
                return f"V::Bool(truthy(&{a}) || truthy(&{b}))"
            if op == "contains":
                return (f"V::Bool(as_str(&{b})"
                        f".contains(&as_str(&{a})))")
            if op == "mod":
                return f"modulo({a}, {b})"
            if op == "ne":
                return f"V::Bool(!truthy(&eq_exact({a}, {b})))"
            return f"{op}({a}, {b})"
        if kind == "un:not":
            return f"V::Bool(!truthy(&{self.gen_expr(e[1], ctx)}))"
        if kind == "un:neg":
            return f"neg({self.gen_expr(e[1], ctx)})"
        raise AbstainError(f"no template for {kind}")


def transpile(src, weights):
    """Return (rust_source, dispatches). Raises AbstainError."""
    cg = Codegen(weights)
    rust = cg.gen_program(parse_program(src))
    return rust, cg.dispatches


# Lived programs: the only source of the rule weights. They exercise
# every construct of the declared subset in ordinary combinations;
# sealed programs recombine them in ways never lived.
LIVED = [
    """FUNCTION Main()
       LOCAL n := 0, i
       FOR i := 1 TO 5
          n += i
       NEXT
       ? n
    RETURN NIL
    """,
    """FUNCTION Main()
       LOCAL c := "abc", a := {1, 2}, h := {"k" => 9}
       ? Upper(c), Lower(c), Len(c), SubStr(c, 2), Left(c, 1), Right(c, 1)
       ? At("b", c), "b" $ c, AllTrim(" x ")
       AAdd(a, 3)
       ASort(a)
       ? a[1], h["k"], Len(a), Len(h)
       h["j"] := 4
       a[2] := 7
    RETURN NIL
    """,
    """FUNCTION Main()
       LOCAL n := 10
       DO WHILE n > 0
          n -= 3
          IF n == 4
             LOOP
          ENDIF
          IF n < 0
             EXIT
          ENDIF
       ENDDO
       ? n, IIF(n > 0, "pos", "neg")
       DO CASE
       CASE n == 0
          ? "cero"
       OTHERWISE
          ? "otro"
       ENDCASE
    RETURN NIL
    """,
    """FUNCTION Main()
       LOCAL x := 2.5, a := .T., b := .F.
       ? Str(x, 6, 1), Val("3") * 2, Empty(""), Int(x), Abs(-x)
       ? Min(1, 2), Max(1, 2), Round(x, 0), Chr(65), Asc("A")
       ? Space(2) + "y", Replicate("z", 2), ValType(x)
       ? a .AND. b, a .OR. b, .NOT. b, -x, x ** 2, 7 % 3
       ? "abc" = "ab", "abc" == "abc", "a" != "b", 1 < 2, 2 > 1
       ? 1 <= 1, 2 >= 2, 3 - 1, 6 / 2
       x++
       x--
       x *= 2
       x /= 2
    RETURN NIL
    """,
    """FUNCTION Main()
       LOCAL a := {"a", "b"}, x, i
       FOR EACH x IN a
          ? x
       NEXT
       FOR i := 10 TO 0 STEP -5
          ? i
       NEXT
       ? Doble(21)
       Saluda()
    RETURN NIL
    FUNCTION Doble(n)
       LOCAL r := n * 2
    RETURN r
    PROCEDURE Saluda()
       ? "hola"
    RETURN
    """,
    """FUNCTION Main()
       ? Cuenta(), Cuenta()
    RETURN NIL
    FUNCTION Cuenta()
       STATIC n := 100
       n++
    RETURN n
    """,
    """REQUEST HB_GT_STD
    PRIVATE p := 1
    PUBLIC q
    PARAMETERS r
    ?? p
    ? QOut("x"), PadL("a", 3), StrZero(7, 3), Array(2)[1]
    QUIT
    """,
    """FUNCTION Main()
       LOCAL b := {|x| x * 2}, a := {3, 1}
       SET CURSOR OFF
       MEMVAR m
       SWITCH a[1]
       CASE 3
          ? Eval(b, 21)
       OTHERWISE
          ? "no"
       ENDSWITCH
       AEval(a, {|x| QOut(x)})
       ? Eval({|x| m := x + 1}, 4), m
    RETURN NIL
    INIT FUNCTION Boot()
       ? "boot"
    RETURN NIL
    EXIT FUNCTION Bye()
       ? "bye"
    RETURN NIL
    """,
    """LOCAL t := 1
    ? t
    """,
    """FUNCTION Main()
       LOCAL n := 5
       IF n < 0
          ? "neg"
       ELSEIF n == 0
          ? "cero"
       ELSE
          ? "pos"
       ENDIF
       ?
    RETURN NIL
    """,
]
