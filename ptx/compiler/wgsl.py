"""WGSL front end: tokens and syntax tree for the subset the range uses.

The PTX back end lives in ptxgen.py. Nodes are plain tuples, (kind, ...),
so the back end can dispatch on node[0].
"""
import re

TOKEN = re.compile(
    r"\s+|//[^\n]*|/\*.*?\*/"
    r"|(?P<num>0[xX][0-9a-fA-F]+[iu]?|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[iufh]?)"
    r"|(?P<id>[A-Za-z_]\w*)"
    r"|(?P<op>->|\+\+|--|&&|\|\||<<=|>>=|<=|>=|==|!=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|[-+*/%&|^!~<>=(){}\[\];:,.@])",
    re.S,
)

GENERIC = {
    "vec2", "vec3", "vec4", "array", "ptr", "atomic", "bitcast", "var", "texture_2d",
    "texture_storage_2d", "mat2x2", "mat3x3", "mat4x4", "mat3x4", "mat4x3",
}


def tokenize(text):
    out, at = [], 0
    while at < len(text):
        m = TOKEN.match(text, at)
        if not m:
            raise SyntaxError("bad token at " + repr(text[at:at + 40]))
        kind = m.lastgroup
        if kind:
            out.append((kind, m.group(), text.count("\n", 0, at) + 1 if False else at))
        at = m.end()
    out.append(("eof", "", at))
    return out


# Alias -> (constructor, element)
ALIAS = {}
for _n in (2, 3, 4):
    for _s, _t in (("f", "f32"), ("i", "i32"), ("u", "u32"), ("b", "bool")):
        ALIAS[f"vec{_n}{_s}"] = ("vec", _n, _t)
for _c in (2, 3, 4):
    for _r in (2, 3, 4):
        ALIAS[f"mat{_c}x{_r}f"] = ("mat", _c, _r)

BINARY = [
    ["||"], ["&&"], ["|"], ["^"], ["&"], ["==", "!="], ["<", ">", "<=", ">="],
    ["<<", ">>"], ["+", "-"], ["*", "/", "%"],
]


class Parser:
    def __init__(self, text):
        self.text = text
        self.t = tokenize(text)
        self.i = 0

    def peek(self, k=0):
        return self.t[self.i + k][1]

    def kind(self, k=0):
        return self.t[self.i + k][0]

    def next(self):
        tok = self.t[self.i]
        self.i += 1
        return tok[1]

    def accept(self, s):
        if self.peek() == s and self.kind() != "eof":
            self.i += 1
            return True
        return False

    def expect(self, s):
        if self.peek() != s:
            at = self.t[self.i][2]
            line = self.text.count("\n", 0, at) + 1
            raise SyntaxError(f"line {line}: expected {s!r}, got {self.peek()!r} near {self.text[at-60:at+40]!r}")
        self.i += 1

    def close_angle(self):
        """Consume one '>' even if the lexer joined it with the next one."""
        tok = self.t[self.i]
        if tok[1] == ">":
            self.i += 1
        elif tok[1] in (">>", ">=", ">>="):
            self.t[self.i] = ("op", tok[1][1:], tok[2] + 1)
        else:
            self.expect(">")

    # -- types -----------------------------------------------------------
    def type(self):
        name = self.next()
        if name in ALIAS:
            return ALIAS[name]
        if name in ("vec2", "vec3", "vec4"):
            self.expect("<")
            el = self.type()
            self.close_angle()
            return ("vec", int(name[3]), el)
        if name.startswith("mat") and self.peek() == "<":
            self.expect("<")
            self.type()
            self.close_angle()
            return ("mat", int(name[3]), int(name[5]))
        if name == "array":
            if self.peek() != "<":
                return ("array", None, None)
            self.expect("<")
            el = self.type()
            count = None
            if self.accept(","):
                if self.peek() not in (">", ">>"):
                    count = self.binary(8)
            self.close_angle()
            return ("array", el, count)
        if name == "ptr":
            self.expect("<")
            space = self.next()
            self.expect(",")
            el = self.type()
            if self.accept(","):
                self.next()
            self.close_angle()
            return ("ptr", space, el)
        if name == "atomic":
            self.expect("<")
            el = self.type()
            self.close_angle()
            return ("atomic", el)
        if name in ("texture_2d", "texture_storage_2d"):
            self.expect("<")
            args = [self.next()]
            while self.accept(","):
                args.append(self.next())
            self.close_angle()
            return (name, *args)
        if name in ("f32", "i32", "u32", "bool", "sampler", "sampler_comparison", "texture_depth_2d"):
            return name
        return ("named", name)

    def attributes(self):
        out = {}
        while self.accept("@"):
            name = self.next()
            args = []
            if self.accept("("):
                while not self.accept(")"):
                    args.append(self.expr())
                    self.accept(",")
            out[name] = args
        return out

    # -- module ----------------------------------------------------------
    def module(self):
        decls = []
        while self.kind() != "eof":
            if self.accept(";"):
                continue
            at = self.attributes()
            word = self.next()
            if word == "struct":
                name = self.next()
                self.expect("{")
                fields = []
                while not self.accept("}"):
                    fa = self.attributes()
                    fname = self.next()
                    self.expect(":")
                    fields.append((fname, self.type(), fa))
                    self.accept(",")
                self.accept(";")
                decls.append(("struct", name, fields))
            elif word in ("const", "override", "let"):
                name = self.next()
                t = self.type() if self.accept(":") else None
                init = self.expr() if self.accept("=") else None
                self.expect(";")
                decls.append((word, name, t, init))
            elif word == "var":
                space = access = None
                if self.accept("<"):
                    space = self.next()
                    if self.accept(","):
                        access = self.next()
                    self.close_angle()
                name = self.next()
                self.expect(":")
                t = self.type()
                self.expect(";")
                decls.append(("global", name, t, space, access, at))
            elif word == "fn":
                name = self.next()
                self.expect("(")
                params = []
                while not self.accept(")"):
                    pa = self.attributes()
                    pname = self.next()
                    self.expect(":")
                    params.append((pname, self.type(), pa))
                    self.accept(",")
                ret = None
                if self.accept("->"):
                    self.attributes()
                    ret = self.type()
                decls.append(("fn", name, params, ret, self.block(), at))
            else:
                raise SyntaxError("unexpected " + word)
        return decls

    # -- statements ------------------------------------------------------
    def block(self):
        self.expect("{")
        out = []
        while not self.accept("}"):
            s = self.statement()
            if s:
                out.append(s)
        return out

    def simple(self):
        """Assignment, increment, declaration or call, without the semicolon."""
        w = self.peek()
        if w in ("let", "const", "var"):
            self.next()
            if w == "var" and self.accept("<"):
                self.next()
                self.close_angle()
            name = self.next()
            t = self.type() if self.accept(":") else None
            init = self.expr() if self.accept("=") else None
            return (w, name, t, init)
        target = self.unary()
        op = self.peek()
        if op in ("++", "--"):
            self.next()
            return ("assign", op[0], target, ("num", "1"))
        if op == "=":
            self.next()
            return ("assign", None, target, self.expr())
        if op.endswith("=") and op not in ("==", "!=", "<=", ">="):
            self.next()
            return ("assign", op[:-1], target, self.expr())
        return ("expr", target)

    def statement(self):
        w = self.peek()
        if self.accept(";"):
            return None
        if w == "{":
            return ("block", self.block())
        if w == "if":
            self.next()
            cond = self.expr()
            then = self.block()
            other = None
            if self.accept("else"):
                other = [self.statement()] if self.peek() == "if" else self.block()
            return ("if", cond, then, other)
        if w == "for":
            self.next()
            self.expect("(")
            init = None if self.peek() == ";" else self.simple()
            self.expect(";")
            cond = None if self.peek() == ";" else self.expr()
            self.expect(";")
            step = None if self.peek() == ")" else self.simple()
            self.expect(")")
            return ("for", init, cond, step, self.block())
        if w == "while":
            self.next()
            cond = self.expr()
            return ("for", None, cond, None, self.block())
        if w == "loop":
            self.next()
            return ("for", None, None, None, self.block())
        if w == "return":
            self.next()
            e = None if self.peek() == ";" else self.expr()
            self.expect(";")
            return ("return", e)
        if w in ("break", "continue", "discard"):
            self.next()
            self.expect(";")
            return (w,)
        s = self.simple()
        self.expect(";")
        return s

    # -- expressions -----------------------------------------------------
    def expr(self):
        return self.binary(0)

    def binary(self, level):
        if level == len(BINARY):
            return self.unary()
        a = self.binary(level + 1)
        while self.kind() == "op" and self.peek() in BINARY[level]:
            op = self.next()
            a = ("bin", op, a, self.binary(level + 1))
        return a

    def unary(self):
        w = self.peek()
        if self.kind() == "op" and w in ("-", "!", "~", "&", "*"):
            self.next()
            return ("un", w, self.unary())
        return self.postfix(self.primary())

    def args(self):
        self.expect("(")
        out = []
        while not self.accept(")"):
            out.append(self.expr())
            self.accept(",")
        return out

    def primary(self):
        kind, w = self.kind(), self.peek()
        if kind == "num":
            self.next()
            return ("num", w)
        if w == "(":
            self.next()
            e = self.expr()
            self.expect(")")
            return e
        if w in ("true", "false"):
            self.next()
            return ("bool", w == "true")
        if kind != "id":
            self.expect("expression")
        if w == "bitcast":
            self.next()
            self.expect("<")
            t = self.type()
            self.close_angle()
            return ("bitcast", t, self.args()[0])
        generic = w in GENERIC and self.peek(1) == "<"
        if generic or w in ALIAS or (w in ("f32", "i32", "u32", "bool", "array") and self.peek(1) == "("):
            return ("make", self.type(), self.args())
        self.next()
        if self.peek() == "(":
            return ("call", w, self.args())
        return ("id", w)

    def postfix(self, e):
        while True:
            if self.accept("["):
                i = self.expr()
                self.expect("]")
                e = ("index", e, i)
            elif self.peek() == "." and self.kind(1) == "id":
                self.next()
                e = ("field", e, self.next())
            else:
                return e


def parse(text):
    return Parser(text).module()
