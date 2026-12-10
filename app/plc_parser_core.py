"""Reusable parser core extracted from the project PLC Parser V2 notebook.

The source of truth remains notebooks/PLC_Parser_V2.ipynb; this module exposes its
lexer, Structured Text AST parser, V2 enrichment and fragment parsing to the demo.
"""
import re, json, hashlib, math
from pathlib import Path
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

# --- Parser notebook cell 6 ---
TOKEN_RE = re.compile('\n (?P<WS>[ \\t\\r\\f\\v]+)\n|(?P<NL>\\n)\n|(?P<LCOMMENT>//[^\\n]*)\n|(?P<BCOMMENT>/\\*.*?\\*/)\n|(?P<PCOMMENT>\\(\\*)\n|(?P<PRAGMA>\\{[^}]*\\})\n|(?P<STRING>\'(?:\\$.|[^\'$\\n])*\'|"(?:\\$.|[^"$\\n])*")\n|(?P<TLIT>[^\\W\\d]\\w*\\#(?:\'(?:\\$.|[^\'$\\n])*\'|"(?:\\$.|[^"$\\n])*")|[^\\W\\d]\\w*\\#[-+]?[\\w.\\#]+(?:[-:](?=\\d)[\\w.\\#]+)*)\n|(?P<BASENUM>\\d[\\d_]*\\#[0-9A-Za-z_]+)\n|(?P<NUM>\\d[\\d_]*(?:\\.\\d[\\d_]*)?(?:[eE][-+]?\\d+)?)\n|(?P<ADDR>%[A-Za-z*]+[\\d.*]*)\n|(?P<ID>[^\\W\\d]\\w*)\n|(?P<OP>:=|=>|<>|<=|>=|\\*\\*|\\.\\.|[-+*/=<>()\\[\\],;:.&^\\#@!|~])\n|(?P<ERR>.)\n', re.X | re.S)

class Tok:
    __slots__ = ('t', 'v', 'u', 'line')

    def __init__(self, t, v, line):
        self.t = t
        self.v = v
        self.u = v.upper() if t == 'ID' else v
        self.line = line

    def __repr__(self):
        return f'Tok({self.t},{self.v!r},L{self.line})'

def tokenize(text):
    toks, errs = ([], [])
    pos, line, n = (0, 1, len(text))
    unknown = 0
    while pos < n:
        mo = TOKEN_RE.match(text, pos)
        kind, v, end = (mo.lastgroup, mo.group(), mo.end())
        if kind == 'PCOMMENT':
            depth, j, closed = (1, end, False)
            while j < n:
                a, b = (text.find('(*', j), text.find('*)', j))
                if b == -1:
                    break
                if a != -1 and a < b:
                    depth += 1
                    j = a + 2
                else:
                    depth -= 1
                    j = b + 2
                    if depth == 0:
                        closed = True
                        break
            if not closed:
                errs.append({'code': 'unterminated_comment', 'message': f'comment opened at line {line} is never closed', 'line': line})
                j = n
            line += text.count('\n', pos, j)
            pos = j
            continue
        if kind == 'WS':
            pass
        elif kind == 'NL':
            line += 1
        elif kind in ('LCOMMENT', 'BCOMMENT', 'PRAGMA'):
            line += v.count('\n')
        elif kind == 'ERR':
            unknown += 1
        elif kind in ('TLIT', 'BASENUM'):
            toks.append(Tok('NUM', v, line))
        else:
            toks.append(Tok(kind, v, line))
            if kind == 'STRING':
                line += v.count('\n')
        pos = end
    return (toks, errs, unknown)

# --- Parser notebook cell 7 ---
POU_KW = {'PROGRAM', 'FUNCTION_BLOCK', 'FUNCTION'}
VAR_KINDS = {'VAR', 'VAR_INPUT', 'VAR_OUTPUT', 'VAR_IN_OUT', 'VAR_GLOBAL', 'VAR_TEMP', 'VAR_EXTERNAL', 'VAR_STAT', 'VAR_CONFIG', 'VAR_ACCESS', 'VAR_INST'}
QUALIFIERS = {'CONSTANT', 'RETAIN', 'NON_RETAIN', 'PERSISTENT'}
TOP_KW = POU_KW | {'TYPE', 'CONFIGURATION'}
END_BLOCK_KW = {'END_FUNCTION', 'END_FUNCTION_BLOCK', 'END_PROGRAM', 'END_TYPE', 'END_CONFIGURATION', 'END_RESOURCE', 'END_ACTION', 'END_METHOD', 'END_INTERFACE'}
ELEMENTARY = {'BOOL', 'BYTE', 'WORD', 'DWORD', 'LWORD', 'SINT', 'INT', 'DINT', 'LINT', 'USINT', 'UINT', 'UDINT', 'ULINT', 'REAL', 'LREAL', 'TIME', 'LTIME', 'DATE', 'LDATE', 'TOD', 'TIME_OF_DAY', 'LTOD', 'DT', 'DATE_AND_TIME', 'LDT', 'CHAR', 'WCHAR', 'ANY', 'ANY_NUM', 'ANY_INT', 'ANY_REAL'}
STANDARD_FB = {'TON', 'TOF', 'TP', 'CTU', 'CTD', 'CTUD', 'R_TRIG', 'F_TRIG', 'RS', 'SR', 'CTU_INT', 'CTU_DINT', 'CTD_INT', 'CTD_DINT', 'CTUD_INT', 'CTUD_DINT'}

def join_tokens(ts):
    s = ' '.join((t.v for t in ts))
    s = re.sub('\\s+([,;)\\]])', '\\1', s)
    s = re.sub('([(\\[])\\s+', '\\1', s)
    s = re.sub('\\s*\\.\\s*', '.', s) if '..' in s else re.sub('\\s+\\.\\s*', '.', s)
    s = re.sub('\\s*\\.\\.\\s*', '..', s)
    return s.strip()

def classify_type(toks):
    text = join_tokens(toks)
    first = toks[0].u if toks else ''
    info = {'type': text, 'type_class': 'user_defined'}
    if first == 'ARRAY':
        info['type_class'] = 'array'
        m = re.match('(?is)ARRAY\\s*\\[(.*?)\\]\\s*OF\\s*(.*)', text)
        if m:
            info['array_dims'], info['element_type'] = (m.group(1).strip(), m.group(2).strip())
    elif first in ('STRING', 'WSTRING'):
        info['type_class'] = 'string'
        m = re.search('[\\[(]\\s*(\\d+)\\s*[\\])]', text)
        if m:
            info['string_length'] = int(m.group(1))
    elif first in ('POINTER', 'REF_TO'):
        info['type_class'] = 'pointer'
    elif first == 'STRUCT':
        info['type_class'] = 'struct'
    elif first == '(':
        info['type_class'] = 'enum'
    elif first in ELEMENTARY:
        info['type_class'] = 'elementary'
    elif first in STANDARD_FB:
        info['type_class'] = 'standard_fb'
    return info

def split_depth0(toks, sep=';'):
    """Split a token list on `sep` at paren/bracket depth 0."""
    parts, cur, depth = ([], [], 0)
    for t in toks:
        if t.t == 'OP':
            if t.v in '([':
                depth += 1
            elif t.v in ')]':
                depth -= 1
            elif t.v == sep and depth == 0:
                parts.append(cur)
                cur = []
                continue
        cur.append(t)
    if cur:
        parts.append(cur)
    return parts

class STParser:
    build_ast = True

    def __init__(self, toks):
        self.toks = toks
        self.n = len(toks)
        self.pous, self.types, self.configs, self.globals = ([], [], [], [])
        self.errors, self.warnings = ([], [])
        self.skipped = 0

    def err(self, code, msg, line=None):
        self.errors.append({'code': code, 'message': msg, 'line': line, 'phase': 'structure'})

    def warn(self, code, msg, line=None):
        self.warnings.append({'code': code, 'message': msg, 'line': line})

    def is_id(self, i, *words):
        return i < self.n and self.toks[i].t == 'ID' and (not words or self.toks[i].u in words)

    def is_op(self, i, v):
        return i < self.n and self.toks[i].t == 'OP' and (self.toks[i].v == v)

    def parse(self):
        i = 0
        while i < self.n:
            t = self.toks[i]
            u = t.u if t.t == 'ID' else None
            if u == 'TYPE':
                i = self.parse_type_block(i)
            elif u in POU_KW:
                i = self.parse_pou(i)
            elif u == 'CONFIGURATION':
                i = self.parse_config(i)
            elif u in VAR_KINDS:
                sec, i = self.parse_var_section(i)
                self.globals.append(sec)
            elif u in ('ACTION', 'METHOD', 'INTERFACE'):
                self.warn('unsupported_construct', f'{u} skipped (not supported in V1)', t.line)
                i = self.skip_to(i, 'END_' + u)
            else:
                self.skipped += 1
                if self.skipped <= 3:
                    self.warn('unexpected_token', f'unexpected token {t.v!r} outside any block', t.line)
                i += 1
        if self.n and self.skipped / self.n > 0.2:
            self.err('many_unparsed_tokens', f'{self.skipped} of {self.n} tokens are outside any recognised block')
        return self

    def skip_to(self, i, end_word):
        while i < self.n and (not (self.toks[i].t == 'ID' and self.toks[i].u == end_word)):
            i += 1
        return i + 1

    def parse_var_section(self, i):
        kind = self.toks[i].u
        line = self.toks[i].line
        i += 1
        quals = []
        while self.is_id(i, *QUALIFIERS):
            quals.append(self.toks[i].u)
            i += 1
        decls, cur, depth, closed = ([], [], 0, False)
        while i < self.n:
            t = self.toks[i]
            u = t.u if t.t == 'ID' else None
            if u == 'END_VAR':
                i += 1
                closed = True
                break
            if depth <= 0 and (u in VAR_KINDS or u in TOP_KW or u in END_BLOCK_KW):
                break
            if u == 'STRUCT':
                depth += 1
            elif u == 'END_STRUCT':
                depth -= 1
            if t.t == 'OP' and t.v == ';' and (depth <= 0):
                decls.append(cur)
                cur = []
                i += 1
                continue
            cur.append(t)
            i += 1
        if cur:
            decls.append(cur)
            if closed:
                self.warn('missing_semicolon', f"last declaration in {kind} has no ';'", cur[0].line)
        if not closed:
            self.err('missing_END_VAR', f'{kind} block starting at line {line} has no END_VAR', line)
        variables = []
        for d in decls:
            if d:
                variables.extend(self.parse_decl(d))
        return ({'kind': kind, 'qualifiers': quals, 'line': line, 'variables': variables}, i)

    def parse_decl(self, toks):
        depth, colon = (0, None)
        for k, t in enumerate(toks):
            if t.t == 'OP':
                if t.v in '([':
                    depth += 1
                elif t.v in ')]':
                    depth -= 1
                elif t.v == ':' and depth == 0:
                    colon = k
                    break
        if colon is None:
            self.err('malformed_declaration', f"declaration without ':' near {join_tokens(toks)[:40]!r}", toks[0].line)
            return []
        names, address, k = ([], None, 0)
        left = toks[:colon]
        while k < len(left):
            if left[k].t == 'ID' and left[k].u == 'AT' and (k + 1 < len(left)):
                address = left[k + 1].v
                k += 2
                continue
            if left[k].t == 'ID':
                names.append(left[k].v)
            k += 1
        rest = toks[colon + 1:]
        init_idx, depth = (None, 0)
        if rest and rest[0].u != 'STRUCT':
            for k, t in enumerate(rest):
                if t.t == 'OP':
                    if t.v in '([':
                        depth += 1
                    elif t.v in ')]':
                        depth -= 1
                    elif t.v == ':=' and depth == 0:
                        init_idx = k
                        break
        type_toks = rest if init_idx is None else rest[:init_idx]
        init = None if init_idx is None else join_tokens(rest[init_idx + 1:])
        if not names or not type_toks:
            self.err('malformed_declaration', f'cannot read declaration near {join_tokens(toks)[:40]!r}', toks[0].line)
            return []
        info = classify_type(type_toks)
        return [{'name': nm, **info, 'initial': init, 'address': address, 'line': toks[0].line} for nm in names]

    def parse_type_ref(self, i):
        start = i
        if i >= self.n:
            return ('', i)
        u = self.toks[i].u
        i += 1
        if u == 'ARRAY':
            while i < self.n and (not self.is_id(i, 'OF')):
                i += 1
            i += 2
        elif u in ('STRING', 'WSTRING') and (self.is_op(i, '[') or self.is_op(i, '(')):
            depth = 0
            while i < self.n:
                if self.toks[i].v in '([':
                    depth += 1
                elif self.toks[i].v in ')]':
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        elif u in ('POINTER', 'REF_TO') and self.is_id(i, 'TO'):
            i += 2
        return (join_tokens(self.toks[start:i]), i)

    def parse_pou(self, i):
        kind, line0 = (self.toks[i].u, self.toks[i].line)
        i += 1
        if not self.is_id(i):
            self.err('missing_name', f'{kind} at line {line0} has no name', line0)
            return i
        name = self.toks[i].v
        i += 1
        ret = None
        if self.is_op(i, ':'):
            ret, i = self.parse_type_ref(i + 1)
        extends = None
        if self.is_id(i, 'EXTENDS') and self.is_id(i + 1):
            extends = self.toks[i + 1].v
            i += 2
        if self.is_id(i, 'IMPLEMENTS'):
            i += 1
            while self.is_id(i) or self.is_op(i, ','):
                i += 1
        sections = []
        while self.is_id(i, *VAR_KINDS):
            sec, i = self.parse_var_section(i)
            sections.append(sec)
        start, end_kw, closed = (i, 'END_' + kind, False)
        while i < self.n:
            t = self.toks[i]
            if t.t == 'ID':
                if t.u == end_kw:
                    closed = True
                    break
                if t.u in TOP_KW:
                    break
            i += 1
        body = self.toks[start:i]
        line_end = self.toks[i].line if closed else body[-1].line if body else line0
        if not closed:
            self.err(f'missing_{end_kw}', f'{kind} {name} (line {line0}) has no {end_kw}', line0)
        pou = {'kind': kind, 'name': name, 'return_type': ret, 'extends': extends, 'line_start': line0, 'line_end': line_end, 'variable_sections': sections}
        pou.update(analyze_body(body, sections, name, self))
        if self.build_ast:
            ast, serrs, swarns = parse_body_ast(body)
            stats = ast_stats(ast)
            pou.update(ast=ast, ast_status='ok' if not serrs else 'partial', ast_stats=stats, data_flow=data_flow(ast))
            for e in serrs:
                self.errors.append({**e, 'message': f"{name}: {e['message']}", 'phase': 'statements'})
            for w in swarns:
                self.warnings.append({**w, 'message': f"{name}: {w['message']}"})
            if not serrs:
                pou['metrics']['statements'] = stats['statements']
                pou['metrics']['assignments'] = stats['assignments']
        self.pous.append(pou)
        return i + 1 if closed else i

    def parse_type_block(self, i):
        line = self.toks[i].line
        i += 1
        decls, cur, depth, closed = ([], [], 0, False)
        while i < self.n:
            t = self.toks[i]
            u = t.u if t.t == 'ID' else None
            if u == 'END_TYPE':
                i += 1
                closed = True
                break
            if depth <= 0 and u in POU_KW | {'CONFIGURATION'}:
                break
            if u == 'STRUCT':
                depth += 1
            elif u == 'END_STRUCT':
                depth -= 1
            if t.t == 'OP' and t.v == ';' and (depth <= 0):
                decls.append(cur)
                cur = []
                i += 1
                continue
            cur.append(t)
            i += 1
        if cur:
            decls.append(cur)
        if not closed:
            self.err('missing_END_TYPE', f'TYPE block at line {line} has no END_TYPE', line)
        for d in decls:
            if d:
                self.parse_type_decl(d)
        return i

    def parse_type_decl(self, toks):
        colon = next((k for k, t in enumerate(toks) if t.t == 'OP' and t.v == ':'), None)
        if colon is None or colon == 0:
            self.err('malformed_type_declaration', f'cannot read TYPE declaration near {join_tokens(toks)[:40]!r}', toks[0].line)
            return
        name, d = (toks[0].v, toks[colon + 1:])
        if not d:
            self.err('malformed_type_declaration', f'TYPE {name} has no definition', toks[0].line)
            return
        entry = {'name': name, 'line': toks[0].line}
        first = d[0].u
        if first == 'STRUCT':
            inner = d[1:]
            if inner and inner[-1].u == 'END_STRUCT':
                inner = inner[:-1]
            fields = []
            for part in split_depth0(inner, ';'):
                if part:
                    fields.extend(({'name': f['name'], 'type': f['type'], 'initial': f['initial'], 'line': f['line']} for f in self.parse_decl(part)))
            entry.update({'kind': 'struct', 'fields': fields})
        elif first == '(':
            depth, members = (0, [])
            for part in split_depth0(d[1:-1] if d[-1].v == ')' else d[1:], ','):
                if part and part[0].t == 'ID':
                    members.append(part[0].v)
            entry.update({'kind': 'enum', 'members': members})
        else:
            depth, cut = (0, None)
            for k, t in enumerate(d):
                if t.t == 'OP':
                    if t.v in '([':
                        depth += 1
                    elif t.v in ')]':
                        depth -= 1
                    elif t.v == ':=' and depth == 0:
                        cut = k
                        break
            info = classify_type(d if cut is None else d[:cut])
            kind = 'array' if info['type_class'] == 'array' else 'subrange' if '..' in info['type'] else 'alias'
            entry.update({'kind': kind, 'definition': info['type']})
            if cut is not None:
                entry['default'] = join_tokens(d[cut + 1:])
        self.types.append(entry)

    def parse_config(self, i):
        line = self.toks[i].line
        i += 1
        cfg = {'name': self.toks[i].v if self.is_id(i) else None, 'line': line, 'resources': [], 'tasks': [], 'program_instances': [], 'global_variables': []}
        i += 1
        closed = False
        while i < self.n:
            t = self.toks[i]
            u = t.u if t.t == 'ID' else None
            if u == 'END_CONFIGURATION':
                closed = True
                i += 1
                break
            if u in VAR_KINDS:
                sec, i = self.parse_var_section(i)
                cfg['global_variables'].append(sec)
                continue
            if u == 'RESOURCE' and self.is_id(i + 1):
                res = {'name': self.toks[i + 1].v, 'on': None}
                if self.is_id(i + 2, 'ON') and self.is_id(i + 3):
                    res['on'] = self.toks[i + 3].v
                cfg['resources'].append(res)
                i += 2
                continue
            if u == 'TASK' and self.is_id(i + 1):
                task = {'name': self.toks[i + 1].v}
                j = i + 2
                if self.is_op(j, '('):
                    depth, start = (0, j + 1)
                    while j < self.n:
                        if self.is_op(j, '('):
                            depth += 1
                        elif self.is_op(j, ')'):
                            depth -= 1
                            if depth == 0:
                                break
                        j += 1
                    for part in split_depth0(self.toks[start:j], ','):
                        if len(part) >= 3 and part[1].v == ':=' and (part[0].t == 'ID'):
                            task[part[0].u.lower()] = join_tokens(part[2:])
                cfg['tasks'].append(task)
                i = j + 1
                continue
            if u == 'PROGRAM' and self.is_id(i + 1):
                inst = {'name': self.toks[i + 1].v, 'task': None, 'program': None}
                j = i + 2
                while self.is_id(j, 'RETAIN', 'NON_RETAIN'):
                    j += 1
                if self.is_id(j, 'WITH') and self.is_id(j + 1):
                    inst['task'] = self.toks[j + 1].v
                    j += 2
                if self.is_op(j, ':') and self.is_id(j + 1):
                    inst['program'] = self.toks[j + 1].v
                cfg['program_instances'].append(inst)
                i = j
                continue
            i += 1
        if not closed:
            self.err('missing_END_CONFIGURATION', f"CONFIGURATION {cfg['name']} (line {line}) has no END_CONFIGURATION", line)
        self.configs.append(cfg)
        return i

# --- Parser notebook cell 8 ---
OPENERS = {'IF': 'END_IF', 'CASE': 'END_CASE', 'FOR': 'END_FOR', 'WHILE': 'END_WHILE', 'REPEAT': 'END_REPEAT'}
CLOSERS = {v: k for k, v in OPENERS.items()}
FLOW_WORDS = {'ELSIF', 'ELSE', 'RETURN', 'EXIT', 'CONTINUE', 'UNTIL'}
NOT_CALLS = {'NOT', 'AND', 'OR', 'XOR', 'MOD', 'OF', 'THEN', 'DO', 'TO', 'BY', 'AND_THEN', 'OR_ELSE'}

def analyze_body(body, sections, pou_name, parser):
    flow, calls, fb_calls, convs = (Counter(), Counter(), Counter(), Counter())
    stack, max_nest, assigns, stmts = ([], 0, 0, 0)
    used = set()
    declared = {}
    fb_instances = set()
    for sec in sections:
        for v in sec['variables']:
            declared[v['name'].lower()] = sec['kind']
            if v['type_class'] in ('standard_fb', 'user_defined'):
                fb_instances.add(v['name'].lower())
    n = len(body)
    for k, t in enumerate(body):
        if t.t == 'ID':
            u = t.u
            if u in OPENERS:
                stack.append(u)
                flow[u] += 1
                max_nest = max(max_nest, len(stack))
            elif u in CLOSERS:
                want = CLOSERS[u]
                if stack and stack[-1] == want:
                    stack.pop()
                elif want in stack:
                    while stack and stack[-1] != want:
                        parser.err(f'unclosed_{stack[-1]}', f'{stack[-1]} in {pou_name} closed implicitly by {u}', t.line)
                        stack.pop()
                    stack.pop()
                else:
                    parser.err(f'unbalanced_{u}', f'{u} in {pou_name} at line {t.line} has no matching {want}', t.line)
            elif u in FLOW_WORDS:
                flow[u] += 1
            else:
                used.add(t.v.lower())
                if k + 1 < n and body[k + 1].t == 'OP' and (body[k + 1].v == '(') and (u not in NOT_CALLS):
                    name = t.v
                    if k >= 2 and body[k - 1].v == '.' and (body[k - 2].t == 'ID'):
                        name = body[k - 2].v + '.' + t.v
                    base = name.split('.')[0].lower()
                    if base in fb_instances:
                        fb_calls[name] += 1
                    elif '_TO_' in u or u.startswith('TO_'):
                        convs[name] += 1
                    else:
                        calls[name] += 1
        elif t.t == 'OP':
            if t.v == ':=':
                assigns += 1
            elif t.v == ';':
                stmts += 1
    for opener in stack:
        parser.err(f'unclosed_{opener}', f'{opener} in {pou_name} is never closed', None)
    assigns = max(assigns - flow.get('FOR', 0), 0)
    unused = sorted((nm for nm, kind in declared.items() if nm not in used and kind in ('VAR', 'VAR_INPUT', 'VAR_OUTPUT', 'VAR_IN_OUT', 'VAR_TEMP')))
    all_vars = [v for s in sections for v in s['variables']]
    return {'metrics': {'variables': len(all_vars), 'inputs': sum((len(s['variables']) for s in sections if s['kind'] == 'VAR_INPUT')), 'outputs': sum((len(s['variables']) for s in sections if s['kind'] == 'VAR_OUTPUT')), 'locals': sum((len(s['variables']) for s in sections if s['kind'] == 'VAR')), 'statements': stmts, 'assignments': assigns, 'max_nesting': max_nest, 'body_tokens': n}, 'control_flow': {k: v for k, v in sorted(flow.items())}, 'function_calls': dict(calls), 'fb_invocations': dict(fb_calls), 'conversions': dict(convs), 'unused_variables': unused}

# --- Parser notebook cell 9 ---
class ParseError(Exception):

    def __init__(self, msg, line=None):
        super().__init__(msg)
        self.msg, self.line = (msg, line)
BINOPS = {'OR': 1, 'XOR': 2, 'AND': 3, '&': 3, '=': 4, '<>': 4, '<': 5, '>': 5, '<=': 5, '>=': 5, '+': 6, '-': 6, '*': 7, '/': 7, 'MOD': 7}
RESERVED = {'IF', 'THEN', 'ELSIF', 'ELSE', 'END_IF', 'CASE', 'OF', 'END_CASE', 'FOR', 'TO', 'BY', 'DO', 'END_FOR', 'WHILE', 'END_WHILE', 'REPEAT', 'UNTIL', 'END_REPEAT', 'RETURN', 'EXIT', 'CONTINUE', 'VAR', 'END_VAR', 'AND', 'OR', 'XOR', 'MOD', 'NOT', 'FUNCTION', 'END_FUNCTION', 'FUNCTION_BLOCK', 'END_FUNCTION_BLOCK', 'PROGRAM', 'END_PROGRAM'}
CONTROL_START = {'IF', 'CASE', 'FOR', 'WHILE', 'REPEAT'}
STMT_TYPES = {'Assign', 'CallStmt', 'If', 'Case', 'For', 'While', 'Repeat', 'Return', 'Exit', 'Continue'}

class StatementParser:
    """Recursive-descent parser for ST statements and expressions."""

    def __init__(self, toks):
        self.toks, self.n, self.i = (toks, len(toks), 0)
        self.errors, self.warnings = ([], [])

    def peek(self, k=0):
        j = self.i + k
        return self.toks[j] if j < self.n else None

    def at_kw(self, *words):
        t = self.peek()
        return t is not None and t.t == 'ID' and (t.u in words)

    def at_op(self, *ops):
        t = self.peek()
        return t is not None and t.t == 'OP' and (t.v in ops)

    def where(self):
        t = self.peek() or (self.toks[-1] if self.toks else None)
        return t.line if t else None

    def found(self):
        t = self.peek()
        return repr(t.v) if t else 'end of body'

    def expect_kw(self, word):
        if not self.at_kw(word):
            raise ParseError(f'expected {word} but found {self.found()}', self.where())
        self.i += 1

    def expect_op(self, op):
        if not self.at_op(op):
            raise ParseError(f"expected '{op}' but found {self.found()}", self.where())
        self.i += 1

    def end_stmt(self):
        if self.at_op(';'):
            self.i += 1
            return
        t = self.peek()
        if t is None or (t.t == 'ID' and t.u in RESERVED):
            self.warnings.append({'code': 'missing_semicolon', 'message': "statement without ';'", 'line': self.where()})
            return
        raise ParseError(f"expected ';' but found {self.found()}", self.where())

    def parse_expr(self, min_prec=1):
        left = self.parse_unary()
        while True:
            t = self.peek()
            if t is None or t.t not in ('ID', 'OP'):
                break
            prec = BINOPS.get(t.u)
            if prec is None or prec < min_prec:
                break
            self.i += 1
            right = self.parse_expr(prec + 1)
            left = {'type': 'BinOp', 'op': t.u, 'left': left, 'right': right}
        return left

    def parse_unary(self):
        t = self.peek()
        if t is not None and (t.t == 'OP' and t.v in ('-', '+') or (t.t == 'ID' and t.u == 'NOT')):
            self.i += 1
            return {'type': 'UnOp', 'op': t.u, 'operand': self.parse_unary()}
        return self.parse_power()

    def parse_power(self):
        base = self.parse_postfix()
        while self.at_op('**'):
            self.i += 1
            base = {'type': 'BinOp', 'op': '**', 'left': base, 'right': self.parse_unary()}
        return base

    def parse_postfix(self):
        node = self.parse_primary()
        while True:
            if self.at_op('.'):
                nxt = self.peek(1)
                if nxt is None or nxt.t not in ('ID', 'NUM'):
                    raise ParseError("expected field name after '.'", self.where())
                self.i += 2
                node = {'type': 'Field', 'base': node, 'field': nxt.v}
            elif self.at_op('['):
                self.i += 1
                idx = [self.parse_expr()]
                while self.at_op(','):
                    self.i += 1
                    idx.append(self.parse_expr())
                self.expect_op(']')
                node = {'type': 'Index', 'base': node, 'indices': idx}
            elif self.at_op('^'):
                self.i += 1
                node = {'type': 'Deref', 'base': node}
            elif self.at_op('(') and node['type'] in ('Var', 'Field'):
                self.i += 1
                node = {'type': 'Call', 'name': dotted_name(node), 'callee': node, 'args': self.parse_args()}
            else:
                return node

    def parse_args(self):
        args = []
        if self.at_op(')'):
            self.i += 1
            return args
        while True:
            t, nxt = (self.peek(), self.peek(1))
            if t is not None and t.t == 'ID' and (nxt is not None) and (nxt.t == 'OP') and (nxt.v in (':=', '=>')):
                self.i += 2
                args.append({'type': 'Arg', 'name': t.v, 'op': nxt.v, 'value': self.parse_expr()})
            else:
                args.append({'type': 'Arg', 'name': None, 'op': None, 'value': self.parse_expr()})
            if self.at_op(','):
                self.i += 1
                continue
            self.expect_op(')')
            return args

    def parse_primary(self):
        t = self.peek()
        if t is None:
            raise ParseError('unexpected end of body inside an expression', self.where())
        if t.t == 'NUM':
            self.i += 1
            if '#' in t.v:
                kind = 'number' if re.match('^\\d[\\d_]*#', t.v) else 'typed'
            else:
                kind = 'number'
            return {'type': 'Literal', 'kind': kind, 'value': t.v}
        if t.t == 'STRING':
            self.i += 1
            return {'type': 'Literal', 'kind': 'string', 'value': t.v}
        if t.t == 'ADDR':
            self.i += 1
            return {'type': 'Address', 'value': t.v}
        if t.t == 'OP' and t.v == '(':
            self.i += 1
            inner = self.parse_expr()
            self.expect_op(')')
            return {'type': 'Paren', 'expr': inner}
        if t.t == 'ID':
            if t.u in ('TRUE', 'FALSE'):
                self.i += 1
                return {'type': 'Literal', 'kind': 'bool', 'value': t.u}
            if t.u in RESERVED:
                raise ParseError(f'unexpected keyword {t.v}', t.line)
            self.i += 1
            return {'type': 'Var', 'name': t.v}
        raise ParseError(f'unexpected token {t.v!r} in expression', t.line)

    def parse_statements(self, stop, label_stop=False):
        out = []
        while self.i < self.n:
            t = self.toks[self.i]
            if t.t == 'ID' and t.u in stop:
                break
            if label_stop and self.at_case_label():
                break
            start = self.i
            try:
                st = self.parse_statement()
                if st is not None:
                    out.append(st)
            except ParseError as e:
                self.errors.append({'code': 'syntax_error', 'message': e.msg, 'line': e.line or t.line})
                self.resync(stop, start)
        return out

    def resync(self, stop, start):
        """Error recovery: skip to just after the next ';' (or to a block-closing keyword)."""
        while self.i < self.n:
            t = self.toks[self.i]
            if t.t == 'OP' and t.v == ';':
                self.i += 1
                break
            if t.t == 'ID' and t.u in stop and (self.i > start):
                break
            self.i += 1
        if self.i == start and self.i < self.n:
            self.i += 1

    def parse_statement(self):
        t = self.peek()
        line = t.line
        if t.t == 'OP' and t.v == ';':
            self.i += 1
            return None
        if t.t != 'ID':
            raise ParseError(f'unexpected token {t.v!r} at start of statement', line)
        u = t.u
        if u == 'IF':
            return self.parse_if()
        if u == 'CASE':
            return self.parse_case()
        if u == 'FOR':
            return self.parse_for()
        if u == 'WHILE':
            return self.parse_while()
        if u == 'REPEAT':
            return self.parse_repeat()
        if u in ('RETURN', 'EXIT', 'CONTINUE'):
            self.i += 1
            self.end_stmt()
            return {'type': u.capitalize(), 'line': line}
        if u in RESERVED:
            raise ParseError(f'unexpected keyword {t.v}', line)
        target = self.parse_postfix()
        if self.at_op(':='):
            if target['type'] == 'Call':
                raise ParseError('cannot assign to a function call', line)
            self.i += 1
            value = self.parse_expr()
            self.end_stmt()
            return {'type': 'Assign', 'target': target, 'value': value, 'line': line}
        if target['type'] == 'Call':
            self.end_stmt()
            return {'type': 'CallStmt', 'call': target, 'line': line}
        raise ParseError(f"expected ':=' or a call after {dotted_name(target) or 'expression'}, found {self.found()}", line)

    def parse_cond_until(self, kw):
        """Parse a condition followed by `kw` (THEN / DO). On a bad condition, report ONE error,
        skip to `kw` and carry on, so a single typo does not cascade into many errors."""
        try:
            cond = self.parse_expr()
            if not self.at_kw(kw):
                raise ParseError(f'expected {kw} but found {self.found()}', self.where())
        except ParseError as e:
            j = self.i
            while j < self.n and (not (self.toks[j].t == 'ID' and self.toks[j].u == kw)) and (not (self.toks[j].t == 'OP' and self.toks[j].v == ';')):
                j += 1
            if j >= self.n or self.toks[j].t != 'ID':
                raise e
            self.errors.append({'code': 'syntax_error', 'message': e.msg, 'line': e.line})
            self.i = j
            cond = {'type': 'Invalid'}
        self.i += 1
        return cond

    def parse_if(self):
        line = self.peek().line
        self.i += 1
        cond = self.parse_cond_until('THEN')
        stop = {'ELSIF', 'ELSE', 'END_IF'}
        then = self.parse_statements(stop)
        elsifs = []
        while self.at_kw('ELSIF'):
            self.i += 1
            c = self.parse_cond_until('THEN')
            elsifs.append({'type': 'Elsif', 'cond': c, 'body': self.parse_statements(stop)})
        els = None
        if self.at_kw('ELSE'):
            self.i += 1
            els = self.parse_statements({'END_IF'})
        self.expect_kw('END_IF')
        self.end_stmt()
        return {'type': 'If', 'cond': cond, 'then': then, 'elsif': elsifs, 'else': els, 'line': line}

    def at_case_label(self):
        t = self.peek()
        if t is None:
            return False
        if t.t == 'ID' and (t.u in CONTROL_START or t.u in ('RETURN', 'EXIT', 'CONTINUE', 'ELSE', 'END_CASE')):
            return False
        depth, j = (0, self.i)
        while j < self.n:
            x = self.toks[j]
            if x.t == 'OP':
                if x.v in '([':
                    depth += 1
                elif x.v in ')]':
                    depth -= 1
                elif x.v == ';' and depth == 0:
                    return False
                elif x.v == ':' and depth == 0:
                    return True
            elif x.t == 'ID' and x.u in ('END_CASE',) and (depth == 0):
                return False
            j += 1
        return False

    def parse_case(self):
        line = self.peek().line
        self.i += 1
        sel = self.parse_expr()
        self.expect_kw('OF')
        branches, els = ([], None)
        while True:
            if self.peek() is None:
                raise ParseError('expected END_CASE but found end of body', self.where())
            if self.at_kw('END_CASE'):
                break
            if self.at_kw('ELSE'):
                self.i += 1
                els = self.parse_statements({'END_CASE'})
                continue
            labels = []
            while True:
                lo = self.parse_expr()
                if self.at_op('..'):
                    self.i += 1
                    lo = {'type': 'Range', 'low': lo, 'high': self.parse_expr()}
                labels.append(lo)
                if self.at_op(','):
                    self.i += 1
                    continue
                break
            self.expect_op(':')
            branches.append({'type': 'CaseBranch', 'labels': labels, 'body': self.parse_statements({'ELSE', 'END_CASE'}, label_stop=True)})
        self.expect_kw('END_CASE')
        self.end_stmt()
        return {'type': 'Case', 'selector': sel, 'branches': branches, 'else': els, 'line': line}

    def parse_for(self):
        line = self.peek().line
        self.i += 1
        var = self.parse_postfix()
        self.expect_op(':=')
        start = self.parse_expr()
        self.expect_kw('TO')
        end = self.parse_expr()
        by = None
        if self.at_kw('BY'):
            self.i += 1
            by = self.parse_expr()
        self.expect_kw('DO')
        body = self.parse_statements({'END_FOR'})
        self.expect_kw('END_FOR')
        self.end_stmt()
        return {'type': 'For', 'var': var, 'start': start, 'end': end, 'by': by, 'body': body, 'line': line}

    def parse_while(self):
        line = self.peek().line
        self.i += 1
        cond = self.parse_cond_until('DO')
        body = self.parse_statements({'END_WHILE'})
        self.expect_kw('END_WHILE')
        self.end_stmt()
        return {'type': 'While', 'cond': cond, 'body': body, 'line': line}

    def parse_repeat(self):
        line = self.peek().line
        self.i += 1
        body = self.parse_statements({'UNTIL'})
        self.expect_kw('UNTIL')
        cond = self.parse_expr()
        self.expect_kw('END_REPEAT')
        self.end_stmt()
        return {'type': 'Repeat', 'body': body, 'cond': cond, 'line': line}

def dotted_name(node):
    if node['type'] == 'Var':
        return node['name']
    if node['type'] == 'Field':
        base = dotted_name(node['base'])
        return f"{base}.{node['field']}" if base else None
    return None

def parse_body_ast(body_tokens):
    """Parse a POU body (token list) into a list of statement nodes. Returns (ast, errors, warnings)."""
    sp = StatementParser(body_tokens)
    ast = sp.parse_statements(set())
    return (ast, sp.errors, sp.warnings)

# --- Parser notebook cell 10 ---
def iter_nodes(x):
    if isinstance(x, dict):
        if 'type' in x:
            yield x
        for v in x.values():
            yield from iter_nodes(v)
    elif isinstance(x, list):
        for v in x:
            yield from iter_nodes(v)

def max_depth(stmts, d=0):
    m = d
    for s in stmts:
        t = s['type']
        if t == 'If':
            subs = [s['then']] + [e['body'] for e in s['elsif']] + ([s['else']] if s['else'] is not None else [])
        elif t == 'Case':
            subs = [b['body'] for b in s['branches']] + ([s['else']] if s['else'] is not None else [])
        elif t in ('For', 'While', 'Repeat'):
            subs = [s['body']]
        else:
            continue
        m = max(m, d + 1)
        for sub in subs:
            m = max(m, max_depth(sub, d + 1))
    return m

def ast_stats(ast):
    c = Counter((n['type'] for n in iter_nodes(ast)))
    nodes = list(iter_nodes(ast))
    els = sum((1 for n in nodes if n['type'] in ('If', 'Case') and n['else'] is not None))
    return {'statements': sum((v for k, v in c.items() if k in STMT_TYPES)), 'assignments': c['Assign'], 'call_statements': c['CallStmt'], 'calls': c['Call'], 'if': c['If'], 'elsif': c['Elsif'], 'else': els, 'case': c['Case'], 'for': c['For'], 'while': c['While'], 'repeat': c['Repeat'], 'return': c['Return'], 'exit': c['Exit'], 'max_depth': max_depth(ast), 'nodes': len(nodes)}

def root_var(n):
    while n['type'] in ('Field', 'Index', 'Deref'):
        n = n['base']
    return n if n['type'] == 'Var' else None

def data_flow(ast):
    """Which names are written (assignment targets, FOR counters, '=>' outputs) and which are read."""
    skip, writes = (set(), {})
    for n in iter_nodes(ast):
        t, r = (n['type'], None)
        if t == 'Assign':
            r = root_var(n['target'])
        elif t == 'For':
            r = root_var(n['var'])
        elif t == 'Arg' and n.get('op') == '=>':
            r = root_var(n['value'])
        elif t == 'Call':
            cr = root_var(n['callee'])
            if cr is not None:
                skip.add(id(cr))
            continue
        else:
            continue
        if r is not None:
            skip.add(id(r))
            writes.setdefault(r['name'].lower(), r['name'])
    reads = {}
    for n in iter_nodes(ast):
        if n['type'] == 'Var' and id(n) not in skip:
            reads.setdefault(n['name'].lower(), n['name'])
    return {'reads': sorted(reads.values(), key=str.lower), 'writes': sorted(writes.values(), key=str.lower)}

def unparse_expr(n):
    t = n['type']
    if t == 'Literal':
        return n['value']
    if t == 'Var':
        return n['name']
    if t == 'Address':
        return n['value']
    if t == 'Field':
        return f"{unparse_expr(n['base'])}.{n['field']}"
    if t == 'Index':
        return f"{unparse_expr(n['base'])}[{', '.join((unparse_expr(i) for i in n['indices']))}]"
    if t == 'Deref':
        return f"{unparse_expr(n['base'])}^"
    if t == 'Paren':
        return f"({unparse_expr(n['expr'])})"
    if t == 'UnOp':
        return ('NOT ' if n['op'] == 'NOT' else n['op']) + unparse_expr(n['operand'])
    if t == 'BinOp':
        return f"{unparse_expr(n['left'])} {n['op']} {unparse_expr(n['right'])}"
    if t == 'Call':
        args = []
        for a in n['args']:
            v = unparse_expr(a['value'])
            args.append(f"{a['name']} {a['op']} {v}" if a['name'] else v)
        return f"{unparse_expr(n['callee'])}({', '.join(args)})"
    if t == 'Range':
        return f"{unparse_expr(n['low'])}..{unparse_expr(n['high'])}"
    if t == 'Invalid':
        return '<<syntax error>>'
    raise ValueError(f'cannot unparse expression node {t}')

def unparse(stmts, ind=0):
    """Turn an AST back into Structured Text (used for the round-trip check and for the demo)."""
    pad, out = ('    ' * ind, [])
    for s in stmts:
        t = s['type']
        if t == 'Assign':
            out.append(f"{pad}{unparse_expr(s['target'])} := {unparse_expr(s['value'])};")
        elif t == 'CallStmt':
            out.append(f"{pad}{unparse_expr(s['call'])};")
        elif t in ('Return', 'Exit', 'Continue'):
            out.append(f'{pad}{t.upper()};')
        elif t == 'If':
            out.append(f"{pad}IF {unparse_expr(s['cond'])} THEN")
            out += unparse(s['then'], ind + 1)
            for e in s['elsif']:
                out.append(f"{pad}ELSIF {unparse_expr(e['cond'])} THEN")
                out += unparse(e['body'], ind + 1)
            if s['else'] is not None:
                out.append(f'{pad}ELSE')
                out += unparse(s['else'], ind + 1)
            out.append(f'{pad}END_IF;')
        elif t == 'Case':
            out.append(f"{pad}CASE {unparse_expr(s['selector'])} OF")
            for b in s['branches']:
                out.append(f"{pad}    {', '.join((unparse_expr(l) for l in b['labels']))}:")
                out += unparse(b['body'], ind + 2)
            if s['else'] is not None:
                out.append(f'{pad}ELSE')
                out += unparse(s['else'], ind + 1)
            out.append(f'{pad}END_CASE;')
        elif t == 'For':
            by = f" BY {unparse_expr(s['by'])}" if s['by'] is not None else ''
            out.append(f"{pad}FOR {unparse_expr(s['var'])} := {unparse_expr(s['start'])} TO {unparse_expr(s['end'])}{by} DO")
            out += unparse(s['body'], ind + 1)
            out.append(f'{pad}END_FOR;')
        elif t == 'While':
            out.append(f"{pad}WHILE {unparse_expr(s['cond'])} DO")
            out += unparse(s['body'], ind + 1)
            out.append(f'{pad}END_WHILE;')
        elif t == 'Repeat':
            out.append(f'{pad}REPEAT')
            out += unparse(s['body'], ind + 1)
            out.append(f"{pad}UNTIL {unparse_expr(s['cond'])}")
            out.append(f'{pad}END_REPEAT;')
        else:
            raise ValueError(f'cannot unparse statement node {t}')
    return out if ind else '\n'.join(out)

def strip_lines(x):
    if isinstance(x, dict):
        return {k: strip_lines(v) for k, v in x.items() if k != 'line'}
    if isinstance(x, list):
        return [strip_lines(v) for v in x]
    return x

def reparse_ast(st_text):
    toks, _, _ = tokenize(st_text)
    ast, errs, _ = parse_body_ast(toks)
    return (ast, errs)

def short_label(n):
    t = n['type']
    if t == 'Var':
        return f"Var {n['name']}"
    if t == 'Literal':
        return f"Literal({n['kind']}) {n['value']}"
    if t in ('BinOp', 'UnOp'):
        return f"{t} {n['op']}"
    if t == 'Field':
        return f"Field .{n['field']}"
    if t == 'Call':
        return f"Call {n.get('name') or '?'}"
    if t == 'Arg':
        return f"Arg {n['name']} {n['op']}" if n['name'] else 'Arg (positional)'
    if t == 'Address':
        return f"Address {n['value']}"
    return t

def tree_lines(n, ind=0, key=None):
    pad, pre = ('  ' * ind, f'{key}: ' if key else '')
    if isinstance(n, dict):
        lines = [pad + pre + short_label(n)]
        for k, v in n.items():
            if isinstance(v, (dict, list)):
                lines += tree_lines(v, ind + 1, k)
        return lines
    if isinstance(n, list):
        if not n:
            return []
        lines = [pad + pre.rstrip(': ') + ':']
        for v in n:
            lines += tree_lines(v, ind + 1)
        return lines
    return []

def show_ast(stmts):
    lines = []
    for s in stmts:
        lines += tree_lines(s)
    print('\n'.join(lines))

# --- Parser notebook cell 11 ---
def strip_fences(text):
    if '```' in text:
        blocks = re.findall('```[A-Za-z0-9_+\\-]*\\n(.*?)```', text, re.S)
        if blocks:
            return '\n'.join(blocks)
    return text

def parse_st(text, build_ast=True):
    """Parse a Structured Text source string into a structured dict."""
    out = {'parse_status': 'failed', 'pous': [], 'types': [], 'configurations': [], 'global_variables': [], 'errors': [], 'warnings': []}
    if not text or not text.strip():
        out['errors'].append({'code': 'empty_input', 'message': 'empty source', 'line': None})
        return out
    toks, lex_errs, unknown = tokenize(strip_fences(text))
    parser = STParser(toks)
    parser.build_ast = build_ast
    p = parser.parse()
    names = {x['name'].lower() for x in p.pous}
    for pou in p.pous:
        refs = set(pou['function_calls']) | set(pou['conversions']) | {c.split('.')[0] for c in pou['fb_invocations']}
        refs |= {v['type'] for s in pou['variable_sections'] for v in s['variables'] if v['type_class'] == 'user_defined'}
        pou['internal_references'] = sorted((r for r in refs if r.lower() in names and r.lower() != pou['name'].lower()))
    out.update(pous=p.pous, types=p.types, configurations=p.configs, global_variables=[s for s in p.globals], errors=[{**e, 'phase': 'structure'} for e in lex_errs] + p.errors, warnings=p.warnings)
    if unknown:
        out['warnings'].append({'code': 'unknown_characters', 'message': f'{unknown} unrecognised character(s) ignored', 'line': None})
    found = p.pous or p.types or p.configs or p.globals
    if not found:
        out['errors'].append({'code': 'no_structures_found', 'message': 'no POU / TYPE / CONFIGURATION found', 'line': None})
        out['parse_status'] = 'failed'
    else:
        out['parse_status'] = 'partial' if out['errors'] else 'ok'
    return out

def parse_record(rec):
    """Parse one dataset record (dict) and attach identifying fields."""
    base = {k: rec.get(k) for k in ('record_id', 'source', 'original_file', 'file_extension', 'language', 'line_count')}
    try:
        res = parse_st(rec['source_code'])
    except Exception as e:
        res = {'parse_status': 'failed', 'pous': [], 'types': [], 'configurations': [], 'global_variables': [], 'errors': [{'code': 'exception', 'message': f'{type(e).__name__}: {e}', 'line': None}], 'warnings': []}
    return {**base, **res}

# --- Parser notebook cell 13 ---
def clean_comment(raw):
    t = raw.strip()
    for opener in ('(*', '/*', '//'):
        if t.startswith(opener):
            t = t[len(opener):]
            break
    for closer in ('*)', '*/'):
        if t.endswith(closer):
            t = t[:-len(closer)]
            break
    lines = [re.sub('^[\\s*=_\\-#]+|[\\s*=_\\-#]+$', '', ln) for ln in t.splitlines()]
    return ' '.join((ln for ln in lines if ln))

def scan_text(text):
    """One pass over the source: all comments (with line spans) and the set of lines that contain code."""
    comments, code_lines = ([], set())
    pos, line, n = (0, 1, len(text))
    while pos < n:
        mo = TOKEN_RE.match(text, pos)
        kind, v, end = (mo.lastgroup, mo.group(), mo.end())
        if kind == 'PCOMMENT':
            depth, j = (1, end)
            while j < n:
                a, b = (text.find('(*', j), text.find('*)', j))
                if b == -1:
                    j = n
                    break
                if a != -1 and a < b:
                    depth += 1
                    j = a + 2
                else:
                    depth -= 1
                    j = b + 2
                    if depth == 0:
                        break
            raw = text[pos:j]
            comments.append({'start': line, 'end': line + raw.count('\n'), 'text': clean_comment(raw)})
            line += raw.count('\n')
            pos = j
            continue
        if kind in ('LCOMMENT', 'BCOMMENT'):
            comments.append({'start': line, 'end': line + v.count('\n'), 'text': clean_comment(v)})
            line += v.count('\n')
        elif kind == 'PRAGMA':
            line += v.count('\n')
        elif kind == 'NL':
            line += 1
        elif kind in ('WS', 'ERR'):
            pass
        else:
            code_lines.add(line)
            if kind == 'STRING':
                line += v.count('\n')
        pos = end
    for c in comments:
        c['standalone'] = c['start'] not in code_lines and c['end'] not in code_lines
    return (comments, code_lines, text.count('\n') + 1)

def count_loc(code_lines, comment_lines, start, end):
    rng = range(start, end + 1)
    code = sum((1 for l in rng if l in code_lines))
    com = sum((1 for l in rng if l not in code_lines and l in comment_lines))
    total = max(end - start + 1, 0)
    return {'total': total, 'code': code, 'comment': com, 'blank': total - code - com}

def attach_variable_docs(sections, comments):
    """A comment on the same line as a declaration, or a stand-alone comment on the line above, documents that variable."""
    by_start, by_end = ({}, {})
    for c in comments:
        if not c['text']:
            continue
        by_start.setdefault(c['start'], c)
        if c['standalone']:
            by_end.setdefault(c['end'], c)
    n = 0
    for sec in sections:
        for v in sec['variables']:
            c = by_start.get(v.get('line')) or by_end.get((v.get('line') or 0) - 1)
            if c:
                v['description'] = c['text'][:300]
                n += 1
            else:
                v['description'] = None
    return n

def pou_description(pou, comments, prev_end):
    """Comments directly above the POU header, or between the header and its first VAR block."""
    first_var = min((s['line'] for s in pou['variable_sections']), default=pou['line_start'] + 6)
    texts = [c['text'] for c in comments if c['text'] and c['start'] > prev_end and (pou['line_start'] - 3 <= c['start'] < first_var)]
    d = ' '.join(texts).strip()
    return d[:600] or None

# --- Parser notebook cell 15 ---
STANDARD_FUNCTIONS = {'ABS', 'SQRT', 'LN', 'LOG', 'EXP', 'SIN', 'COS', 'TAN', 'ASIN', 'ACOS', 'ATAN', 'ATAN2', 'EXPT', 'TRUNC', 'ADD', 'SUB', 'MUL', 'DIV', 'MOD', 'MOVE', 'NEG', 'SHL', 'SHR', 'ROL', 'ROR', 'SEL', 'MAX', 'MIN', 'LIMIT', 'MUX', 'GT', 'GE', 'EQ', 'LE', 'LT', 'NE', 'LEN', 'LEFT', 'RIGHT', 'MID', 'CONCAT', 'INSERT', 'DELETE', 'REPLACE', 'FIND', 'NOT', 'AND', 'OR', 'XOR', 'SIZEOF', 'ADR', 'ADD_TIME', 'SUB_TIME', 'ADD_TOD_TIME', 'ADD_DT_TIME', 'SUB_TOD_TIME', 'SUB_DT_TIME', 'SUB_DATE_DATE', 'SUB_TOD_TOD', 'SUB_DT_DT', 'MULTIME', 'DIVTIME', 'CONCAT_DATE_TOD', 'EQ_STRING', 'GT_STRING', 'GE_STRING', 'LE_STRING', 'LT_STRING', 'NE_STRING', 'REAL', 'INT', 'DINT', 'BYTE', 'WORD', 'DWORD', 'BOOL', 'TIME', 'STRING'}
TIMER_TYPES = {'TON', 'TOF', 'TP', 'TONR'}
COUNTER_TYPES = {'CTU', 'CTD', 'CTUD', 'CTU_INT', 'CTD_INT', 'CTUD_INT', 'CTU_DINT', 'CTD_DINT', 'CTUD_DINT'}
EDGE_TYPES = {'R_TRIG', 'F_TRIG'}
BISTABLE_TYPES = {'RS', 'SR'}
SECTION_GROUP = {'VAR_INPUT': 'inputs', 'VAR_OUTPUT': 'outputs', 'VAR_IN_OUT': 'in_outs', 'VAR': 'locals', 'VAR_STAT': 'locals', 'VAR_INST': 'locals', 'VAR_TEMP': 'temps', 'VAR_EXTERNAL': 'externals', 'VAR_GLOBAL': 'globals', 'VAR_CONFIG': 'locals', 'VAR_ACCESS': 'locals'}
DIR_PREFIX = {'inputs': 'IN ', 'outputs': 'OUT ', 'in_outs': 'INOUT '}

def flat_variables(sections):
    out = []
    for sec in sections:
        for v in sec['variables']:
            row = {'name': v['name'], 'type': v['type'], 'type_class': v['type_class'], 'section': sec['kind'], 'qualifiers': sec['qualifiers'], 'initial': v.get('initial'), 'address': v.get('address'), 'description': v.get('description'), 'line': v.get('line')}
            for k in ('array_dims', 'element_type', 'string_length'):
                if k in v:
                    row[k] = v[k]
            out.append(row)
    return out

def build_interface(variables):
    iface = {g: [] for g in ('inputs', 'outputs', 'in_outs', 'locals', 'temps', 'externals')}
    for v in variables:
        g = SECTION_GROUP.get(v['section'])
        if g in iface:
            iface[g].append({'name': v['name'], 'type': v['type']})
    return iface

def make_signature(kind, name, return_type, iface):
    parts = []
    for g in ('inputs', 'outputs', 'in_outs'):
        for v in iface[g]:
            parts.append(f"{DIR_PREFIX[g]}{v['name']}: {v['type']}")
    sig = f'{kind} {name}'
    if return_type:
        sig += f' : {return_type}'
    return sig + (f"({'; '.join(parts)})" if parts else '')

def cyclomatic(ast):
    c = Counter((n['type'] for n in iter_nodes(ast)))
    return 1 + c['If'] + c['Elsif'] + c['CaseBranch'] + c['For'] + c['While'] + c['Repeat']

def classify_calls(ast, variables):
    fb_inst = {v['name'].lower(): v['type'] for v in variables if v['type_class'] in ('standard_fb', 'user_defined')}
    acc = {}
    for n in iter_nodes(ast):
        if n['type'] != 'Call' or not n.get('name'):
            continue
        name = n['name']
        root = name.split('.')[0]
        up = name.upper()
        if root.lower() in fb_inst:
            key, kind, typ = (root, 'fb_instance', fb_inst[root.lower()])
        elif '_TO_' in up or up.startswith('TO_'):
            key, kind, typ = (name, 'conversion', None)
        elif up in STANDARD_FUNCTIONS:
            key, kind, typ = (up, 'standard_function', None)
        else:
            key, kind, typ = (name, 'user_function', None)
        e = acc.setdefault((key, kind), {'name': key, 'kind': kind, 'type': typ, 'count': 0})
        e['count'] += 1
    return sorted(acc.values(), key=lambda e: (e['kind'], e['name'].lower()))

def _arg(call, pname):
    for a in call['args']:
        if a['name'] and a['name'].upper() == pname:
            return unparse_expr(a['value'])
    return None

def detect_patterns(ast, variables, sections):
    P = {k: [] for k in ('timers', 'counters', 'edge_detectors', 'bistables', 'fb_instances', 'state_machines', 'io_mapping', 'direct_addresses', 'retained', 'constants')}
    nodes = list(iter_nodes(ast)) if ast else []
    fb_inst = {v['name'].lower(): v for v in variables if v['type_class'] in ('standard_fb', 'user_defined')}
    inst_calls = {}
    for n in nodes:
        if n['type'] == 'Call' and n.get('name') and ('.' not in n['name']) and (n['name'].lower() in fb_inst):
            inst_calls.setdefault(n['name'].lower(), []).append(n)
    for v in variables:
        t = v['type'].upper()
        calls = inst_calls.get(v['name'].lower(), [])
        first = calls[0] if calls else None
        if t in TIMER_TYPES:
            P['timers'].append({'instance': v['name'], 'type': t, 'preset': _arg(first, 'PT') if first else None, 'input': _arg(first, 'IN') if first else None, 'invocations': len(calls)})
        elif t in COUNTER_TYPES:
            P['counters'].append({'instance': v['name'], 'type': t, 'preset': _arg(first, 'PV') if first else None, 'invocations': len(calls)})
        elif t in EDGE_TYPES:
            P['edge_detectors'].append({'instance': v['name'], 'type': t, 'signal': _arg(first, 'CLK') if first else None, 'invocations': len(calls)})
        elif t in BISTABLE_TYPES:
            P['bistables'].append({'instance': v['name'], 'type': t, 'invocations': len(calls)})
        elif v['type_class'] == 'user_defined' and calls:
            P['fb_instances'].append({'instance': v['name'], 'type': v['type'], 'invocations': len(calls)})
        if v.get('address'):
            a = v['address'].upper()
            kind = {'I': 'input', 'Q': 'output', 'M': 'memory'}.get(a[1:2], 'other')
            P['io_mapping'].append({'name': v['name'], 'address': v['address'], 'direction': kind, 'type': v['type']})
        if 'RETAIN' in v['qualifiers'] or 'PERSISTENT' in v['qualifiers']:
            P['retained'].append(v['name'])
        if 'CONSTANT' in v['qualifiers']:
            P['constants'].append({'name': v['name'], 'value': v.get('initial')})
    P['direct_addresses'] = sorted({n['value'] for n in nodes if n['type'] == 'Address'})
    for n in nodes:
        if n['type'] != 'Case':
            continue
        sel = root_var(n['selector']) if n['selector']['type'] in ('Var', 'Field', 'Index') else None
        if sel is None:
            continue
        transitions, states = ([], [])
        for b in n['branches']:
            label = ', '.join((unparse_expr(l) for l in b['labels']))
            states.append(label)
            for s in iter_nodes(b['body']):
                if s['type'] == 'Assign':
                    tgt = root_var(s['target'])
                    if tgt is not None and tgt['name'].lower() == sel['name'].lower():
                        transitions.append({'from': label, 'to': unparse_expr(s['value'])})
        if transitions:
            P['state_machines'].append({'variable': sel['name'], 'states': states, 'transitions': transitions, 'has_else': n['else'] is not None, 'line': n.get('line')})
    names = Counter((n['type'] for n in nodes))
    flags = {'uses_loops': bool(names['For'] or names['While'] or names['Repeat']), 'uses_case': bool(names['Case']), 'uses_pointers': bool(names['Deref']) or any((v['type_class'] == 'pointer' for v in variables)), 'uses_strings': any((v['type_class'] == 'string' for v in variables)), 'uses_arrays': any((v['type_class'] == 'array' for v in variables))}
    P['flags'] = flags
    return P

def make_pou(kind, name, sections, ast, ast_status, line_start=None, line_end=None, return_type=None, extends=None, description=None, loc=None, body_language='ST', internal_references=None):
    variables = flat_variables(sections)
    iface = build_interface(variables)
    pou = {'kind': kind, 'name': name, 'return_type': return_type, 'extends': extends, 'description': description, 'body_language': body_language, 'lines': {'start': line_start, 'end': line_end}, 'signature': make_signature(kind, name, return_type, iface), 'interface': iface, 'variables': variables}
    if ast is not None:
        classified_calls = classify_calls(ast, variables)
        calls_by_instance = {c['name'].casefold(): c for c in classified_calls if c.get('kind') == 'fb_instance'}
        for node in iter_nodes(ast):
            if node.get('type') != 'CallStmt':
                continue
            call = node.get('call') or {}
            invocation = calls_by_instance.get(str(call.get('name') or '').casefold())
            if invocation:
                node['invocation'] = {'type': 'FunctionBlockInvocation', 'instance': invocation['name'],
                                      'function_block_type': invocation.get('type'),
                                      'arguments': [{'name': arg.get('name'), 'operator': arg.get('op'),
                                                     'value': unparse_expr(arg.get('value') or {})}
                                                    for arg in call.get('args') or []],
                                      'line': node.get('line')}
        stats = ast_stats(ast)
        flow = data_flow(ast)
        used = {n['name'].lower() for n in iter_nodes(ast) if n['type'] == 'Var'}
        pou['metrics'] = {'loc': loc, 'variables': len(variables), 'inputs': len(iface['inputs']), 'outputs': len(iface['outputs']), 'statements': stats['statements'], 'assignments': stats['assignments'], 'calls': stats['calls'], 'cyclomatic_complexity': cyclomatic(ast), 'max_nesting': stats['max_depth'], 'ast_nodes': stats['nodes']}
        pou['control_flow'] = {k: stats[k] for k in ('if', 'elsif', 'else', 'case', 'for', 'while', 'repeat', 'return', 'exit') if stats[k]}
        pou['calls'] = classified_calls
        pou['data_flow'] = flow
        pou['unused_variables'] = sorted((v['name'] for v in variables if v['name'].lower() not in used and v['section'] in ('VAR', 'VAR_INPUT', 'VAR_OUTPUT', 'VAR_IN_OUT', 'VAR_TEMP')))
        pou['patterns'] = detect_patterns(ast, variables, sections)
        pou['body'] = ast
        pou['ast_status'] = ast_status
    else:
        pou['metrics'] = {'loc': loc, 'variables': len(variables), 'inputs': len(iface['inputs']), 'outputs': len(iface['outputs'])}
        pou['calls'], pou['control_flow'], pou['unused_variables'] = ([], {}, [])
        pou['data_flow'] = {'reads': [], 'writes': []}
        pou['patterns'] = detect_patterns(None, variables, sections)
        pou['body'] = None
        pou['ast_status'] = None
    pou['internal_references'] = internal_references or []
    return pou

# --- Parser notebook cell 17 ---
INFIX_OPS = {'AND': 'AND', 'OR': 'OR', 'XOR': 'XOR', 'ADD': '+', 'SUB': '-', 'MUL': '*', 'DIV': '/', 'MOD': 'MOD', 'GT': '>', 'LT': '<', 'GE': '>=', 'LE': '<=', 'EQ': '=', 'NE': '<>'}
GRAPH_SECTION = {None: 'VAR', '': 'VAR', 'INPUT': 'VAR_INPUT', 'OUTPUT': 'VAR_OUTPUT', 'IN_OUT': 'VAR_IN_OUT', 'EXTERNAL': 'VAR_EXTERNAL', 'TEMP': 'VAR_TEMP', 'GLOBAL': 'VAR_GLOBAL', 'LOCAL': 'VAR'}

def xtag(e):
    return e.tag.split('}')[-1]

def kid(e, name):
    """First child element called `name`, ignoring XML namespaces."""
    return next((c for c in e if xtag(c) == name), None) if e is not None else None

def kids(e, name):
    return [c for c in e if xtag(c) == name] if e is not None else []

def kid_list(e, name):
    c = kid(e, name)
    return list(c) if c is not None else []

def type_info(type_text):
    toks, _, _ = tokenize(type_text or '')
    return classify_type(toks) if toks else {'type': type_text or '', 'type_class': 'user_defined'}

def sections_from_vars(var_rows):
    """var_rows: [(section_kind, qualifiers, name, type_text, initial, address, description)] -> V1-style sections."""
    secs = {}
    for kind, quals, name, ttext, init, addr, doc in var_rows:
        key = (kind, tuple(quals))
        sec = secs.setdefault(key, {'kind': kind, 'qualifiers': list(quals), 'line': None, 'variables': []})
        sec['variables'].append({'name': name, **type_info(ttext), 'initial': init, 'address': addr, 'line': None, 'description': doc})
    return list(secs.values())

def graph_equations(nodes, edges):
    """Rebuild boolean / function-block equations from the wiring (walks backwards from every coil / output variable)."""
    by_id = {n['id']: n for n in nodes}
    incoming = {}
    for e in edges:
        incoming.setdefault((e['to'], e['to_index']), []).append(e)

    def wrap(txt, atomic):
        return txt if atomic else f'({txt})'
    feedback = [False]

    def in_expr(nid, idx, depth, path=()):
        parts = [out_expr(e['from'], e['from_port'], depth + 1, path) for e in incoming.get((nid, idx), [])]
        parts = [p for p in parts if p is not None]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return (' OR '.join((wrap(t, a) if not a else t for t, a in parts)), False)

    def out_expr(nid, port, depth, path=()):
        if depth > 40 or nid not in by_id:
            return ('…', True)
        n = by_id[nid]
        k = n['kind']
        if nid in path:
            feedback[0] = True
            label = n.get('instance') or n.get('type_name') or n.get('name') or '?'
            return (f'{label}.{port}' if port else label, True)
        path = path + (nid,)
        if k == 'left_rail':
            return ('TRUE', True)
        if k == 'variable_in':
            return (n['name'] or '?', True)
        if k in ('coil', 'variable_out'):
            return in_expr(nid, 0, depth, path) or (n['name'] or '?', True)
        if k == 'contact':
            term = n['name'] or '?'
            if n.get('modifier') in ('rising', 'P'):
                term = f'RISING({term})'
            elif n.get('modifier') in ('falling', 'N'):
                term = f'FALLING({term})'
            if n.get('negated'):
                term = f'NOT {term}'
            power = in_expr(nid, 0, depth, path)
            if power is None or power[0] == 'TRUE':
                return (term, True)
            return (f'{wrap(*power)} AND {term}', False)
        if k == 'block':
            args = {}
            for j, pname in enumerate(n['inputs']):
                ex = in_expr(nid, j, depth, path)
                if ex is not None:
                    args[pname or f'IN{j + 1}'] = ex
            t = n['type_name'] or '?'
            up = t.upper()
            if up == 'NOT' and args:
                return (f'NOT {wrap(*next(iter(args.values())))}', False)
            if up in INFIX_OPS and len(args) >= 2:
                return (f' {INFIX_OPS[up]} '.join((wrap(*v) for v in args.values())), False)
            call = f"{t}({', '.join((f'{k2} := {v[0]}' for k2, v in args.items()))})"
            if n.get('is_fb') and port:
                call += f'.{port}'
            return (call, True)
        return (n.get('name') or '?', True)
    eqs = []
    for n in nodes:
        if n['kind'] in ('coil', 'variable_out'):
            feedback[0] = False
            ex = in_expr(n['id'], 0, 0, (n['id'],))
            text = ex[0] if ex else '?'
            had_feedback = feedback[0]
            kind = 'assign'
            if n['kind'] == 'coil':
                if n.get('modifier') in ('set', 'S'):
                    kind = 'set'
                elif n.get('modifier') in ('reset', 'R'):
                    kind = 'reset'
                elif n.get('negated'):
                    text, kind = (f'NOT ({text})', 'negated')
            eq = {'target': n['name'], 'kind': kind, 'expression': text}
            if had_feedback:
                eq['feedback'] = True
            eqs.append(eq)
    return eqs

def graph_blocks(nodes, edges):
    by_id = {n['id']: n for n in nodes}
    incoming = {}
    for e in edges:
        incoming.setdefault((e['to'], e['to_index']), []).append(e)

    def short(nid, port):
        n = by_id.get(nid)
        if not n:
            return '?'
        if n['kind'] == 'variable_in':
            return n['name']
        return f"{n.get('type_name') or n.get('name')}" + (f'.{port}' if port else '')
    out = []
    for n in nodes:
        if n['kind'] != 'block':
            continue
        ins = {}
        for j, pname in enumerate(n['inputs']):
            srcs = [short(e['from'], e['from_port']) for e in incoming.get((n['id'], j), [])]
            if srcs:
                ins[pname or f'IN{j + 1}'] = ' | '.join(srcs)
        out.append({'id': n['id'], 'type': n['type_name'], 'instance': n.get('instance'), 'is_function_block': bool(n.get('is_fb')), 'inputs': ins, 'outputs': [o for o in n['outputs'] if o]})
    return out

def graph_patterns(nodes, edges):
    """Timers / counters / edge detectors found among the function blocks, with their wired presets."""
    P = {k: [] for k in ('timers', 'counters', 'edge_detectors', 'bistables', 'fb_instances', 'state_machines', 'io_mapping', 'direct_addresses', 'retained', 'constants')}
    by_id = {n['id']: n for n in nodes}
    incoming = {}
    for e in edges:
        incoming.setdefault((e['to'], e['to_index']), []).append(e)

    def port_source(n, pname):
        for j, p in enumerate(n['inputs']):
            if (p or '').upper() == pname:
                es = incoming.get((n['id'], j), [])
                if es:
                    s = by_id.get(es[0]['from'])
                    return s['name'] if s and s['kind'] == 'variable_in' else s.get('type_name') or s.get('name') if s else None
        return None
    for n in nodes:
        if n['kind'] != 'block':
            continue
        t = (n['type_name'] or '').upper()
        inst = n.get('instance') or f"{t}_{n['id']}"
        if t in TIMER_TYPES:
            P['timers'].append({'instance': inst, 'type': t, 'preset': port_source(n, 'PT'), 'input': port_source(n, 'IN'), 'invocations': 1})
        elif t in COUNTER_TYPES:
            P['counters'].append({'instance': inst, 'type': t, 'preset': port_source(n, 'PV'), 'invocations': 1})
        elif t in EDGE_TYPES:
            P['edge_detectors'].append({'instance': inst, 'type': t, 'signal': port_source(n, 'CLK'), 'invocations': 1})
        elif t in BISTABLE_TYPES:
            P['bistables'].append({'instance': inst, 'type': t, 'invocations': 1})
    P['flags'] = {k: False for k in ('uses_loops', 'uses_case', 'uses_pointers', 'uses_strings', 'uses_arrays')}
    return P

def build_graph(language, nodes, edges):
    equations = graph_equations(nodes, edges)
    annotations = [n['comment'] for n in nodes if n['kind'] == 'annotation' and n.get('comment')]
    hints = sorted({m for a in annotations for m in re.findall('%[IQM][XBWDL]?\\d+(?:\\.\\d+)?', a)})
    kinds = Counter((n['kind'] for n in nodes))
    return {'language': language, 'nodes': [{k: v for k, v in n.items() if v is not None and v != [] and (v is not False)} for n in nodes], 'edges': edges, 'equations': equations, 'blocks': graph_blocks(nodes, edges), 'annotations': annotations, 'io_hints': hints, 'stats': {'nodes': len(nodes), 'edges': len(edges), 'equations': len(equations), 'by_kind': dict(kinds)}}

def _graph_pou(name, kind, rtype, sections, graph, description=None, body_lang=None):
    pou = make_pou(kind, name, sections, None, None, return_type=rtype, body_language=body_lang or graph['language'], description=description)
    pou['graph'] = graph
    pou['patterns'] = graph_patterns(graph['nodes'], graph['edges'])
    for v in pou['variables']:
        if v.get('address'):
            pou['patterns']['io_mapping'].append({'name': v['name'], 'address': v['address'], 'type': v['type'], 'direction': {'I': 'input', 'Q': 'output', 'M': 'memory'}.get(v['address'].upper()[1:2], 'other')})
    pou['patterns']['direct_addresses'] = graph['io_hints']
    pou['metrics'].update({'nodes': graph['stats']['nodes'], 'edges': graph['stats']['edges'], 'equations': graph['stats']['equations']})
    pou['calls'] = [{'name': b['type'], 'kind': 'function_block' if b['is_function_block'] else 'block', 'type': b['type'], 'count': 1} for b in graph['blocks']]
    return pou

def parse_geb(text):
    root = ET.fromstring(text.encode('utf-8'))
    XSI = '{http://www.w3.org/2001/XMLSchema-instance}type'
    body = root.find('body')
    gnodes = body.findall('gnodes') if body is not None else []
    nodes, edges = ([], [])
    for idx, g in enumerate(gnodes):
        t = (g.get(XSI) or '').split(':')[-1]
        ins, outs = (g.findall('connsIn'), g.findall('connsOut'))
        ctype = g.get('cType')
        kind = {'Rail': 'left_rail' if g.get('leftRail') == 'true' else 'right_rail', 'Contact': 'contact', 'Coil': 'coil', 'Block': 'block', 'Expression': 'variable_in', 'VarRef': 'variable_out', 'Annotation': 'annotation'}.get(t, 'other')
        node = {'id': idx, 'kind': kind, 'name': g.get('name'), 'type_name': g.get('name') if kind == 'block' else None, 'is_fb': g.get('fb') == 'true', 'negated': ctype == '/', 'modifier': {'S': 'set', 'R': 'reset', 'P': 'rising', 'N': 'falling'}.get(ctype), 'comment': g.get('comment'), 'inputs': [c.get('name') for c in ins], 'outputs': [c.get('name') for c in outs]}
        nodes.append(node)
        for j, c in enumerate(ins):
            for link in c.findall('links'):
                m = re.search('@gnodes\\.(\\d+)/@connsOut\\.(\\d+)', link.get('src') or '')
                if m:
                    src, sp = (int(m.group(1)), int(m.group(2)))
                    sname = None
                    souts = gnodes[src].findall('connsOut') if src < len(gnodes) else []
                    if sp < len(souts):
                        sname = souts[sp].get('name')
                    edges.append({'from': src, 'from_port': sname, 'to': idx, 'to_index': j, 'to_port': c.get('name')})
    lang = (root.get('lang') or ('ld' if any((n['kind'] in ('left_rail', 'contact', 'coil') for n in nodes)) else 'fbd')).upper()
    rows = []
    for v in kid_list(root, 'pouInterface'):
        if xtag(v) == 'vars':
            rows.append((GRAPH_SECTION.get((v.get('type') or '').upper(), 'VAR'), [], v.get('name'), v.get('datatype') or '', v.get('init'), None, None))
    graph = build_graph(lang, nodes, edges)
    rtype = root.get('datatype') or None
    pou = _graph_pou(root.get('name') or 'unnamed', 'FUNCTION' if rtype else 'PROGRAM', rtype, sections_from_vars(rows), graph)
    return {'pous': [pou], 'types': [], 'configurations': [], 'global_variables': [], 'errors': [], 'warnings': []}
PLCOPEN_SECTIONS = {'localVars': 'VAR', 'inputVars': 'VAR_INPUT', 'outputVars': 'VAR_OUTPUT', 'inOutVars': 'VAR_IN_OUT', 'externalVars': 'VAR_EXTERNAL', 'tempVars': 'VAR_TEMP', 'globalVars': 'VAR_GLOBAL'}
PLCOPEN_KIND = {'program': 'PROGRAM', 'functionBlock': 'FUNCTION_BLOCK', 'function': 'FUNCTION'}

def plcopen_type(type_el):
    if type_el is None or len(type_el) == 0:
        return ''
    c = type_el[0]
    t = xtag(c)
    if t == 'derived':
        return c.get('name') or ''
    if t == 'array':
        dims = [f"{d.get('lower')}..{d.get('upper')}" for d in c if xtag(d) == 'dimension']
        base = next((plcopen_type(b) for b in c if xtag(b) == 'baseType'), '')
        return f"ARRAY [{', '.join(dims)}] OF {base}"
    if t in ('string', 'wstring'):
        return t.upper() + (f"[{c.get('length')}]" if c.get('length') else '')
    return t

def plcopen_text(e):
    return ''.join(e.itertext()).strip() if e is not None else None

def plcopen_graph(body_el, lang):
    nodes, edges, ids = ([], [], {})
    elems = [e for e in body_el if xtag(e) != 'position']
    for e in elems:
        t, lid = (xtag(e), e.get('localId'))
        if lid is None:
            continue
        kind = {'leftPowerRail': 'left_rail', 'rightPowerRail': 'right_rail', 'contact': 'contact', 'coil': 'coil', 'block': 'block', 'inVariable': 'variable_in', 'outVariable': 'variable_out', 'inOutVariable': 'variable_out', 'comment': 'annotation'}.get(t, 'other')
        edge_attr, storage = (e.get('edge'), e.get('storage'))
        node = {'id': len(nodes), 'kind': kind, 'name': e.get('variable') or plcopen_text(kid(e, 'expression')) or e.get('instanceName'), 'type_name': e.get('typeName') if kind == 'block' else None, 'instance': e.get('instanceName') or None, 'is_fb': bool(e.get('instanceName')), 'negated': e.get('negated') == 'true', 'modifier': (edge_attr if edge_attr in ('rising', 'falling') else None) or (storage if storage in ('set', 'reset') else None), 'comment': plcopen_text(kid(e, 'content')) if kind == 'annotation' else None, 'inputs': [], 'outputs': []}
        if kind == 'block':
            node['inputs'] = [v.get('formalParameter') for v in kid_list(e, 'inputVariables')]
            node['outputs'] = [v.get('formalParameter') for v in kid_list(e, 'outputVariables')]
        ids[lid] = node['id']
        nodes.append(node)
        e.set('_nid', str(node['id']))

    def add_edges(container, nid, idx):
        cpi = kid(container, 'connectionPointIn')
        if cpi is None:
            return
        for c in kids(cpi, 'connection'):
            ref = c.get('refLocalId')
            if ref in ids:
                edges.append({'from': ids[ref], 'from_port': c.get('formalParameter'), 'to': nid, 'to_index': idx, 'to_port': None})
    for e in elems:
        if e.get('_nid') is None:
            continue
        nid = int(e.get('_nid'))
        if xtag(e) == 'block':
            for j, v in enumerate(kid_list(e, 'inputVariables')):
                add_edges(v, nid, j)
        else:
            add_edges(e, nid, 0)
    return build_graph(lang, nodes, edges)

def parse_plcopen(text):
    root = ET.fromstring(text.encode('utf-8'))
    out = {'pous': [], 'types': [], 'configurations': [], 'global_variables': [], 'errors': [], 'warnings': []}
    for pou in [e for e in root.iter() if xtag(e) == 'pou']:
        name, kind = (pou.get('name'), PLCOPEN_KIND.get(pou.get('pouType'), 'PROGRAM'))
        iface = next((c for c in pou if xtag(c) == 'interface'), None)
        rows, rtype = ([], None)
        for sec in iface if iface is not None else []:
            st = xtag(sec)
            if st == 'returnType':
                rtype = plcopen_type(sec)
                continue
            if st not in PLCOPEN_SECTIONS:
                continue
            quals = [q.upper() for q in ('constant', 'retain', 'persistent') if sec.get(q) == 'true']
            for v in sec:
                if xtag(v) != 'variable':
                    continue
                iv = kid(v, 'initialValue')
                init = next((x.get('value') for x in (iv.iter() if iv is not None else []) if x.get('value') is not None), None)
                rows.append((PLCOPEN_SECTIONS[st], quals, v.get('name'), plcopen_type(kid(v, 'type')), init, v.get('address'), plcopen_text(kid(v, 'documentation'))))
        sections = sections_from_vars(rows)
        body = next((c for c in pou if xtag(c) == 'body'), None)
        lang_el = next((c for c in body if xtag(c) in ('ST', 'IL', 'LD', 'FBD', 'SFC')), None) if body is not None else None
        lang = xtag(lang_el) if lang_el is not None else None
        if lang == 'ST':
            code = plcopen_text(lang_el) or ''
            toks, _, _ = tokenize(code)
            ast, errs, warns = parse_body_ast(toks)
            for e in errs:
                out['errors'].append({**e, 'message': f"{name}: {e['message']}", 'phase': 'statements'})
            p = make_pou(kind, name, sections, ast, 'ok' if not errs else 'partial', return_type=rtype, body_language='ST', loc={'total': len(code.splitlines()), 'code': None, 'comment': None, 'blank': None})
        elif lang in ('LD', 'FBD'):
            p = _graph_pou(name, kind, rtype, sections, plcopen_graph(lang_el, lang), body_lang=lang)
        else:
            p = make_pou(kind, name, sections, None, None, return_type=rtype, body_language=lang or 'unknown')
            out['warnings'].append({'code': 'unsupported_body', 'message': f'{name}: body language {lang} not parsed', 'line': None, 'phase': 'structure'})
        out['pous'].append(p)
    for cfg in [e for e in root.iter() if xtag(e) == 'configuration']:
        c = {'name': cfg.get('name'), 'line': None, 'resources': [], 'tasks': [], 'program_instances': [], 'global_variables': []}
        for res in [e for e in cfg.iter() if xtag(e) == 'resource']:
            c['resources'].append({'name': res.get('name'), 'on': None})
            for task in [e for e in res if xtag(e) == 'task']:
                c['tasks'].append({'name': task.get('name'), 'interval': task.get('interval'), 'priority': task.get('priority')})
                for pi in [e for e in task if xtag(e) == 'pouInstance']:
                    c['program_instances'].append({'name': pi.get('name'), 'task': task.get('name'), 'program': pi.get('typeName')})
            for pi in [e for e in res if xtag(e) == 'pouInstance']:
                c['program_instances'].append({'name': pi.get('name'), 'task': None, 'program': pi.get('typeName')})
        out['configurations'].append(c)
    return out

# --- Parser notebook cell 19 ---
ST_MARKERS = re.compile(':=|\\bEND_(?:IF|VAR|CASE|FOR|WHILE|REPEAT|PROGRAM|FUNCTION(?:_BLOCK)?)\\b|\\bFUNCTION_BLOCK\\b|\\bVAR_(?:INPUT|OUTPUT|IN_OUT)\\b', re.I)
FORMAL_RE = re.compile('\\b(?:LTLSPEC|CTLSPEC|INVARSPEC|PSLSPEC)\\b|\\bMODULE\\s+main\\b|(?<![A-Za-z_])[GFX]\\s*\\(|\\[\\]\\s*\\(|<>\\s*\\(|\\b(?:AG|AF|EF|EG)\\b')

def is_stlike(text):
    return bool(ST_MARKERS.search(text))

def parse_fragment(text):
    """Code that has no PROGRAM / FUNCTION_BLOCK wrapper: a statement list or a single expression."""
    toks, lex_errs, _ = tokenize(strip_fences(text))
    if not toks:
        return None
    sp = StatementParser(toks)
    try:
        expr = sp.parse_expr()
        if sp.i == len(toks) and expr['type'] not in ('Var', 'Literal'):
            return {'kind': 'expression', 'expression': expr, 'text': unparse_expr(expr), 'errors': [], 'warnings': []}
    except ParseError:
        pass
    ast, errs, warns = parse_body_ast(toks)
    if ast and len(errs) <= len(ast) // 2:
        return {'kind': 'statements', 'body': ast, 'stats': ast_stats(ast), 'data_flow': data_flow(ast), 'errors': [{**e, 'phase': 'statements'} for e in errs], 'warnings': warns}
    return None

def parse_smv_light(text):
    modules = [{'name': m[0], 'params': [p.strip() for p in m[1].split(',') if p.strip()]} for m in re.findall('^\\s*MODULE\\s+(\\w+)(?:\\s*\\(([^)]*)\\))?', text, re.M)]
    var_block = re.findall('\\bVAR\\b(.*?)(?=\\b(?:ASSIGN|DEFINE|INIT|TRANS|INVAR|FAIRNESS|LTLSPEC|CTLSPEC|INVARSPEC|SPEC|MODULE|IVAR)\\b|\\Z)', text, re.S)
    variables = [{'name': a, 'type': b.strip()} for blk in var_block for a, b in re.findall('^\\s*(\\w+)\\s*:\\s*([^;]+);', blk, re.M)]
    specs = [{'kind': k, 'formula': f.strip()} for k, f in re.findall('^\\s*(LTLSPEC|CTLSPEC|INVARSPEC|PSLSPEC|SPEC)\\s+(.+?)\\s*;?\\s*$', text, re.M)]
    return {'modules': modules, 'variables': variables, 'specs': specs, 'assignments': len(re.findall('\\b(?:init|next)\\s*\\(', text))}

def parse_variable_table(text, table_name='variables'):
    """OpenPLC-editor style variable table (columns: Name, Class, Type, Location, Initial Value, Option, Documentation)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    delim = '\t' if '\t' in lines[0] else '|' if '|' in lines[0] else ','
    header = [h.strip().lower() for h in lines[0].strip().strip('|').split(delim)]
    col = {name: next((i for i, h in enumerate(header) if name in h), None) for name in ('name', 'class', 'type', 'location', 'initial', 'option', 'doc')}
    if col['name'] is None or col['type'] is None:
        return None
    cls_map = {'local': 'VAR', 'input': 'VAR_INPUT', 'output': 'VAR_OUTPUT', 'inout': 'VAR_IN_OUT', 'external': 'VAR_EXTERNAL', 'temp': 'VAR_TEMP', 'global': 'VAR_GLOBAL'}
    rows = []
    for ln in lines[1:]:
        cells = [c.strip() for c in ln.strip().strip('|').split(delim)]
        get = lambda k: cells[col[k]] if col[k] is not None and col[k] < len(cells) and cells[col[k]] else None
        if not get('name') or set(get('name')) <= set('-: '):
            continue
        cls = (get('class') or 'local').lower().replace('_', '').replace(' ', '')
        opt = (get('option') or '').upper()
        rows.append((cls_map.get(cls, 'VAR'), [o for o in ('RETAIN', 'CONSTANT') if o in opt], get('name'), get('type') or '', get('initial'), get('location'), get('doc')))
    if not rows:
        return None
    return sections_from_vars(rows)

def classify_text(text):
    """Cheap content classification for text that is not ST code."""
    s = text.strip()
    if FORMAL_RE.search(s):
        return 'smv_model' if re.search('\\bMODULE\\b', s) else 'formal_spec'
    words = re.findall('[A-Za-z]{2,}', s)
    letters = sum((ch.isalpha() or ch.isspace() for ch in s))
    if len(words) >= 3 and letters / max(len(s), 1) >= 0.7:
        return 'natural_language'
    return 'other'

def walk_strings(obj, path=()):
    """Yield (path, text) for every string inside nested JSON."""
    if isinstance(obj, str):
        yield (path, obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_strings(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk_strings(v, path + (i,))

def row_primary_strings(obj):
    return [('.'.join((str(p) for p in path)) or '$', t) for path, t in walk_strings(obj) if len(t.strip()) >= 2]

# --- Parser notebook cell 20 ---
def split_status(errors, found):
    if not found:
        return 'failed'
    return 'partial' if errors else 'ok'

def build_st_unit(text):
    """Full ST parse + V2 enrichment. Returns a unit dict or None when no ST structure is found."""
    res = parse_st(text, build_ast=True)
    found = res['pous'] or res['types'] or res['configurations'] or res['global_variables']
    if not found:
        return None
    clean = strip_fences(text)
    comments, code_lines, total = scan_text(clean)
    comment_lines = set()
    for c in comments:
        comment_lines.update(range(c['start'], c['end'] + 1))
    pous, prev_end = ([], 0)
    for p in res['pous']:
        attach_variable_docs(p['variable_sections'], comments)
        desc = pou_description(p, comments, prev_end)
        prev_end = p['line_end']
        pou = make_pou(p['kind'], p['name'], p['variable_sections'], p.get('ast'), p.get('ast_status'), line_start=p['line_start'], line_end=p['line_end'], return_type=p['return_type'], extends=p['extends'], description=desc, loc=count_loc(code_lines, comment_lines, p['line_start'], p['line_end']), internal_references=p.get('internal_references'))
        pous.append(pou)
    for sec in res['global_variables']:
        attach_variable_docs([sec], comments)
    for t in res['types']:
        if t.get('fields'):
            attach_variable_docs([{'variables': t['fields']}], comments)
    file_loc = count_loc(code_lines, comment_lines, 1, total)
    return {'pous': pous, 'types': res['types'], 'configurations': res['configurations'], 'global_variables': res['global_variables'], 'errors': res['errors'], 'warnings': res['warnings'], 'file_loc': file_loc}

def summarize_unit(unit):
    pous = unit.get('pous', [])
    s = {'pous': len(pous), 'types': len(unit.get('types', [])), 'configurations': len(unit.get('configurations', [])), 'variables': sum((len(p['variables']) for p in pous)) + sum((len(sec['variables']) for sec in unit.get('global_variables', []))), 'statements': sum((p['metrics'].get('statements', 0) or 0 for p in pous))}
    if unit.get('file_loc'):
        s['loc'] = unit['file_loc']
    cc = [p['metrics'].get('cyclomatic_complexity') for p in pous if p['metrics'].get('cyclomatic_complexity')]
    if cc:
        s['max_cyclomatic_complexity'] = max(cc)
    s['timers'] = sum((len(p['patterns']['timers']) for p in pous))
    s['state_machines'] = sum((len(p['patterns']['state_machines']) for p in pous))
    return s

def new_record(rec, fmt, language, status, unit=None, **extra):
    unit = unit or {}
    row = None
    m = re.search('#row(\\d+)$', rec.get('original_file') or '')
    if m:
        row = int(m.group(1))
    out = {'schema_version': SCHEMA_VERSION, 'record_id': rec.get('record_id'), 'source': rec.get('source'), 'origin': {'file': rec.get('original_file'), 'row': row, 'extension': rec.get('file_extension')}, 'format': fmt, 'language': language, 'status': status, 'errors': [{'phase': e.get('phase', 'structure'), 'code': e['code'], 'message': e['message'], 'line': e.get('line')} for e in unit.get('errors', [])], 'warnings': [{'phase': w.get('phase', 'structure'), 'code': w['code'], 'message': w['message'], 'line': w.get('line')} for w in unit.get('warnings', [])], 'summary': summarize_unit(unit) if unit else {}, 'pous': unit.get('pous', []), 'types': unit.get('types', []), 'configurations': unit.get('configurations', []), 'global_variables': unit.get('global_variables', []), 'fragment': unit.get('fragment'), 'spec': unit.get('spec'), 'text': unit.get('text'), 'row_metadata': None}
    out.update(extra)
    return out
SCHEMA_VERSION = 'plc-parsed/2.0'
