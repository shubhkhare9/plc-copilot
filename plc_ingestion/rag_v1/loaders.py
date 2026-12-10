"""Format-aware, provenance-preserving chunk loaders for RAG V1."""
from __future__ import annotations

import csv
import io
import hashlib
from html.parser import HTMLParser
import json
import re
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
MAX_CHARS = 2400


def count_tokens(tokenizer, text: str):
    backend=getattr(tokenizer,"backend_tokenizer",None)
    if backend is None and hasattr(tokenizer,"encode"):
        backend=tokenizer
    if backend is not None:
        encoding=backend.encode(str(text),add_special_tokens=False)
        return sum(encoding.attention_mask)
    return len(tokenizer.tokenize(str(text)))


def _front_matter(text: str):
    meta = {}
    if not text.startswith("---\n"):
        return meta, text
    end = text.find("\n---", 4)
    if end < 0:
        return meta, text
    for line in text[4:end].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip("\"'")
    return meta, text[end + 4:].lstrip("\n")


def _pack_paragraphs(text: str, max_chars: int = MAX_CHARS):
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], []
    for paragraph in paragraphs:
        candidate = "\n\n".join(current + [paragraph])
        if current and len(candidate) > max_chars:
            chunks.append("\n\n".join(current)); current = []
        if len(paragraph) <= max_chars:
            current.append(paragraph)
        else:
            # Text-only fallback: split at line boundaries, then at whitespace as last resort.
            for line in paragraph.splitlines():
                if current and len("\n".join(current + [line])) > max_chars:
                    chunks.append("\n".join(current)); current = []
                if len(line) <= max_chars:
                    current.append(line)
                else:
                    for start in range(0, len(line), max_chars):
                        if current: chunks.append("\n".join(current)); current = []
                        chunks.append(line[start:start + max_chars])
    if current: chunks.append("\n\n".join(current))
    return chunks


def _text_sections(text: str, numbered_headings: bool = False):
    """Split Markdown or optional numbered PDF headings; otherwise pack paragraphs."""
    sections, current_title, current = [], None, []
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if m:
            heading_title = m.group(2).strip()
        elif numbered_headings:
            numbered = re.match(r"^\s*(\d+(?:\.\d+)*\s+[A-Z][^\n]{1,100}?)\s*$", line)
            if numbered:
                m = numbered
                heading_title = numbered.group(1).strip()
        if m:
            if current:
                sections.append((current_title, "\n".join(current).strip()))
            current_title = heading_title; current = [line]
        else:
            current.append(line)
    if current:
        sections.append((current_title, "\n".join(current).strip()))
    if not any(title for title, _ in sections):
        return [(None, chunk) for chunk in _pack_paragraphs(text)]
    result = []
    for title, body in sections:
        if len(body) <= MAX_CHARS:
            result.append((title, body))
        else:
            result.extend((title, chunk) for chunk in _pack_paragraphs(body))
    return result


def _st_units(text: str):
    """Keep ST POU/control-flow blocks and statements intact when feasible."""
    lines = text.splitlines(); units = []; i = 0
    pstart = re.compile(r"^\s*(PROGRAM|FUNCTION_BLOCK|FUNCTION)\b", re.I)
    pend = re.compile(r"^\s*END_(PROGRAM|FUNCTION_BLOCK|FUNCTION)\b", re.I)
    var_start = re.compile(r"^\s*VAR(?:_[A-Z]+)?\b", re.I)
    var_end = re.compile(r"^\s*END_VAR\b", re.I)
    starts = {"IF":"END_IF", "CASE":"END_CASE", "FOR":"END_FOR", "WHILE":"END_WHILE", "REPEAT":"END_REPEAT"}
    ends = {v:k for k,v in starts.items()}
    while i < len(lines):
        line = lines[i]; stripped = line.strip()
        if not stripped: i += 1; continue
        if pstart.match(line):
            block = [line]; depth = 0; i += 1
            while i < len(lines):
                block.append(lines[i])
                if pstart.match(lines[i]): depth += 1
                if pend.match(lines[i]):
                    if depth == 0: i += 1; break
                    depth -= 1
                i += 1
            units.append("\n".join(block)); continue
        if var_start.match(line):
            block = [line]; i += 1
            while i < len(lines):
                block.append(lines[i]); done = bool(var_end.match(lines[i])); i += 1
                if done: break
            units.append("\n".join(block)); continue
        m = re.match(r"^\s*(IF|CASE|FOR|WHILE|REPEAT)\b", line, re.I)
        if m:
            stack = [starts[m.group(1).upper()]]; block = [line]; i += 1
            while i < len(lines) and stack:
                words = re.findall(r"\b(?:IF|CASE|FOR|WHILE|REPEAT|END_IF|END_CASE|END_FOR|END_WHILE|END_REPEAT)\b", lines[i], re.I)
                for word in words:
                    token = word.upper()
                    if token in starts: stack.append(starts[token])
                    elif token in ends and stack and stack[-1] == token: stack.pop()
                block.append(lines[i]); i += 1
            units.append("\n".join(block)); continue
        block = [line]; i += 1
        while ";" not in block[-1] and i < len(lines) and not re.match(r"^\s*END_\w+", lines[i], re.I):
            block.append(lines[i]); i += 1
        units.append("\n".join(block))
    return units


def _pack_units(units, max_chars=MAX_CHARS):
    chunks, current = [], []
    for unit in units:
        candidate = "\n".join(current + [unit])
        if current and len(candidate) > max_chars:
            chunks.append("\n".join(current)); current = []
        current.append(unit)
        if len(unit) > max_chars:
            chunks.append("\n".join(current)); current = []
    if current: chunks.append("\n".join(current))
    return chunks


def _csv_chunks(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows: return []
    header = rows[0]
    def render(values):
        out=io.StringIO(newline='')
        writer=csv.writer(out,lineterminator='\n'); writer.writerow(header); writer.writerows(values)
        return out.getvalue().rstrip('\n')
    chunks, group = [], []
    for row in rows[1:]:
        candidate = render(group + [row])
        if group and len(candidate) > MAX_CHARS:
            chunks.append(render(group)); group = []
        group.append(row)
    if group: chunks.append(render(group))
    return chunks


def _json_records(path: Path, jsonl: bool):
    if jsonl:
        with path.open(encoding="utf-8") as f:
            values = [json.loads(line) for line in f if line.strip()]
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
        values = value if isinstance(value, list) else [value]
    chunks = []
    for value in values:
        serialized = json.dumps(value, ensure_ascii=False, indent=2)
        # A record is the semantic unit for structured JSON; keep nested records intact.
        chunks.append(serialized)
    return chunks


def _group_values(values, max_chars=700):
    groups=[]; current=[]; length=0
    for value in values:
        value=str(value); extra=len(value)+(1 if current else 0)
        if current and length+extra>max_chars:
            groups.append(current); current=[]; length=0
        current.append(value); length+=len(value)+(1 if len(current)>1 else 0)
    if current: groups.append(current)
    return groups


def _pack_parser_sections(heading, sections, max_chars=700, item_chars=380):
    atoms=[]
    for label,values in sections:
        values=[str(v) for v in values if v]
        if not values: continue
        for group in _group_values(values,item_chars):
            atoms.append((label, label+':\n'+'\n'.join('- '+value for value in group)))
    chunks=[]; current=[]; labels=[]
    for label,text in atoms:
        candidate='\n'.join(current+[text])
        if current and len(candidate)>max_chars:
            chunks.append(('POU summary' if len(labels)>1 else labels[0],'\n'.join(current)))
            current=[]; labels=[]
        current.append(text); labels.append(label)
    if current: chunks.append(('POU summary' if len(labels)>1 else labels[0],'\n'.join(current)))
    return [(heading+'\n'+content,section) for section,content in chunks]


def _parser_jsonl_chunks(path: Path):
    rows=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            record=json.loads(line)
            if record.get('schema_version') != 'plc-parsed/2.0':
                rows.append((None,json.dumps(record,ensure_ascii=False,indent=2),None,None,'JSON record summary',record.get('record_id')))
                continue
            origin_file=(record.get('origin') or {}).get('file') or path.name
            pous=record.get('pous') or []
            for pou in pous:
                name=pou.get('name') or 'unnamed POU'
                record_id=record.get('record_id')
                heading=f"Parser V2 POU {name} ({pou.get('kind') or 'POU'}). "
                overview=(f"Signature: {pou.get('signature') or ''}. Return type: {pou.get('return_type') or 'none'}. "
                          f"Status: {record.get('status')}; lines: {pou.get('lines') or 'unknown'}.")
                variables=pou.get('variables') or []
                var_lines=[f"{v.get('name')} : {v.get('type')} [{v.get('section') or 'section unknown'}]"+
                           (f" := {v.get('initial')}" if v.get('initial') is not None else '')
                           for v in variables if v.get('name')]
                calls=pou.get('calls') or []
                call_lines=[f"{c.get('name')} ({c.get('kind') or 'kind unknown'}"+
                            (f", type {c.get('type')}" if c.get('type') else '')+
                            (f", count {c.get('count')}" if c.get('count') else '')+
                            (f", resolved {c.get('resolved_in')}" if c.get('resolved_in') else '')+")"
                            for c in calls if c.get('name')]
                flow=pou.get('data_flow') or {}
                flow_lines=[]
                for relation,values in flow.items():
                    values=[str(v) for v in (values or [])]
                    flow_lines.extend(f"{relation}: {v}" for v in values)
                details=[]
                if pou.get('control_flow'): details.append('Control flow: '+json.dumps(pou['control_flow'],ensure_ascii=False,separators=(',',':')))
                if pou.get('unused_variables'): details.append('Unused variables: '+', '.join(map(str,pou['unused_variables'])))
                patterns=pou.get('patterns') or {}
                pattern_lines=[]
                for family,values in patterns.items():
                    if family=='flags' or not values: continue
                    if isinstance(values,list): items=[json.dumps(v,ensure_ascii=False,separators=(',',':')) for v in values]
                    elif isinstance(values,dict): items=[f"{k}: {json.dumps(v,ensure_ascii=False,separators=(',',':'))}" for k,v in values.items() if v]
                    else: items=[str(values)]
                    pattern_lines.extend(f"{family}: {item}" for item in items)
                sections=[('POU overview',[overview]),('Variable declarations',var_lines),
                          ('Function calls',call_lines),('Data flow',flow_lines),
                          ('Parser analysis',details),('Detected patterns',pattern_lines)]
                for content,section_name in _pack_parser_sections(heading,sections):
                    rows.append((name,content,None,origin_file,section_name,record_id))
            if not pous and (record.get('text') or record.get('summary')):
                compact={'record_id':record.get('record_id'),'source':record.get('source'),
                         'format':record.get('format'),'status':record.get('status'),
                         'source_file':origin_file,'summary':record.get('summary'),
                         'text':str(record.get('text') or '')[:1600]}
                text='Parser V2 record summary\n'+json.dumps(compact,ensure_ascii=False,indent=2)
                for i,chunk in enumerate(_pack_paragraphs(text,400),1):
                    rows.append((None,chunk,None,origin_file,'Record summary',record.get('record_id')))
    return rows


class _DocumentationHTMLParser(HTMLParser):
    """Extract documentation structure without a third-party HTML dependency."""

    _SKIP_TAGS = {"script", "style", "nav", "footer", "aside", "noscript", "svg"}
    _BLOCK_TAGS = {
        "article", "div", "main", "section", "p", "ul", "ol", "li",
        "table", "thead", "tbody", "tr", "blockquote",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_stack: list[str] = []
        self.pre_depth = 0
        self.row_open = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = str(attributes.get("class") or "").casefold()
        if self.skip_stack:
            if tag not in self._VOID_TAGS:
                self.skip_stack.append(tag)
            return
        if tag in self._SKIP_TAGS or any(
            marker in classes for marker in ("sidebar", "navigation", "breadcrumb")
        ):
            if tag not in self._VOID_TAGS:
                self.skip_stack.append(tag)
            return
        if tag in {f"h{level}" for level in range(1, 7)}:
            level = int(tag[1])
            self.parts.append("\n\n" + "#" * level + " ")
        elif tag == "pre":
            self.pre_depth += 1
            self.parts.append("\n\n```text\n")
        elif tag == "code" and not self.pre_depth:
            self.parts.append("`")
        elif tag == "tr":
            self.row_open = True
            self.parts.append("\n")
        elif tag in {"th", "td"}:
            self.parts.append(" | ")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "img" and attributes.get("alt"):
            self.parts.append(f"[Image: {attributes['alt']}]")
        elif tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.skip_stack:
            if tag in self.skip_stack:
                del self.skip_stack[len(self.skip_stack) - 1 - self.skip_stack[::-1].index(tag):]
            return
        if tag == "pre" and self.pre_depth:
            self.pre_depth -= 1
            self.parts.append("\n```\n")
        elif tag == "code" and not self.pre_depth:
            self.parts.append("`")
        elif tag == "tr" and self.row_open:
            self.row_open = False
            self.parts.append(" |\n")
        elif tag in self._BLOCK_TAGS or tag in {f"h{level}" for level in range(1, 7)}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_stack or not data.strip():
            return
        if self.pre_depth:
            self.parts.append(data)
        else:
            self.parts.append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        text = "".join(self.parts)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    _VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }


def _metadata_sidecar(path: Path) -> dict:
    sidecar = path.with_name(path.stem + ".metadata.json")
    if not sidecar.is_file():
        return {}
    value = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected metadata object in {sidecar}")
    return value


def _clean_pdf_page(text: str, title: str) -> str:
    """Drop repeated running headers and footers that otherwise pollute retrieval."""
    cleaned = []
    title_key = re.sub(r"\W+", "", title).casefold()
    for line in text.splitlines():
        stripped = line.strip()
        line_key = re.sub(r"\W+", "", stripped).casefold()
        if title_key and title_key in line_key:
            continue
        if "this is a preview - click here to buy" in stripped.casefold():
            continue
        if re.search(r"(?<!\w)IEC\s+61131\s*-\s*3:\d{4}.*©\s*IEC", stripped, re.I):
            continue
        if stripped.casefold() == "contents":
            continue
        if re.fullmatch(r"\d{1,3}\s*/\s*\d{1,3}", stripped):
            continue
        if re.search(r"\.{3,}\s*\d+\s*$", stripped):
            continue
        if re.search(r"https?://\S+", stripped, re.I):
            continue
        if re.fullmatch(r"[A-Z][a-z]+\s+\d{1,2},\s+\d{4}", stripped):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def load_document(path: Path, root: Path = ROOT):
    path = Path(path)
    suffix = path.suffix.casefold()
    relative = str(path.resolve().relative_to(root.resolve())) if path.resolve().is_relative_to(root.resolve()) else str(path.resolve())
    raw = path.read_text(encoding="utf-8", errors="replace") if suffix not in {".pdf", ".csv", ".json", ".jsonl"} else None
    doc_meta, body = _front_matter(raw or "") if raw is not None else ({}, "")
    sidecar_meta = _metadata_sidecar(path) if suffix in {".html", ".htm", ".pdf"} else {}
    doc_meta = {**sidecar_meta, **doc_meta}
    title = doc_meta.get("document_name") or doc_meta.get("title") or path.stem.replace("_", " ")
    source_type = doc_meta.get("source_type") or ({".st":"plc_code", ".csv":"csv_data", ".json":"parsed_plc_json", ".jsonl":"parsed_plc_jsonl", ".pdf":"technical_pdf", ".html":"external_documentation", ".htm":"external_documentation"}.get(suffix, "engineering_documentation"))
    if suffix == '.jsonl' and path.name == 'plc_parsed_v2.jsonl': source_type = 'parser_v2_summary'
    elif suffix == '.jsonl' and path.name == 'engineering_relationships.jsonl': source_type = 'engineering_relationship'
    page_rows = []
    if suffix in {".html", ".htm"}:
        parser = _DocumentationHTMLParser()
        parser.feed(body)
        extracted = parser.text()
        page_rows = [(section, chunk, None) for section, chunk in _text_sections(extracted)]
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF loading needs pypdf; install it from requirements.txt") from exc
        reader = PdfReader(str(path))
        current_pdf_section = None
        for page_number, page in enumerate(reader.pages, 1):
            page_text = _clean_pdf_page(
                page.extract_text() or "", str(doc_meta.get("document_name") or "")
            )
            for section, chunk in _text_sections(page_text, numbered_headings=True):
                if section is not None:
                    current_pdf_section = section
                elif current_pdf_section is not None:
                    section = current_pdf_section
                page_rows.append((section, chunk, page_number))
    elif suffix == ".csv":
        page_rows = [(None, chunk, None) for chunk in _csv_chunks(path)]
    elif suffix in {".json", ".jsonl"}:
        page_rows = _parser_jsonl_chunks(path) if source_type == 'parser_v2_summary' else [(None, chunk, None) for chunk in _json_records(path, suffix == ".jsonl")]
    elif suffix == ".st":
        program_match = re.search(r"\bPROGRAM\s+([\w.]+)", body, re.I)
        program_name = program_match.group(1) if program_match else None
        page_rows = [(program_name, chunk, None) for chunk in _pack_units(_st_units(body))]
    elif suffix in {".txt", ".md", ".markdown"}:
        page_rows = [(section, chunk, None) for section, chunk in _text_sections(body)]
    else:
        return []
    result = []
    for index, item in enumerate(page_rows):
        section, content, page = item[:3]
        source_override = item[3] if len(item) > 3 else None
        section_override = item[4] if len(item) > 4 else None
        source_id = item[5] if len(item) > 5 else None
        if not content.strip(): continue
        identity = f"{relative}|{index}|{content}"
        chunk_id = "chunk:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:18]
        result.append({"chunk_id":chunk_id,"source_file":source_override or relative,"source_type":source_type,
                       "document_title":Path(source_override).name if source_override and source_type == 'parser_v2_summary' else title,
                       "program_name":section if suffix == ".st" or source_type == 'parser_v2_summary' else None,
                       "section_name":section_override or (section if suffix != ".st" and source_type != 'parser_v2_summary' else None),"page_number":page,
                       "source_url":doc_meta.get("source_url"),"publisher":doc_meta.get("publisher"),"source_id":source_id,
                       "source_version":doc_meta.get("source_version"),"document_section":doc_meta.get("document_section"),
                       "document_kind":doc_meta.get("document_kind"),"attribution":doc_meta.get("attribution"),
                       "source_file_last_modified":doc_meta.get("source_file_last_modified"),
                       "usage_note":doc_meta.get("usage_note"),
                       "vendor":doc_meta.get("vendor"),"plc_family":doc_meta.get("plc_family"),
                       "programming_language":doc_meta.get("programming_language"),
                       "technical_topic":doc_meta.get("technical_topic"),
                       "function_block":doc_meta.get("function_block"),
                       "publication_date":doc_meta.get("publication_date"),
                       "source_authority":doc_meta.get("source_authority"),
                       "content":content,"chunk_index":index,"oversized":len(content)>MAX_CHARS,"loader":"rag_v1"})
    return result


def load_paths(paths: Iterable[Path], root: Path = ROOT):
    supported = {".pdf", ".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".st", ".json", ".jsonl"}
    files = []
    for item in paths:
        item = Path(item)
        if item.is_dir():
            files.extend(
                p for p in sorted(item.rglob("*"))
                if p.is_file() and p.suffix.casefold() in supported
                and not p.name.endswith(".metadata.json")
                and p.name != "acquisition_report.json"
            )
        elif (
            item.is_file()
            and item.suffix.casefold() in supported
            and not item.name.endswith(".metadata.json")
            and item.name != "acquisition_report.json"
        ):
            files.append(item)
    chunks = []
    for file in files: chunks.extend(load_document(file, root))
    return chunks


def split_to_token_limit(row: dict, tokenizer, token_limit: int):
    """Split one chunk at line/statement/word boundaries without dropping text.

    Fast-tokenizer offsets let the builder enforce the encoder's real limit. The
    concatenation of returned ``content`` pieces is exactly the original text.
    """
    content = str(row.get("content") or "")
    if not content:
        return [row]
    parts=[]; start=0
    while start < len(content):
        remainder=content[start:]
        backend=getattr(tokenizer,"backend_tokenizer",None)
        if backend is None and hasattr(tokenizer,"encode"):
            backend=tokenizer
        if backend is not None:
            encoding=backend.encode(remainder,add_special_tokens=False)
            offsets=[offset for offset,mask in zip(encoding.offsets,encoding.attention_mask) if mask]
        else:
            encoded=tokenizer(remainder, add_special_tokens=False,
                              return_offsets_mapping=True, truncation=False)
            offsets=encoded["offset_mapping"]
        if len(offsets) <= token_limit:
            parts.append(remainder); break
        target=start+offsets[token_limit-1][1]
        # Prefer preserving PLC statements, declarations and paragraphs.
        floor=start+max(1, int((target-start)*0.68))
        candidates=[]
        for marker in ("\n", ";", " ", "\t"):
            pos=content.rfind(marker, floor, target)
            if pos >= floor:
                boundary=pos+1 if marker == "\n" else pos+1
                candidates.append(boundary)
        boundary=max(candidates) if candidates else target
        if boundary <= start: boundary=target
        piece=content[start:boundary]
        # Verify tokenizer behavior, including wordpiece fragments at boundaries.
        while count_tokens(tokenizer,piece) > token_limit:
            boundary-=1
            while boundary>start and not content[boundary-1].isspace(): boundary-=1
            if boundary<=start:
                raise ValueError(f"Cannot split token-safe chunk {row.get('chunk_id')}")
            piece=content[start:boundary]
        parts.append(piece); start=boundary
    if "".join(parts) != content:
        raise AssertionError("Token chunking changed or dropped source text")
    if any(count_tokens(tokenizer,part) > token_limit for part in parts):
        raise AssertionError("Token chunking exceeded the configured input limit")
    if len(parts)==1:
        return [row]
    import hashlib
    result=[]
    parent=row.get("chunk_id", "chunk:unknown")
    for index,part in enumerate(parts,1):
        child={**row,"content":part,"split_from_chunk_id":parent,"split_part":index,
               "split_parts":len(parts),"oversized":len(part)>MAX_CHARS,
               "model_token_count":count_tokens(tokenizer,part),
               "exceeds_model_token_limit":False}
        identity=f"{parent}|token-split-v1|{index}|{part}"
        child["chunk_id"]="chunk:"+hashlib.sha256(identity.encode("utf-8")).hexdigest()[:18]
        result.append(child)
    return result
