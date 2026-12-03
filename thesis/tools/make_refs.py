"""Sinh danh mục TÀI LIỆU THAM KHẢO (refs_formatted.tex) từ refs.bib theo
"Yêu cầu trình bày luận văn thạc sĩ" (Công văn 139/ĐT, Trường ĐH Công nghệ):

- chỉ liệt kê tài liệu được trích dẫn trong luận văn;
- xếp riêng theo ngôn ngữ (Tiếng Việt trước, Tiếng Anh sau);
- người nước ngoài xếp ABC theo họ, người Việt theo tên, tổ chức theo tên tổ chức;
- bài báo/kỷ yếu: Tác giả (năm), “Tên bài”, *Tạp chí/Kỷ yếu*, tập (số), pp. x-y.
- sách/báo cáo/tài liệu khác: Tác giả (năm), *Tên*, nơi ban hành/đường dẫn.

Chạy từ thư mục thesis/:  python tools/make_refs.py
"""
import io
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VI_LETTERS = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]")


def parse_bib(text):
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        etype, key, i = m.group(1).lower(), m.group(2), m.end()
        depth, j = 1, i
        while depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        body, fields, k = text[i:j - 1], {}, 0
        for f in re.finditer(r"(\w+)\s*=\s*\{", body):
            if f.start() < k:
                continue
            d, p = 1, f.end()
            while d:
                d += {"{": 1, "}": -1}.get(body[p], 0)
                p += 1
            fields[f.group(1).lower()] = body[f.end():p - 1].strip()
            k = p
        entries[key] = (etype, fields)
    return entries


def cited_keys():
    keys = []
    for f in sorted(ROOT.glob("**/*.tex")):
        if f.name == "refs_formatted.tex":
            continue
        for m in re.finditer(r"\\cite\{([^}]*)\}", io.open(f, encoding="utf8").read()):
            keys += [k.strip() for k in m.group(1).split(",") if k.strip()]
    return set(keys)


def plain(s):
    """Bỏ lệnh dấu LaTeX và ngoặc nhọn để so sánh ABC."""
    s = re.sub(r"\\['`^\"~=.uvHc]\{?(\w)\}?", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode().lower()


def strip_braces(s):
    # bỏ ngoặc bảo vệ chữ hoa {YOLO26} nhưng giữ đối số của lệnh LaTeX (\url{...}, {\~a})
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "{" and not re.search(r"\\[A-Za-z]+$|\\.$", "".join(out)):
            i += 1
            continue
        if c == "}" and not _closing_command_arg(s, i):
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _closing_command_arg(s, i):
    depth = 0
    for j in range(i - 1, -1, -1):
        if s[j] == "}":
            depth += 1
        elif s[j] == "{":
            if depth == 0:
                return bool(re.search(r"\\[A-Za-z]+$|\\.$", s[:j]))
            depth -= 1
    return False


def split_name(name):
    name = name.strip()
    if name.startswith("{") and name.endswith("}"):
        return None, name[1:-1]  # tổ chức
    braced = re.match(r"(.*\S)\s+\{([^{}]+)\}$", name)  # họ nhiều từ: Luc {Van Gool}
    if braced:
        return braced.group(1), braced.group(2)
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
    else:
        parts = name.split()
        last, first = parts[-1], " ".join(parts[:-1])
    return first, last


def initials(first):
    out = []
    for word in first.split():
        pieces = []
        for part in word.split("-"):
            # {\L}ukasz -> {\L}. ; Jo{\~a}o -> J. ; {\'E}mile -> {\'E}.
            m = re.match(r"(\{\\[A-Za-z]+\}|\{\\.\{?\w\}?\}|\\.\{?\w\}?|\w)", part)
            pieces.append((m.group(1) if m else part[:1]) + ".")
        out.append("-".join(pieces))
    return "".join(out)


def fmt_authors(field, vietnamese):
    names = [n for n in re.split(r"\s+and\s+", field)]
    res = []
    for n in names:
        first, last = split_name(n)
        if first is None:
            res.append(last)
        elif vietnamese:
            res.append(f"{first} {last}".strip())
        else:
            res.append(f"{last} {initials(first)}".strip())
    return ", ".join(res)


def sort_key(fields, vietnamese):
    first_author = re.split(r"\s+and\s+", fields.get("author", ""))[0]
    first, last = split_name(first_author)
    key = last if first is None or not vietnamese else last  # người Việt: theo tên (từ cuối)
    return (plain(key), fields.get("year", ""), plain(fields.get("title", "")))


def fmt_entry(etype, f, vietnamese):
    a = fmt_authors(f.get("author", ""), vietnamese)
    title = strip_braces(f.get("title", ""))
    head = f"{a} ({f.get('year', '')}),"
    pages = f.get("pages", "").replace("--", "-")
    pp = ("tr." if vietnamese else "pp.") + " " + pages if pages else ""
    if etype in ("article", "inproceedings"):
        container = strip_braces(f.get("journal") or f.get("booktitle", ""))
        parts = [f"“{title}”", f"\\emph{{{container}}}"]
        vol = f.get("volume", "")
        if vol:
            parts.append(vol + (f" ({f['number']})" if f.get("number") else ""))
        if pp:
            parts.append(pp)
    else:
        parts = [f"\\emph{{{title}}}"]
        if etype == "techreport":
            parts.append(strip_braces(f.get("institution", "")) + (f", {f['number']}" if f.get("number") else ""))
        for k in ("howpublished", "note"):
            if f.get(k):
                parts.append(strip_braces(f[k]))
    return head + " " + ", ".join(p for p in parts if p) + "."


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    entries = parse_bib(io.open(ROOT / "refs.bib", encoding="utf8").read())
    cited = cited_keys()
    missing = sorted(cited - set(entries))
    if missing:
        raise SystemExit(f"thiếu trong refs.bib: {missing}")
    groups = {"Tiếng Việt": [], "Tiếng Anh": []}
    for key in cited:
        etype, f = entries[key]
        vi = bool(VI_LETTERS.search(f.get("author", "") + f.get("title", "")))
        groups["Tiếng Việt" if vi else "Tiếng Anh"].append((sort_key(f, vi), key, fmt_entry(etype, f, vi)))
    lines = ["% Tệp sinh tự động bằng tools/make_refs.py từ refs.bib; không sửa tay.",
             "\\begin{thebibliography}{99}",
             "\\setlength{\\itemsep}{2pt}"]
    for name, items in groups.items():
        if not items:
            continue
        lines.append(f"\\item[] \\hspace*{{-\\labelwidth}}\\hspace*{{-\\labelsep}}\\textbf{{{name}}}")
        for _, key, text in sorted(items):
            lines.append(f"\\bibitem{{{key}}} {text}")
    lines.append("\\end{thebibliography}")
    io.open(ROOT / "refs_formatted.tex", "w", encoding="utf8", newline="\n").write("\n".join(lines) + "\n")
    print(f"refs_formatted.tex: {sum(len(v) for v in groups.values())} tài liệu "
          f"({len(groups['Tiếng Việt'])} tiếng Việt, {len(groups['Tiếng Anh'])} tiếng Anh); "
          f"{len(entries) - len(cited)} mục trong refs.bib không được trích dẫn")


if __name__ == "__main__":
    main()
