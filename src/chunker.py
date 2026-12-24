"""AST-based chunker for Python source code.

One chunk per function, async function, class, or method. Each chunk carries
the metadata retrieval and evaluation need: file path, qualified name, line
range, signature, and docstring.

Usage:
    from src.chunker import chunk_file, chunk_tree
    chunks = chunk_file("sklearn/ensemble/_forest.py")
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Chunk:
    path: str            # path as given / relative to the indexed root
    qualified_name: str  # e.g. "BaseForest.fit"
    kind: str            # "class" | "function" | "method"
    start_line: int
    end_line: int
    signature: str       # e.g. "def fit(self, X, y, sample_weight=None)"
    docstring: str       # "" when absent
    source: str          # the code segment itself

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def embedding_text(self, include_docstring: bool = True,
                       class_signpost: bool = False) -> str:
        """Text to embed.

        class_signpost: embed class chunks as signature+docstring only, so
        they act as signposts to their methods instead of 400-line containers
        that match everything vaguely.
        """
        header = f"{self.qualified_name}\n{self.signature}"
        if class_signpost and self.kind == "class":
            return f"{header}\n{self.docstring}" if self.docstring else header
        if include_docstring and self.docstring:
            return f"{header}\n{self.docstring}\n{self.source}"
        return f"{header}\n{self.source}"


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"


def _walk(node: ast.AST, parents: list[str], path: str, lines: list[str]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            qualified = ".".join([*parents, child.name])
            kind = "class" if isinstance(child, ast.ClassDef) else (
                "method" if parents else "function"
            )
            start = child.lineno
            # Include decorators in the cited span when present.
            if child.decorator_list:
                start = min(start, *(d.lineno for d in child.decorator_list))
            end = child.end_lineno or child.lineno
            chunks.append(
                Chunk(
                    path=path,
                    qualified_name=qualified,
                    kind=kind,
                    start_line=start,
                    end_line=end,
                    signature=_signature(child),
                    docstring=ast.get_docstring(child) or "",
                    source="\n".join(lines[start - 1 : end]),
                )
            )
            # Recurse so methods and nested functions get their own chunks too.
            chunks.extend(_walk(child, [*parents, child.name], path, lines))
        else:
            chunks.extend(_walk(child, parents, path, lines))
    return chunks


def chunk_source(source: str, path: str = "<string>") -> list[Chunk]:
    tree = ast.parse(source)
    return _walk(tree, [], path, source.splitlines())


def chunk_file(file_path: str | Path, root: str | Path | None = None) -> list[Chunk]:
    file_path = Path(file_path)
    display = str(file_path.relative_to(root)) if root else str(file_path)
    return chunk_source(file_path.read_text(encoding="utf-8"), path=display)


# Directories that should not be indexed: tests, vendored, generated, caches.
SKIP_DIRS = {"tests", "test", "__pycache__", "externals", ".git", "build"}


def chunk_tree(root: str | Path) -> list[Chunk]:
    """Chunk every .py file under root, skipping tests/vendored/generated dirs."""
    root = Path(root)
    chunks: list[Chunk] = []
    for py_file in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in py_file.relative_to(root).parts):
            continue
        try:
            chunks.extend(chunk_file(py_file, root=root))
        except (SyntaxError, UnicodeDecodeError) as exc:
            print(f"skipping {py_file}: {exc}")
    return chunks
