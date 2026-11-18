"""Tree-Edit-Distance-based Similarity (TEDS).

Follows the PubTabNet reference implementation (Zhong et al., 2020): HTML
tables become trees, the edit distance is computed with APTED, and
TEDS = 1 - distance / max(node count of the two trees). Cell content is
compared with normalized Levenshtein distance unless ``structure_only``.
"""
from __future__ import annotations

from typing import List, Optional

from apted import APTED, Config
from apted.helpers import Tree
from lxml import etree, html


def _levenshtein(a: List[str], b: List[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class TableTree(Tree):
    def __init__(self, tag, colspan=None, rowspan=None, content=None, *children):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.content = content
        self.children = list(children)

    def bracket(self):
        if self.tag == "td":
            result = '"tag": %s, "colspan": %d, "rowspan": %d, "text": %s' % (
                self.tag, self.colspan, self.rowspan, self.content,
            )
        else:
            result = '"tag": %s' % self.tag
        for child in self.children:
            result += child.bracket()
        return "{{{}}}".format(result)


class _TedsConfig(Config):
    def rename(self, node1, node2):
        if (
            node1.tag != node2.tag
            or node1.colspan != node2.colspan
            or node1.rowspan != node2.rowspan
        ):
            return 1.0
        if node1.tag == "td" and (node1.content or node2.content):
            longest = max(len(node1.content), len(node2.content), 1)
            return float(_levenshtein(node1.content, node2.content)) / longest
        return 0.0


class TEDS:
    def __init__(self, structure_only: bool = False, ignore_nodes: Optional[List[str]] = None):
        self.structure_only = structure_only
        self.ignore_nodes = ignore_nodes
        self._tokens: List[str] = []

    def _tokenize(self, node) -> None:
        self._tokens.append("<%s>" % node.tag)
        if node.text is not None:
            self._tokens += list(node.text)
        for child in node.getchildren():
            self._tokenize(child)
        if node.tag != "unk":
            self._tokens.append("</%s>" % node.tag)
        if node.tag != "td" and node.tail is not None:
            self._tokens += list(node.tail)

    def _load_tree(self, node, parent=None):
        if node.tag == "td":
            if self.structure_only:
                cell: List[str] = []
            else:
                self._tokens = []
                self._tokenize(node)
                cell = self._tokens[1:-1].copy()
            new_node = TableTree(
                node.tag,
                int(node.attrib.get("colspan", "1")),
                int(node.attrib.get("rowspan", "1")),
                cell,
            )
        else:
            new_node = TableTree(node.tag, None, None, None)
        if parent is not None:
            parent.children.append(new_node)
        if node.tag != "td":
            for child in node.getchildren():
                self._load_tree(child, new_node)
        if parent is None:
            return new_node
        return None

    def evaluate(self, pred: str, true: str) -> float:
        if not pred or not true:
            return 0.0
        parser = html.HTMLParser(remove_comments=True, encoding="utf-8")
        pred_doc = html.fromstring(pred, parser=parser)
        true_doc = html.fromstring(true, parser=parser)
        if not (pred_doc.xpath("body/table") and true_doc.xpath("body/table")):
            return 0.0
        pred_t = pred_doc.xpath("body/table")[0]
        true_t = true_doc.xpath("body/table")[0]
        if self.ignore_nodes:
            etree.strip_tags(pred_t, *self.ignore_nodes)
            etree.strip_tags(true_t, *self.ignore_nodes)
        n_nodes = max(len(pred_t.xpath(".//*")), len(true_t.xpath(".//*")))
        tree_pred = self._load_tree(pred_t)
        tree_true = self._load_tree(true_t)
        distance = APTED(tree_pred, tree_true, _TedsConfig()).compute_edit_distance()
        return 1.0 - float(distance) / n_nodes
