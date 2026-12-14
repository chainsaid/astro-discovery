import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "investigations"
STATUSES = {"pending", "in_progress", "done", "blocked"}
TERMINAL = {"supported", "rejected", "inconclusive", "completed", "not_applicable"}
REQUIRED = {"id", "kind", "title", "goal", "done_criteria", "status", "outcome", "evidence", "depends_on", "order"}


class Investigations(unittest.TestCase):
    def setUp(self):
        self.paths = sorted(ROOT.glob("*.json"))
        self.records = [json.loads(p.read_text(encoding="utf-8")) for p in self.paths]

    def test_schema(self):
        self.assertGreater(len(self.records), 0)
        ids = set()
        orders = []
        for path, r in zip(self.paths, self.records):
            self.assertEqual(REQUIRED | set(), REQUIRED & set(r.keys()), f"{path}: missing keys")
            self.assertEqual(r["kind"], "investigation")
            self.assertEqual(ROOT / f"{r['id']}.json", path, "filename must be the record id")
            self.assertIsInstance(r["title"], str) and self.assertTrue(r["title"].strip())
            self.assertIsInstance(r["goal"], str) and self.assertTrue(r["goal"].strip())
            self.assertIsInstance(r["done_criteria"], str) and self.assertTrue(r["done_criteria"].strip())
            self.assertIn(r["status"], STATUSES)
            if r["status"] == "done":
                self.assertIn(r["outcome"], TERMINAL, "done items need a terminal outcome")
                self.assertTrue(r["evidence"], "done items need evidence links")
            else:
                self.assertIsNone(r["outcome"])
            self.assertIsInstance(r["evidence"], list)
            self.assertIsInstance(r["depends_on"], list)
            self.assertIsInstance(r["order"], int)
            ids.add(r["id"])
            orders.append(r["order"])
        self.assertEqual(len(orders), len(set(orders)), "order values must be unique")
        for r in self.records:
            for dep in r["depends_on"]:
                self.assertIn(dep, ids, f"{r['id']}: unknown dependency {dep}")

    def test_no_dependency_cycle(self):
        deps = {r["id"]: list(r["depends_on"]) for r in self.records}
        visiting, done = set(), set()

        def visit(node):
            if node in done:
                return
            self.assertNotIn(node, visiting, f"dependency cycle at {node}")
            visiting.add(node)
            for dep in deps[node]:
                visit(dep)
            visiting.discard(node)
            done.add(node)

        for node in deps:
            visit(node)


if __name__ == "__main__":
    unittest.main()
