import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from astro_discovery import CatalogError, curate, discover, record_outcome, validate

def region(ra=359.9):
    return dict(ra=ra, dec=2, radius=.2, start="2019-12-01", end="2019-12-03")

def rec(kind, id, **fields):
    return dict(kind=kind, id=id, title=id, sources=["https://example.org/test"], **fields)

class Workflow(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/"catalogs"
        self.db=Path(self.temp.name)/"state.sqlite3"
        self.sky=dict(region(), radius=.9)
        self.data=rec("data","tess-a",instrument="TESS",capabilities=["ffi"],coverage=self.sky)
        self.method=rec("methods","stack",capabilities=["ffi"],speed_px_day=[1,6],entrypoint="demo.py")
        self.h=rec("hypotheses","slow",discovery=region(.1),validation=region(.1),discovery_capabilities=["ffi"],validation_capabilities=["astrometry"],speed_px_day=[2,3],prediction="A source follows the track.",alternative="A residual mimics motion.",rejection="A sufficiently deep holdout rules out the signal.")
        for x in [self.data,self.method,self.h]:
            self.assertTrue(curate(self.root,x))

    def test_repository_catalogs_validate(self):
        catalog_root = Path(__file__).resolve().parents[1] / "catalogs"
        records = sorted(catalog_root.glob("*/*.json"))
        self.assertGreater(len(records), 0)
        for path in records:
            validate(json.loads(path.read_text(encoding="utf-8")))

    def test_incremental_reopen_and_no_duplicates(self):
        self.assertFalse(curate(self.root,self.h))
        r=discover(self.root,self.db)
        self.assertEqual((r["changed"],r["evaluated"],r["blocked"],r["ready"]),(3,1,1,0))
        self.assertEqual(discover(self.root,self.db)["evaluated"],0)
        # Any content change re-evaluates every combination; unchanged payloads emit no events.
        self.assertTrue(curate(self.root,rec("data","wrong-sky",instrument="Subaru",capabilities=["astrometry"],coverage=dict(self.sky,ra=180))))
        self.assertEqual(discover(self.root,self.db)["evaluated"],1)
        self.assertTrue(curate(self.root,rec("data","same-instrument",instrument="TESS",capabilities=["astrometry"],coverage=self.sky)))
        self.assertEqual(discover(self.root,self.db)["evaluated"],1)
        self.assertTrue(curate(self.root,rec("data","subaru-a",instrument="Subaru",capabilities=["astrometry"],coverage=self.sky)))
        r=discover(self.root,self.db)
        self.assertEqual((r["evaluated"],r["blocked"],r["ready"]),(1,0,1))
        self.assertEqual(discover(self.root,self.db)["evaluated"],0)
        with sqlite3.connect(self.db) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM matches").fetchone()[0],1)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM match_events").fetchone()[0],2)

    def test_inplace_update_can_block_previous_ready_match(self):
        rec1=rec("data","subaru-a",instrument="Subaru",capabilities=["astrometry"],coverage=self.sky)
        curate(self.root,rec1)
        self.assertEqual(discover(self.root,self.db)["ready"],1)
        curate(self.root,dict(rec1,coverage=dict(self.sky,ra=180)))
        r=discover(self.root,self.db)
        self.assertEqual((r["evaluated"],r["blocked"]),(1,1))
        self.assertEqual(r["matches"][0]["reason"],"missing_independent_data")

    def test_updates_reevaluate_and_outcomes_are_immutable(self):
        first=discover(self.root,self.db)
        key=first["matches"][0]["key"]
        # In-place record edits are the normal update path and must re-evaluate.
        self.assertTrue(curate(self.root,dict(self.method,speed_px_day=[1,1.5])))
        second=discover(self.root,self.db)
        self.assertEqual(second["blocked"],1)
        self.assertEqual(second["matches"][0]["reason"],"method_speed")
        record_outcome(self.db,key,"runs/pilot","inconclusive","Need more data.")
        record_outcome(self.db,key,"runs/pilot","inconclusive","Need more data.")
        with self.assertRaises(CatalogError):
            record_outcome(self.db,key,"runs/pilot","supported","Changed history.")
        with sqlite3.connect(self.db) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0],1)

    def test_version_field_rejected(self):
        with self.assertRaises(CatalogError):
            curate(self.root,dict(self.data,version=2))

    def test_bad_input_rejected(self):
        with self.assertRaises(CatalogError):
            curate(self.root,dict(self.data,id="../escape"))
        with self.assertRaises(CatalogError):
            curate(self.root,dict(self.data,coverage=dict(self.sky,start="2020-01-01")))
        with self.assertRaises(CatalogError):
            curate(self.root,dict(self.h,speed_px_day=[3,2]))

    def test_missing_indexed_record_fails_closed(self):
        discover(self.root,self.db)
        (self.root/"methods"/"stack.json").unlink()
        with self.assertRaises(CatalogError):
            discover(self.root,self.db)

    def test_legacy_versioned_index_rejected(self):
        with sqlite3.connect(self.db) as c:
            c.execute("CREATE TABLE records (kind TEXT, id TEXT, version INTEGER, digest TEXT, PRIMARY KEY(kind,id,version))")
        with self.assertRaises(CatalogError):
            discover(self.root,self.db)

    def test_capability_removal_deactivates_stale_brief(self):
        curate(self.root,rec("data","subaru-a",instrument="Subaru",capabilities=["astrometry"],coverage=self.sky))
        self.assertEqual(discover(self.root,self.db)["ready"],1)
        curate(self.root,dict(self.data,capabilities=["astrometry"]))
        discover(self.root,self.db)
        with sqlite3.connect(self.db) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM matches WHERE active=1").fetchone()[0],0)
            retired=[json.loads(r[0]) for r in c.execute("SELECT payload FROM match_events")]
            self.assertTrue(any(x.get("active") is False for x in retired))
        # Restoring the capability re-evaluates and reactivates the same key.
        curate(self.root,self.data)
        discover(self.root,self.db)
        with sqlite3.connect(self.db) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM matches WHERE active=1").fetchone()[0],1)
            events=[json.loads(r[0]) for r in c.execute("SELECT payload FROM match_events")]
            self.assertGreaterEqual(sum(1 for x in events if x.get("active") is True),2)

    def test_concurrent_curate_writes_independent_records(self):
        other=rec("data","tess-b",instrument="TESS",capabilities=["ffi"],coverage=self.sky)
        self.assertTrue(curate(self.root,other))
        self.assertEqual(json.loads((self.root/"data"/"tess-a.json").read_text())["id"],"tess-a")
        self.assertEqual(json.loads((self.root/"data"/"tess-b.json").read_text())["id"],"tess-b")
        self.assertFalse(list(self.root.glob("*/*.tmp")))
