"""Local regression checks for indexing, lexical recall and source boundaries."""
import sqlite3
import unittest

import numpy as np
from hybrid import ensure_keyword_index, hybrid_candidates, lexical_hits
from rag import adaptive_passages, tokenizer, WHOLE_FILE


class SearchTests(unittest.TestCase):
    def test_lexical_candidate_outside_dense_shortlist_and_index_lifecycle(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript("""
            create table books(id text primary key,filename text,title text);
            create table chunks(book text,loc text,passage text,vector blob);
            create table nandi_document_vectors(book text,vector blob);
        """)
        query = np.array([1,0], dtype='float32')
        for i in range(25):
            v = query if i < 24 else -query
            db.execute("insert into books values(?,?,?)",(str(i),f"{i}.txt","notes"))
            db.execute("insert into chunks values(?,?,?,?)",(str(i),"Page 1","general notes",v.tobytes()))
            db.execute("insert into nandi_document_vectors values(?,?)",(str(i),v.tobytes()))
        db.commit()
        with db:
            ensure_keyword_index(db)
        self.assertEqual(db.execute('select count(*) from passage_fts').fetchone()[0],25)
        db.execute("update chunks set passage='Valve code QVX-374' where book='24'")
        hits = hybrid_candidates(db,'Find QVX-374',query,[])
        self.assertIn('24',[row['book'] for row in hits[:5]])
        self.assertEqual(lexical_hits(db,'QVX-374',['0']),[])
        db.execute("delete from chunks where book='24'")
        self.assertEqual(lexical_hits(db,'QVX-374',[]),[])
        db.execute("insert into chunks values('24','Page 2','QVX-374',?)",(query.tobytes(),))
        self.assertEqual(len(lexical_hits(db,'QVX-374 " OR *',[])),1)

    def test_structural_and_page_boundaries(self):
        text = "# Repairs\n\nInspect the lamp.\n\n- Close the switch\n- Remove the cover\n\n# Codes\n\n| Code | Meaning |\n| QVX-374 | Lamp |\n\n```text\n# literal inside fence\n```"
        pieces = list(adaptive_passages("Page 7",text))
        self.assertTrue(all(loc.startswith("Page 7") for loc,_ in pieces))
        self.assertTrue(any("Repairs" in loc and "Remove the cover" in p for loc,p in pieces))
        self.assertTrue(any("Codes" in loc and "| QVX-374" in p for loc,p in pieces))
        self.assertTrue(any("Codes" in loc and "```text\n# literal" in p for loc,p in pieces))
        self.assertFalse(any("Inspect the lamp" in p and "QVX-374" in p for _,p in pieces))
        self.assertEqual(list(adaptive_passages(WHOLE_FILE,text)),[(WHOLE_FILE,text)])

    def test_oversized_unit_keeps_tail_and_token_budget(self):
        text = "instrument " * 900 + "endmarker"
        pieces = list(adaptive_passages("",text))
        self.assertTrue(pieces[-1][1].endswith("endmarker"))
        self.assertTrue(all(len(tokenizer().encode(p,add_special_tokens=False).ids)<=320 for _,p in pieces))


if __name__ == "__main__":
    unittest.main()
